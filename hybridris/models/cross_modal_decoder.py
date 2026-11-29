"""Zero-Copy 3-Stage Varlen Cross-Modal Decoder using Dual cu_seqlens."""

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from hybridris.models.blocks import (
    MasterWeightFlashGQA,
    RMSNorm,
    RotaryPositionalEmbedding,
    SwiGLU,
    as_fp16,
    linear_match_dtype,
)
from hybridris.utils.packed_ops import (
    build_2d_sincos_pos_embed,
    build_image_kv_cu_seqlens,
    gather_eos_tokens,
    segment_softmax_pool,
)


class ZeroCopyCrossModalLayer(nn.Module):
    """
    Single multi-scale Cross-Modal Fusion layer.

    Executes:
      1) Multi-Query 1-Key Varlen Cross-Attention (cu_seqlens_q_cross, cu_seqlens_kv)
      2) Intra-Sentence Varlen Self-Attention (cu_seqlens_self) with no cross-query leakage
      3) Token-wise SwiGLU FFN
    """

    def __init__(
        self,
        vis_in_dim: int,
        d_model: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        hidden_dim: int = 1536,
        rope: Optional[RotaryPositionalEmbedding] = None,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vis_proj = nn.Linear(int(vis_in_dim), self.d_model, bias=False)
        self.vis_norm = RMSNorm(self.d_model, eps=eps)

        self.cross_norm = RMSNorm(self.d_model, eps=eps)
        self.cross_attn = MasterWeightFlashGQA(
            embed_dim=self.d_model,
            num_heads_q=num_q_heads,
            num_heads_kv=num_kv_heads,
            rope=None,
            is_cross_attention=True,
            context_dim=self.d_model,
        )

        self.self_norm = RMSNorm(self.d_model, eps=eps)
        self.self_attn = MasterWeightFlashGQA(
            embed_dim=self.d_model,
            num_heads_q=num_q_heads,
            num_heads_kv=num_kv_heads,
            rope=rope,
            is_cross_attention=False,
        )

        self.ffn_norm = RMSNorm(self.d_model, eps=eps)
        self.ffn = SwiGLU(d_model=self.d_model, hidden_dim=hidden_dim, bias=False)

        self._pos_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_2d_pos_embed(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (height, width, str(device), dtype)
        cached = self._pos_cache.get(key)
        if cached is not None:
            return cached
        pos = build_2d_sincos_pos_embed(
            height=height,
            width=width,
            dim=self.d_model,
            device=device,
            dtype=dtype,
        )
        self._pos_cache[key] = pos
        return pos

    def _encode_visual_tokens(
        self,
        vis_feat: torch.Tensor,
        target_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, int]:
        """Project (B, C_s, H_s, W_s) visual map to (B, H_s*W_s, D) with 2D SinPE."""
        b, c, h, w = vis_feat.shape
        m_tokens = h * w
        vis_flat = vis_feat.permute(0, 2, 3, 1).reshape(b, m_tokens, c).to(dtype=target_dtype)
        vis_proj = linear_match_dtype(vis_flat, self.vis_proj)
        pos = self._get_2d_pos_embed(h, w, vis_proj.device, target_dtype).unsqueeze(0)
        vis_tokens = self.vis_norm(vis_proj + pos)
        return vis_tokens, m_tokens

    def forward_packed(
        self,
        x_packed: torch.Tensor,
        vis_feat: torch.Tensor,
        cu_seqlens_self: torch.Tensor,
        cu_seqlens_q_cross: torch.Tensor,
        max_seqlen_self: Optional[int],
        max_seqlen_q_cross: Optional[int],
        backend: str,
    ) -> torch.Tensor:
        b_img = int(vis_feat.shape[0])
        target_dtype = torch.float16 if backend == "kernel" else x_packed.dtype
        vis_tokens, m_tokens = self._encode_visual_tokens(vis_feat, target_dtype)
        ctx_packed = vis_tokens.reshape(b_img * m_tokens, self.d_model).contiguous()
        cu_kv = build_image_kv_cu_seqlens(b_img, m_tokens, device=x_packed.device)

        x = x_packed + self.cross_attn(
            self.cross_norm(x_packed),
            context=ctx_packed,
            cu_seqlens_q=cu_seqlens_q_cross,
            cu_seqlens_k=cu_kv,
            max_seqlen_q=max_seqlen_q_cross,
            max_seqlen_k=m_tokens,
            is_causal=False,
            backend=backend,
        )
        x = x + self.self_attn(
            self.self_norm(x),
            cu_seqlens_q=cu_seqlens_self,
            max_seqlen_q=max_seqlen_self,
            is_causal=False,
            backend=backend,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward_batched(
        self,
        x_padded: torch.Tensor,
        padding_mask: torch.Tensor,
        vis_feat: torch.Tensor,
        query_to_img_idx: torch.Tensor,
    ) -> torch.Tensor:
        # Naive Baseline 2 path duplicates visual feature maps N times before cross-attention.
        vis_dup = vis_feat[query_to_img_idx]
        vis_tokens, _ = self._encode_visual_tokens(vis_dup, x_padded.dtype)
        mask_b = padding_mask.bool()

        x = x_padded + self.cross_attn(
            self.cross_norm(x_padded),
            context=vis_tokens,
            padding_mask=mask_b,
            is_causal=False,
            backend="pytorch_batched",
        )
        x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)

        x = x + self.self_attn(
            self.self_norm(x),
            padding_mask=mask_b,
            is_causal=False,
            backend="pytorch_batched",
        )
        x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)

        x = x + self.ffn(self.ffn_norm(x))
        x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)
        return x


class ZeroCopyCrossModalDecoder(nn.Module):
    """3-stage top-down Cross-Modal Decoder (C5 -> C4 -> C3) with grounded sentence readout."""

    VALID_BACKENDS = ("kernel", "pytorch_varlen", "pytorch_batched")

    def __init__(
        self,
        vis_channels: Sequence[int] = (2048, 1024, 512),
        scale_keys: Tuple[str, ...] = ("c5", "c4", "c3"),
        d_model: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        hidden_dim: int = 1536,
        max_seq_len: int = 512,
        backend: str = "kernel",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if len(vis_channels) != len(scale_keys):
            raise ValueError("vis_channels and scale_keys must have matching lengths")
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}")

        self.d_model = int(d_model)
        self.scale_keys = tuple(scale_keys)
        self.backend = backend
        self.head_dim = self.d_model // int(num_q_heads)
        self.rope = RotaryPositionalEmbedding(dim=self.head_dim, max_seq_len=max_seq_len)

        self.layers = nn.ModuleList(
            [
                ZeroCopyCrossModalLayer(
                    vis_in_dim=in_dim,
                    d_model=self.d_model,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim,
                    rope=self.rope,
                    eps=eps,
                )
                for in_dim in vis_channels
            ]
        )
        self.out_norm = RMSNorm(self.d_model, eps=eps)
        self.pool_score = nn.Linear(self.d_model, 1, bias=False)

    def set_backend(self, backend: str) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}")
        self.backend = backend

    def forward(
        self,
        vis_feats: Dict[str, torch.Tensor],
        text_tokens: torch.Tensor,
        cu_seqlens_self: Optional[torch.Tensor] = None,
        cu_seqlens_q_cross: Optional[torch.Tensor] = None,
        query_to_img_idx: Optional[torch.Tensor] = None,
        max_seqlen_self: Optional[int] = None,
        max_seqlen_q_cross: Optional[int] = None,
        padding_mask: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        active_backend = self.backend if backend is None else backend
        if active_backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={active_backend!r}")

        if active_backend == "pytorch_batched":
            if padding_mask is None or query_to_img_idx is None:
                raise ValueError("padding_mask and query_to_img_idx are required for pytorch_batched")
            mask_b = padding_mask.bool()
            x = text_tokens.masked_fill(~mask_b.unsqueeze(-1), 0.0)
            for key, layer in zip(self.scale_keys, self.layers):
                x = layer.forward_batched(x, mask_b, vis_feats[key], query_to_img_idx)

            h = self.out_norm(x).masked_fill(~mask_b.unsqueeze(-1), 0.0)
            eos_pos = mask_b.long().sum(dim=1) - 1
            batch_idx = torch.arange(h.shape[0], device=h.device)
            eos = h[batch_idx, eos_pos]

            scores = linear_match_dtype(h, self.pool_score).squeeze(-1).float()
            scores = scores.masked_fill(~mask_b, float("-inf"))
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            pooled = (h.float() * weights).sum(dim=1).to(dtype=h.dtype)
            t_grounded = eos + pooled
            return {
                "text_tokens_padded": h,
                "t_grounded": t_grounded,
            }

        if cu_seqlens_self is None or cu_seqlens_q_cross is None:
            raise ValueError("cu_seqlens_self and cu_seqlens_q_cross are required for varlen backends")

        if max_seqlen_self is None and cu_seqlens_self.numel() > 1:
            max_seqlen_self = int((cu_seqlens_self[1:] - cu_seqlens_self[:-1]).max().item())
        if max_seqlen_q_cross is None and cu_seqlens_q_cross.numel() > 1:
            max_seqlen_q_cross = int((cu_seqlens_q_cross[1:] - cu_seqlens_q_cross[:-1]).max().item())

        x = as_fp16(text_tokens) if active_backend == "kernel" else text_tokens
        for key, layer in zip(self.scale_keys, self.layers):
            x = layer.forward_packed(
                x_packed=x,
                vis_feat=vis_feats[key],
                cu_seqlens_self=cu_seqlens_self,
                cu_seqlens_q_cross=cu_seqlens_q_cross,
                max_seqlen_self=max_seqlen_self,
                max_seqlen_q_cross=max_seqlen_q_cross,
                backend=active_backend,
            )

        h = self.out_norm(x)
        eos = gather_eos_tokens(h, cu_seqlens_self)
        scores = linear_match_dtype(h, self.pool_score).squeeze(-1)
        pooled = segment_softmax_pool(h, scores, cu_seqlens_self)
        t_grounded = eos + pooled
        return {
            "text_tokens_packed": h,
            "t_grounded": t_grounded,
        }


__all__ = [
    "ZeroCopyCrossModalLayer",
    "ZeroCopyCrossModalDecoder",
]
