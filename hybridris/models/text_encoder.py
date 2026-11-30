"""Frozen CLIP Teacher text encoder and Hybrid 3:1 Varlen Student text encoder."""

from typing import Dict, Optional

import torch
import torch.nn as nn

from hybridris.models.blocks import (
    MasterWeightDeltaBlock,
    RMSNorm,
    RotaryPositionalEmbedding,
    VarlenAttentionBlock,
    as_fp16,
    linear_match_dtype,
)
from hybridris.utils.packed_ops import gather_eos_tokens


def _effective_attention_mask_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Return attention mask dtype matching query tensors under active AMP autocast or native dtype."""
    dev_type = tensor.device.type
    try:
        autocast_on = torch.is_autocast_enabled(dev_type)
    except TypeError:
        autocast_on = (dev_type == "cuda") and torch.is_autocast_enabled()
    if autocast_on:
        try:
            return torch.get_autocast_dtype(dev_type)
        except (AttributeError, TypeError):
            return torch.get_autocast_gpu_dtype() if dev_type == "cuda" else tensor.dtype
    return tensor.dtype


def _is_transformer_batch_first(transformer: nn.Module) -> bool:
    """Detect whether a CLIP-style Transformer expects (B, L, D) instead of (L, B, D)."""
    if hasattr(transformer, "batch_first"):
        return bool(getattr(transformer, "batch_first"))
    resblocks = getattr(transformer, "resblocks", None)
    if resblocks is not None and len(resblocks) > 0:
        attn = getattr(resblocks[0], "attn", None)
        if isinstance(attn, nn.MultiheadAttention):
            return bool(getattr(attn, "batch_first", False))
        if attn is not None:
            # open_clip Attention calls F.scaled_dot_product_attention directly on (B, L, D).
            return bool(getattr(attn, "batch_first", True))
    layers = getattr(transformer, "layers", None)
    if layers is not None and len(layers) > 0:
        sa = getattr(layers[0], "self_attn", None)
        if sa is not None:
            return bool(getattr(sa, "batch_first", False))
    return False


def _run_clip_transformer(
    transformer: nn.Module,
    x: torch.Tensor,
    attn_mask_buf: Optional[torch.Tensor],
    seq_len: int,
) -> torch.Tensor:
    """Execute CLIP text transformer with layout detection and AMP-safe causal mask dtype."""
    mask_dtype = _effective_attention_mask_dtype(x)
    if attn_mask_buf is not None:
        causal_mask = attn_mask_buf[:seq_len, :seq_len].to(device=x.device, dtype=mask_dtype)
    else:
        causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=mask_dtype)
        causal_mask = torch.triu(causal_mask, diagonal=1)

    batch_first = _is_transformer_batch_first(transformer)
    inp = x if batch_first else x.permute(1, 0, 2)
    if isinstance(transformer, nn.TransformerEncoder):
        out = transformer(inp, mask=causal_mask)
    else:
        out = transformer(inp, attn_mask=causal_mask)
    return out if batch_first else out.permute(1, 0, 2)


class CLIPTeacherTextEncoder(nn.Module):
    """Frozen OpenAI/OpenCLIP text encoder teacher with dynamic L_max positional slicing."""

    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = getattr(clip_model, "text_projection", None)
        attn_mask = getattr(clip_model, "attn_mask", None)
        if attn_mask is not None:
            self.register_buffer("attn_mask", attn_mask.detach().clone(), persistent=False)
        else:
            self.attn_mask = None

        self.d_model = int(self.token_embedding.embedding_dim)
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                self.embed_dim = int(self.text_projection.out_features)
            else:
                self.embed_dim = int(self.text_projection.shape[1])
        else:
            self.embed_dim = self.d_model

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode: bool = True) -> "CLIPTeacherTextEncoder":
        super().train(False)
        return self

    def get_token_embedding_weight(self) -> torch.Tensor:
        """Return detached token embedding weight (vocab_size, d_model)."""
        return self.token_embedding.weight.detach().clone()

    def get_text_projection_weight(self) -> Optional[torch.Tensor]:
        """Return detached projection weight shaped (embed_dim, d_model) for nn.Linear."""
        if self.text_projection is None:
            return None
        if isinstance(self.text_projection, nn.Linear):
            return self.text_projection.weight.detach().clone()
        return self.text_projection.detach().t().contiguous()

    @torch.no_grad()
    def forward(
        self,
        input_ids_padded: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        seq_len = int(input_ids_padded.shape[1])
        weight_dtype = self.token_embedding.weight.dtype

        x = self.token_embedding(input_ids_padded).to(dtype=weight_dtype)
        x = x + self.positional_embedding[:seq_len].to(dtype=weight_dtype, device=x.device)
        x = _run_clip_transformer(self.transformer, x, self.attn_mask, seq_len)

        h_padded = self.ln_final(x)

        if padding_mask is not None:
            eos_pos = padding_mask.long().sum(dim=1) - 1
        else:
            eos_pos = input_ids_padded.argmax(dim=-1)
        batch_idx = torch.arange(input_ids_padded.shape[0], device=h_padded.device)
        eos_feat = h_padded[batch_idx, eos_pos]

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                t_sent = self.text_projection(eos_feat)
            else:
                t_sent = eos_feat @ self.text_projection.to(dtype=eos_feat.dtype, device=eos_feat.device)
        else:
            t_sent = eos_feat

        out: Dict[str, torch.Tensor] = {
            "h_padded": h_padded,
            "t_sent": t_sent,
        }
        if padding_mask is not None:
            out["h_packed"] = h_padded[padding_mask.bool()].contiguous()
        return out


class HybridVarlenTextEncoder(nn.Module):
    """
    8-layer 3:1 Hybrid Text Encoder (2x [3 DeltaBlock + 1 Causal RoPE VarlenAttn]).

    Supports shared weights across 'kernel', 'pytorch_varlen', and 'pytorch_batched'.
    """

    VALID_BACKENDS = ("kernel", "pytorch_varlen", "pytorch_batched")

    def __init__(
        self,
        vocab_size: int = 49408,
        d_model: int = 512,
        embed_dim: int = 1024,
        num_macro_blocks: int = 2,
        delta_per_block: int = 3,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        hidden_dim: int = 1536,
        chunk_size: int = 64,
        conv_size: int = 4,
        max_seq_len: int = 512,
        backend: str = "kernel",
        freeze_token_embedding: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {self.VALID_BACKENDS}")

        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.num_macro_blocks = int(num_macro_blocks)
        self.delta_per_block = int(delta_per_block)
        self.head_dim = self.d_model // int(num_q_heads)
        self.backend = backend

        self.token_embedding = nn.Embedding(vocab_size, self.d_model)
        self.token_embedding.weight.requires_grad = not freeze_token_embedding

        self.rope = RotaryPositionalEmbedding(dim=self.head_dim, max_seq_len=max_seq_len)

        layers = []
        for _ in range(self.num_macro_blocks):
            for _ in range(self.delta_per_block):
                layers.append(
                    MasterWeightDeltaBlock(
                        d_model=self.d_model,
                        num_q_heads=num_q_heads,
                        num_kv_heads=num_kv_heads,
                        d_k=self.head_dim,
                        d_v=self.head_dim,
                        chunk_size=chunk_size,
                        conv_size=conv_size,
                        hidden_dim=hidden_dim,
                        allow_neg_eigval=False,
                        beta_guard=True,
                        eps=eps,
                    )
                )
            layers.append(
                VarlenAttentionBlock(
                    d_model=self.d_model,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    hidden_dim=hidden_dim,
                    rope=self.rope,
                    is_causal=True,
                    eps=eps,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.final_norm = RMSNorm(self.d_model, eps=eps)
        self.sent_proj = nn.Linear(self.d_model, self.embed_dim, bias=False)

    def set_backend(self, backend: str) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}")
        self.backend = backend

    def init_from_clip_teacher(
        self,
        teacher: CLIPTeacherTextEncoder,
        freeze_token_embedding: bool = True,
    ) -> None:
        """Copy frozen CLIP token embeddings and initialize sentence projection from CLIP."""
        with torch.no_grad():
            tok_w = teacher.get_token_embedding_weight().to(
                device=self.token_embedding.weight.device,
                dtype=self.token_embedding.weight.dtype,
            )
            self.token_embedding.weight.copy_(tok_w)
            proj_w = teacher.get_text_projection_weight()
            if proj_w is not None and tuple(proj_w.shape) == tuple(self.sent_proj.weight.shape):
                self.sent_proj.weight.copy_(
                    proj_w.to(
                        device=self.sent_proj.weight.device,
                        dtype=self.sent_proj.weight.dtype,
                    )
                )
        self.token_embedding.weight.requires_grad = not freeze_token_embedding

    def forward(
        self,
        input_ids_packed: Optional[torch.Tensor] = None,
        cu_seqlens_self: Optional[torch.Tensor] = None,
        max_seqlen_self: Optional[int] = None,
        input_ids_padded: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        active_backend = self.backend if backend is None else backend
        if active_backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={active_backend!r}")

        if active_backend == "pytorch_batched":
            if input_ids_padded is None or padding_mask is None:
                raise ValueError("input_ids_padded and padding_mask are required for pytorch_batched")
            mask_b = padding_mask.bool()
            x = self.token_embedding(input_ids_padded)
            x = x.masked_fill(~mask_b.unsqueeze(-1), 0.0)

            for layer in self.layers:
                if isinstance(layer, MasterWeightDeltaBlock):
                    x = layer(x, padding_mask=mask_b, backend=active_backend)
                else:
                    x = layer(x, padding_mask=mask_b, backend=active_backend)

            h_padded = self.final_norm(x).masked_fill(~mask_b.unsqueeze(-1), 0.0)
            eos_pos = mask_b.long().sum(dim=1) - 1
            batch_idx = torch.arange(input_ids_padded.shape[0], device=h_padded.device)
            eos_feat = h_padded[batch_idx, eos_pos]
            t_sent = linear_match_dtype(eos_feat, self.sent_proj)
            return {
                "h_padded": h_padded,
                "padding_mask": mask_b,
                "t_sent": t_sent,
            }

        if input_ids_packed is None or cu_seqlens_self is None:
            raise ValueError("input_ids_packed and cu_seqlens_self are required for varlen backends")

        x = self.token_embedding(input_ids_packed)
        if active_backend == "kernel":
            x = as_fp16(x)

        if max_seqlen_self is None and cu_seqlens_self.numel() > 1:
            max_seqlen_self = int((cu_seqlens_self[1:] - cu_seqlens_self[:-1]).max().item())

        for layer in self.layers:
            if isinstance(layer, MasterWeightDeltaBlock):
                x = layer(x, cu_seqlens=cu_seqlens_self, backend=active_backend)
            else:
                x = layer(
                    x,
                    cu_seqlens=cu_seqlens_self,
                    max_seqlen=max_seqlen_self,
                    backend=active_backend,
                )

        h_packed = self.final_norm(x)
        eos_feat = gather_eos_tokens(h_packed, cu_seqlens_self)
        t_sent = linear_match_dtype(eos_feat, self.sent_proj)
        return {
            "h_packed": h_packed,
            "t_sent": t_sent,
        }


__all__ = [
    "CLIPTeacherTextEncoder",
    "HybridVarlenTextEncoder",
]
