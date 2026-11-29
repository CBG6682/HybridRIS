"""Core building blocks and Master-Weight FP16 wrappers for CUDA kernels."""

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_third_party_paths() -> None:
    """Add vendored CUDA packages to sys.path when not installed in site-packages."""
    repo_root = Path(__file__).resolve().parents[2]
    for sub in ("Varlen-Gated-DeltaNet", "Varlen-Attention"):
        cand = str(repo_root / "third_party" / sub)
        if Path(cand).is_dir() and cand not in sys.path:
            sys.path.append(cand)


ensure_third_party_paths()

from deltanet_v2.model import DeltaBlock  # noqa: E402
from deltanet_v2.ops import apply_deltablock  # noqa: E402
from varlen_transformer.model import FlashGQA, RotaryPositionalEmbedding  # noqa: E402
from varlen_transformer.ops import (  # noqa: E402
    varlen_cross_gqa_attention,
    varlen_gqa_attention,
)


def as_fp16(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Cast tensor to FP16 when needed; no-op if already FP16."""
    if tensor is None:
        return None
    return tensor if tensor.dtype == torch.float16 else tensor.to(torch.float16)


def linear_match_dtype(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """Apply linear projection while matching weight/bias dtype to x (for FP16 kernel streams)."""
    weight = linear.weight if linear.weight.dtype == x.dtype else linear.weight.to(x.dtype)
    bias = None
    if linear.bias is not None:
        bias = linear.bias if linear.bias.dtype == x.dtype else linear.bias.to(x.dtype)
    return F.linear(x, weight, bias)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return (x32 * rstd).to(x.dtype) * weight


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network matching DeltaBlock MLP structure."""

    def __init__(self, d_model: int, hidden_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=bias)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = linear_match_dtype(x, self.w_gate_up).chunk(2, dim=-1)
        return linear_match_dtype(F.silu(gate) * up, self.w_down)


class MasterWeightDeltaBlock(nn.Module):
    """
    Wrapper around deltanet_v2.DeltaBlock keeping FP32 master weights during training.

    Casts weights/activations to FP16 only at the CUDA kernel boundary and sets
    output_conv_state=False to skip unnecessary decode buffer allocation.
    """

    def __init__(
        self,
        d_model: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        d_k: int = 64,
        d_v: int = 64,
        chunk_size: int = 64,
        conv_size: int = 4,
        hidden_dim: int = 1536,
        allow_neg_eigval: bool = False,
        beta_guard: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.block = DeltaBlock(
            d_model=d_model,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            d_k=d_k,
            d_v=d_v,
            chunk_size=chunk_size,
            conv_size=conv_size,
            hidden_dim=hidden_dim,
            allow_neg_eigval=allow_neg_eigval,
            beta_guard=beta_guard,
            eps=eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        backend: str = "kernel",
    ) -> torch.Tensor:
        if backend == "kernel":
            if cu_seqlens is None:
                raise ValueError("cu_seqlens is required when backend='kernel'")
            b = self.block
            norm1_w, norm2_w, mlp_gu_w, mlp_down_w = b._mlp_params()
            y_packed, _, _ = apply_deltablock(
                x=as_fp16(x.contiguous()),
                cu_seqlens=cu_seqlens.contiguous(),
                past_states=None,
                past_conv_state=None,
                W_proj=as_fp16(b.W_proj.weight),
                conv_weight=as_fp16(b.conv_weight),
                A_log=b.A_log.float(),
                dt_bias=b.dt_bias.float(),
                o_norm_weight=as_fp16(b.o_norm_weight),
                W_out=as_fp16(b.W_out.weight),
                num_q_heads=b.num_q_heads,
                num_kv_heads=b.num_kv_heads,
                norm1_weight=as_fp16(norm1_w),
                norm2_weight=as_fp16(norm2_w),
                mlp_W_gate_up=as_fp16(mlp_gu_w),
                mlp_W_down=as_fp16(mlp_down_w),
                d_k=b.d_k,
                d_v=b.d_v,
                conv_size=b.conv_size,
                chunk_size=b.chunk_size,
                scale=b.scale,
                eps=b.eps,
                allow_neg_eigval=b.allow_neg_eigval,
                beta_guard=b.beta_guard,
                output_conv_state=False,
            )
            return y_packed

        if backend == "pytorch_varlen":
            y, _, _ = self.block(
                x,
                cu_seqlens=cu_seqlens,
                use_kernel=False,
                varlen=True,
            )
            return y

        if backend == "pytorch_batched":
            y, _, _ = self.block(
                x,
                padding_mask=padding_mask,
                use_kernel=False,
                varlen=False,
            )
            return y

        raise ValueError(f"Unsupported backend={backend!r}")


class MasterWeightFlashGQA(nn.Module):
    """Wrapper around varlen_transformer.FlashGQA supporting FP32 master weights + FP16 kernels."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads_q: int = 8,
        num_heads_kv: int = 4,
        rope: Optional[RotaryPositionalEmbedding] = None,
        is_cross_attention: bool = False,
        context_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.attn = FlashGQA(
            embed_dim=embed_dim,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            rope=rope,
            dropout=0.0,
            bias=False,
            is_cross_attention=is_cross_attention,
            context_dim=context_dim,
            mode="kernel",
        )

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        backend: str = "kernel",
    ) -> torch.Tensor:
        if backend == "kernel":
            if cu_seqlens_q is None:
                raise ValueError("cu_seqlens_q is required when backend='kernel'")
            a = self.attn
            x_fp16 = as_fp16(x.contiguous())
            if a.is_cross_attention:
                if context is None or cu_seqlens_k is None:
                    raise ValueError("Cross-attention requires context and cu_seqlens_k")
                return varlen_cross_gqa_attention(
                    x=x_fp16,
                    context=as_fp16(context.contiguous()),
                    w_q=as_fp16(a.q_proj.weight),
                    w_kv=as_fp16(a.kv_proj.weight),
                    w_out=as_fp16(a.out_proj.weight),
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    h_q=a.num_heads_q,
                    h_kv=a.num_heads_kv,
                    cos=None,
                    sin=None,
                    offsets=None,
                )

            eff_max_q = (
                int(max_seqlen_q)
                if max_seqlen_q is not None
                else (
                    int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
                    if cu_seqlens_q.numel() > 1
                    else 0
                )
            )
            cos, sin = a._resolve_rope_tables(eff_max_q, x.device, torch.float16)
            return varlen_gqa_attention(
                x=x_fp16,
                w_qkv=as_fp16(a.qkv_proj.weight),
                w_out=as_fp16(a.out_proj.weight),
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=eff_max_q,
                h_q=a.num_heads_q,
                h_kv=a.num_heads_kv,
                cos=cos,
                sin=sin,
                is_causal=is_causal,
                offsets=None,
            )

        if backend == "pytorch_varlen":
            return self.attn(
                x=x,
                context=context,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                is_causal=is_causal,
                mode="varlen_ref",
            )

        if backend == "pytorch_batched":
            attn_mask = None if self.attn.is_cross_attention else padding_mask
            out = self.attn(
                x=x,
                context=context,
                attn_mask=attn_mask,
                is_causal=False if self.attn.is_cross_attention else is_causal,
                mode="batched_sdpa",
            )
            if padding_mask is not None:
                out = out.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
            return out

        raise ValueError(f"Unsupported backend={backend!r}")


class VarlenAttentionBlock(nn.Module):
    """Pre-RMSNorm Self-Attention + SwiGLU block using VarlenFlashGQA."""

    def __init__(
        self,
        d_model: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        hidden_dim: int = 1536,
        rope: Optional[RotaryPositionalEmbedding] = None,
        is_causal: bool = True,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.is_causal = bool(is_causal)
        self.norm1 = RMSNorm(d_model, eps=eps)
        self.attn = MasterWeightFlashGQA(
            embed_dim=d_model,
            num_heads_q=num_q_heads,
            num_heads_kv=num_kv_heads,
            rope=rope,
            is_cross_attention=False,
        )
        self.norm2 = RMSNorm(d_model, eps=eps)
        self.mlp = SwiGLU(d_model=d_model, hidden_dim=hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        padding_mask: Optional[torch.Tensor] = None,
        backend: str = "kernel",
    ) -> torch.Tensor:
        h = self.attn(
            self.norm1(x),
            cu_seqlens_q=cu_seqlens,
            max_seqlen_q=max_seqlen,
            padding_mask=padding_mask,
            is_causal=self.is_causal,
            backend=backend,
        )
        x = x + h
        if backend == "pytorch_batched" and padding_mask is not None:
            x = x.masked_fill(~padding_mask.unsqueeze(-1), 0.0)

        x = x + self.mlp(self.norm2(x))
        if backend == "pytorch_batched" and padding_mask is not None:
            x = x.masked_fill(~padding_mask.unsqueeze(-1), 0.0)
        return x


__all__ = [
    "ensure_third_party_paths",
    "as_fp16",
    "linear_match_dtype",
    "RMSNorm",
    "SwiGLU",
    "MasterWeightDeltaBlock",
    "MasterWeightFlashGQA",
    "VarlenAttentionBlock",
    "RotaryPositionalEmbedding",
]
