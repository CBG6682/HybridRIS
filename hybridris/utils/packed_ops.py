"""Variable-length sequence packing, Dual cu_seqlens construction, and 2D spatial embeddings."""

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch


# =========================================================================
# 1. Dual cu_seqlens & Packing / Padding Utilities
# =========================================================================
def build_cu_seqlens(
    lengths: Union[Sequence[int], torch.Tensor],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build contiguous int32 cumulative sequence offsets of shape (N + 1,)."""
    if isinstance(lengths, torch.Tensor):
        target_device = device if device is not None else lengths.device
        len_t = lengths.to(device=target_device, dtype=torch.int64)
    else:
        len_list = [int(v) for v in lengths]
        len_t = torch.tensor(len_list, dtype=torch.int64, device=device)

    n = int(len_t.numel())
    cu = torch.zeros((n + 1,), dtype=torch.int32, device=len_t.device)
    if n > 0:
        cu[1:] = torch.cumsum(len_t, dim=0, dtype=torch.int32)
    return cu.contiguous()


def build_dual_cu_seqlens(
    query_lengths: Union[Sequence[int], torch.Tensor],
    queries_per_image: Union[Sequence[int], torch.Tensor],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Build Dual cu_seqlens metadata for Multi-Image x Multi-Query batches.

    cu_seqlens_self keeps each sentence isolated (Self-Attn / DeltaNet), while
    cu_seqlens_q_cross groups all sentences belonging to the same image (Cross-Attn).
    """
    q_lens = (
        [int(v) for v in query_lengths.tolist()]
        if isinstance(query_lengths, torch.Tensor)
        else [int(v) for v in query_lengths]
    )
    k_list = (
        [int(v) for v in queries_per_image.tolist()]
        if isinstance(queries_per_image, torch.Tensor)
        else [int(v) for v in queries_per_image]
    )

    if len(k_list) == 0:
        raise ValueError("queries_per_image must not be empty")
    if any(k <= 0 for k in k_list):
        raise ValueError(f"All entries in queries_per_image must be > 0, got {k_list}")
    if sum(k_list) != len(q_lens):
        raise ValueError(
            f"sum(queries_per_image)={sum(k_list)} does not match len(query_lengths)={len(q_lens)}"
        )
    if any(length <= 0 for length in q_lens):
        raise ValueError(f"All query_lengths must be > 0, got {q_lens}")

    img_q_lens = []
    offset = 0
    for k in k_list:
        img_q_lens.append(sum(q_lens[offset : offset + k]))
        offset += k

    cu_seqlens_self = build_cu_seqlens(q_lens, device=device)
    cu_seqlens_q_cross = build_cu_seqlens(img_q_lens, device=device)
    query_to_img_idx = torch.repeat_interleave(
        torch.arange(len(k_list), dtype=torch.int64, device=device),
        torch.tensor(k_list, dtype=torch.int64, device=device),
    )
    eos_indices = (cu_seqlens_self[1:].long() - 1).contiguous()

    return {
        "cu_seqlens_self": cu_seqlens_self,
        "cu_seqlens_q_cross": cu_seqlens_q_cross,
        "query_to_img_idx": query_to_img_idx,
        "eos_indices": eos_indices,
        "max_seqlen_self": max(q_lens),
        "max_seqlen_q_cross": max(img_q_lens),
    }


def build_image_kv_cu_seqlens(
    batch_images: int,
    num_tokens_per_image: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build contiguous int32 offsets [0, M, 2M, ..., B_img * M] for image KV grids."""
    if batch_images < 0 or num_tokens_per_image < 0:
        raise ValueError("batch_images and num_tokens_per_image must be non-negative")
    return (
        torch.arange(batch_images + 1, dtype=torch.int32, device=device) * int(num_tokens_per_image)
    ).contiguous()


def pack_sequences(token_seqs: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Concatenate variable-length tensors (L_i, ...) into (L_total, ...) with cu_seqlens."""
    if len(token_seqs) == 0:
        raise ValueError("token_seqs must not be empty")
    lengths = [int(seq.shape[0]) for seq in token_seqs]
    cu_seqlens = build_cu_seqlens(lengths, device=token_seqs[0].device)
    packed = torch.cat([seq.contiguous() for seq in token_seqs], dim=0).contiguous()
    max_seqlen = max(lengths) if lengths else 0
    return packed, cu_seqlens, max_seqlen


def pad_sequences(
    token_seqs: Sequence[torch.Tensor],
    pad_value: Union[int, float] = 0,
    fixed_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length tensors (L_i, ...) into (N, L_max, ...) and boolean mask."""
    if len(token_seqs) == 0:
        raise ValueError("token_seqs must not be empty")
    n = len(token_seqs)
    first = token_seqs[0]
    max_len = int(fixed_len) if fixed_len is not None else max(int(s.shape[0]) for s in token_seqs)

    padded = torch.full(
        (n, max_len, *first.shape[1:]),
        pad_value,
        dtype=first.dtype,
        device=first.device,
    )
    padding_mask = torch.zeros((n, max_len), dtype=torch.bool, device=first.device)
    for idx, seq in enumerate(token_seqs):
        valid_len = min(int(seq.shape[0]), max_len)
        if valid_len > 0:
            padded[idx, :valid_len] = seq[:valid_len]
            padding_mask[idx, :valid_len] = True
    return padded, padding_mask


def packed_to_padded(
    x_packed: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: Optional[int] = None,
    pad_value: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack a 1D packed tensor (L_total, ...) into padded (N, L_max, ...) and mask."""
    n = max(0, int(cu_seqlens.shape[0]) - 1)
    if n == 0:
        max_l = int(max_seqlen) if max_seqlen is not None else 0
        return (
            x_packed.new_full((0, max_l, *x_packed.shape[1:]), pad_value),
            torch.zeros((0, max_l), dtype=torch.bool, device=x_packed.device),
        )

    cu_list = cu_seqlens.tolist()
    lengths = [int(cu_list[i + 1]) - int(cu_list[i]) for i in range(n)]
    max_l = int(max_seqlen) if max_seqlen is not None else max(lengths)

    padded = torch.full(
        (n, max_l, *x_packed.shape[1:]),
        pad_value,
        dtype=x_packed.dtype,
        device=x_packed.device,
    )
    padding_mask = torch.zeros((n, max_l), dtype=torch.bool, device=x_packed.device)
    for i in range(n):
        start, end = int(cu_list[i]), int(cu_list[i + 1])
        valid_len = min(end - start, max_l)
        if valid_len > 0:
            padded[i, :valid_len] = x_packed[start : start + valid_len]
            padding_mask[i, :valid_len] = True
    return padded, padding_mask


def padded_to_packed(
    x_padded: torch.Tensor,
    padding_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack a padded tensor (N, L_max, ...) using boolean padding_mask (True = valid)."""
    mask_b = padding_mask.bool()
    lengths = mask_b.sum(dim=1, dtype=torch.int32)
    cu_seqlens = build_cu_seqlens(lengths, device=x_padded.device)
    max_seqlen = int(lengths.max().item()) if lengths.numel() > 0 else 0
    x_packed = x_padded[mask_b].contiguous()
    return x_packed, cu_seqlens, max_seqlen


# =========================================================================
# 2. Packed Segment Pooling & EOS Extraction
# =========================================================================
def gather_eos_tokens(
    x_packed: torch.Tensor,
    cu_seqlens_self: torch.Tensor,
) -> torch.Tensor:
    """Gather the final token ([EOS]) of each sequence at cu_seqlens_self[1:] - 1."""
    if cu_seqlens_self.numel() <= 1:
        return x_packed.new_empty((0, *x_packed.shape[1:]))
    lengths = cu_seqlens_self[1:] - cu_seqlens_self[:-1]
    if not torch.all(lengths > 0):
        raise ValueError("Cannot gather [EOS] from empty sequences in cu_seqlens_self")
    eos_indices = cu_seqlens_self[1:].long() - 1
    return x_packed[eos_indices].contiguous()


def cu_seqlens_to_segment_ids(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Map each packed token index to its segment index in [0, N - 1]."""
    n = int(cu_seqlens.shape[0]) - 1
    if n <= 0:
        return torch.empty((0,), dtype=torch.int64, device=cu_seqlens.device)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    return torch.repeat_interleave(
        torch.arange(n, dtype=torch.int64, device=cu_seqlens.device),
        lengths,
    )


def segment_softmax_pool(
    x_packed: torch.Tensor,
    scores: torch.Tensor,
    cu_seqlens_self: torch.Tensor,
) -> torch.Tensor:
    """Differentiable per-sentence softmax attention pooling on packed tokens."""
    n = max(0, int(cu_seqlens_self.shape[0]) - 1)
    dim = int(x_packed.shape[1])
    if n == 0 or x_packed.shape[0] == 0:
        return x_packed.new_zeros((n, dim))

    seg_ids = cu_seqlens_to_segment_ids(cu_seqlens_self)
    scores_f = scores.float()

    # Subtract per-segment maximum without tracking gradients for numerical stability.
    with torch.no_grad():
        seg_max = torch.full((n,), float("-inf"), dtype=torch.float32, device=x_packed.device)
        seg_max = seg_max.scatter_reduce(0, seg_ids, scores_f, reduce="amax", include_self=True)
        seg_max = torch.where(torch.isfinite(seg_max), seg_max, torch.zeros_like(seg_max))

    exp_scores = torch.exp(scores_f - seg_max[seg_ids])
    denom = (
        torch.zeros((n,), dtype=torch.float32, device=x_packed.device)
        .index_add(0, seg_ids, exp_scores)
        .clamp(min=1e-12)
    )
    weights = exp_scores / denom[seg_ids]

    pooled = torch.zeros((n, dim), dtype=torch.float32, device=x_packed.device).index_add(
        0, seg_ids, x_packed.float() * weights.unsqueeze(-1)
    )
    return pooled.to(dtype=x_packed.dtype)


# =========================================================================
# 3. 2D Spatial Positional Embeddings & CoordConv Grids
# =========================================================================
def build_2d_sincos_pos_embed(
    height: int,
    width: int,
    dim: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Build flattened (H * W, dim) 2D sinusoidal positional embedding (dim % 4 == 0)."""
    if dim % 4 != 0:
        raise ValueError(f"2D sinusoidal embedding dim must be divisible by 4, got {dim}")
    quarter_dim = dim // 4
    omega = torch.arange(quarter_dim, dtype=torch.float32, device=device) / quarter_dim
    omega = 1.0 / (temperature ** omega)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    out_y = grid_y.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = grid_x.reshape(-1, 1) * omega.unsqueeze(0)

    emb_y = torch.cat((torch.sin(out_y), torch.cos(out_y)), dim=1)
    emb_x = torch.cat((torch.sin(out_x), torch.cos(out_x)), dim=1)
    return torch.cat((emb_y, emb_x), dim=1).to(dtype=dtype).contiguous()


def build_2d_coord_grid(
    batch_size: int,
    height: int,
    width: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized [-1, 1] CoordConv tensor of shape (B, 2, H, W) with (x, y)."""
    x_range = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    y_range = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(y_range, x_range, indexing="ij")
    coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
    return coords.expand(batch_size, -1, -1, -1).contiguous()


__all__ = [
    "build_cu_seqlens",
    "build_dual_cu_seqlens",
    "build_image_kv_cu_seqlens",
    "pack_sequences",
    "pad_sequences",
    "packed_to_padded",
    "padded_to_packed",
    "gather_eos_tokens",
    "cu_seqlens_to_segment_ids",
    "segment_softmax_pool",
    "build_2d_sincos_pos_embed",
    "build_2d_coord_grid",
]
