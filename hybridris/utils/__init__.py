"""Utility helpers for HybridRIS."""

from hybridris.utils.config import deep_merge, load_config, parse_cli_overrides, save_config
from hybridris.utils.logging import (
    SecretRedactingFilter,
    detect_runtime_env,
    get_default_data_dir,
    get_logger,
    get_tqdm,
    redact_secrets,
    silence_hf_progress_bars,
)
from hybridris.utils.seed import capture_rng_states, restore_rng_states, seed_everything

__all__ = [
    "deep_merge",
    "parse_cli_overrides",
    "load_config",
    "save_config",
    "detect_runtime_env",
    "get_default_data_dir",
    "get_logger",
    "get_tqdm",
    "silence_hf_progress_bars",
    "redact_secrets",
    "SecretRedactingFilter",
    "seed_everything",
    "capture_rng_states",
    "restore_rng_states",
]

try:
    from hybridris.utils.packed_ops import (
        build_2d_coord_grid,
        build_2d_sincos_pos_embed,
        build_cu_seqlens,
        build_dual_cu_seqlens,
        build_image_kv_cu_seqlens,
        cu_seqlens_to_segment_ids,
        gather_eos_tokens,
        pack_sequences,
        packed_to_padded,
        pad_sequences,
        padded_to_packed,
        segment_softmax_pool,
    )

    __all__ += [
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
except ImportError:
    pass
