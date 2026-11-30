"""Training, evaluation, and HuggingFace Hub checkpoint management engines."""

from hybridris.engine.hf_checkpoint import (
    HFCheckpointManager,
    get_runtime_env_tag,
    resolve_hf_token,
)

__all__ = [
    "resolve_hf_token",
    "get_runtime_env_tag",
    "HFCheckpointManager",
]

try:
    from hybridris.engine.evaluator import (
        RISMetricMeter,
        compute_mask_iou,
        compute_selection_and_mask_decomposition,
        evaluate_ris_model,
    )
    from hybridris.engine.trainer_distill import Stage1DistillTrainer, build_cosine_warmup_scheduler
    from hybridris.engine.trainer_seg import Stage2SegTrainer

    __all__ += [
        "compute_mask_iou",
        "compute_selection_and_mask_decomposition",
        "RISMetricMeter",
        "evaluate_ris_model",
        "build_cosine_warmup_scheduler",
        "Stage1DistillTrainer",
        "Stage2SegTrainer",
    ]
except ImportError:
    pass
