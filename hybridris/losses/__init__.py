"""Loss modules for Stage 1 text distillation and Stage 2 segmentation."""

__all__ = []

try:
    from hybridris.losses.distill_loss import DistillLoss
    from hybridris.losses.seg_loss import (
        BinaryTextPixelContrastiveLoss,
        DiceLoss,
        OverlapMaskedInterQueryContrastiveLoss,
        RISSegmentationLoss,
    )

    __all__ += [
        "DistillLoss",
        "DiceLoss",
        "BinaryTextPixelContrastiveLoss",
        "OverlapMaskedInterQueryContrastiveLoss",
        "RISSegmentationLoss",
    ]
except ImportError:
    pass
