"""Neural network architectures and baselines for HybridRIS."""

__all__ = []

try:
    from hybridris.models.baseline_cris import BaselineCRIS
    from hybridris.models.blocks import (
        MasterWeightDeltaBlock,
        MasterWeightFlashGQA,
        RMSNorm,
        RotaryPositionalEmbedding,
        SwiGLU,
        VarlenAttentionBlock,
    )
    from hybridris.models.cross_modal_decoder import (
        ZeroCopyCrossModalDecoder,
        ZeroCopyCrossModalLayer,
    )
    from hybridris.models.fpn_decoder import SharedVisualFPNDecoder
    from hybridris.models.hybrid_ris import HybridRIS
    from hybridris.models.mask_head import DynamicMaskHead
    from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder
    from hybridris.models.vision_backbone import CLIPRN50Backbone, DummyVisionBackbone

    __all__ += [
        "RMSNorm",
        "SwiGLU",
        "RotaryPositionalEmbedding",
        "MasterWeightDeltaBlock",
        "MasterWeightFlashGQA",
        "VarlenAttentionBlock",
        "CLIPRN50Backbone",
        "DummyVisionBackbone",
        "CLIPTeacherTextEncoder",
        "HybridVarlenTextEncoder",
        "SharedVisualFPNDecoder",
        "ZeroCopyCrossModalLayer",
        "ZeroCopyCrossModalDecoder",
        "DynamicMaskHead",
        "HybridRIS",
        "BaselineCRIS",
    ]
except ImportError:
    pass
