"""Top-level HybridRIS model assembling Vision Backbone, Hybrid Text Encoder, FPN, and Decoder."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from hybridris.models.cross_modal_decoder import ZeroCopyCrossModalDecoder
from hybridris.models.fpn_decoder import SharedVisualFPNDecoder
from hybridris.models.mask_head import DynamicMaskHead
from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder
from hybridris.models.vision_backbone import CLIPRN50Backbone


class HybridRIS(nn.Module):
    """
    Hardware-Aware Hybrid Referring Image Segmentation Architecture.

    Combines CLIP-RN50 Vision Backbone, 3:1 Hybrid Varlen Gated DeltaNet Text Encoder,
    Shared Visual FPN Pixel Decoder (Zero-Copy), 3-Stage Dual-cu_seqlens Cross-Modal Decoder,
    and Mask2Former-style Dynamic Mask Head.
    """

    VALID_BACKENDS = ("kernel", "pytorch_varlen", "pytorch_batched")

    def __init__(
        self,
        vision_backbone: nn.Module,
        text_encoder: HybridVarlenTextEncoder,
        fpn_dim: int = 256,
        d_model: int = 512,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        decoder_hidden_dim: int = 1536,
        con_dim: int = 256,
        max_seq_len: int = 512,
        use_c2_skip: bool = True,
        backend: str = "kernel",
    ) -> None:
        super().__init__()
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}")

        self.backend = backend
        self.vision_backbone = vision_backbone
        self.text_encoder = text_encoder
        self.text_encoder.set_backend(backend)

        out_ch = tuple(int(c) for c in vision_backbone.out_channels)
        self.fpn_decoder = SharedVisualFPNDecoder(
            in_channels=out_ch,
            fpn_dim=fpn_dim,
            use_c2_skip=use_c2_skip,
        )
        self.cross_modal_decoder = ZeroCopyCrossModalDecoder(
            vis_channels=(out_ch[3], out_ch[2], out_ch[1]),
            scale_keys=("c5", "c4", "c3"),
            d_model=d_model,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            hidden_dim=decoder_hidden_dim,
            max_seq_len=max_seq_len,
            backend=backend,
        )
        self.mask_head = DynamicMaskHead(
            d_model=d_model,
            fpn_dim=fpn_dim,
            con_dim=con_dim,
        )

    def set_backend(self, backend: str) -> None:
        """Switch execution backend across 'kernel', 'pytorch_varlen', and 'pytorch_batched'."""
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}")
        self.backend = backend
        self.text_encoder.set_backend(backend)
        self.cross_modal_decoder.set_backend(backend)

    @classmethod
    def from_pretrained_clip(
        cls,
        model_name: str = "RN50",
        pretrained: str = "openai",
        backend: str = "kernel",
        freeze_stages: int = 3,
        freeze_bn: bool = True,
        freeze_token_embedding: bool = True,
        num_q_heads: int = 8,
        num_kv_heads: int = 4,
        text_hidden_dim: int = 1536,
        decoder_hidden_dim: int = 1536,
        fpn_dim: int = 256,
        con_dim: int = 256,
        max_seq_len: int = 512,
        use_c2_skip: bool = True,
        grad_checkpointing: bool = False,
        return_teacher: bool = False,
    ) -> Union["HybridRIS", Tuple["HybridRIS", CLIPTeacherTextEncoder]]:
        """Instantiate HybridRIS initialized from OpenAI/OpenCLIP pretrained weights."""
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        vision_backbone = CLIPRN50Backbone(
            visual=clip_model.visual,
            freeze_stages=freeze_stages,
            freeze_bn=freeze_bn,
            grad_checkpointing=grad_checkpointing,
        )
        teacher = CLIPTeacherTextEncoder(clip_model)
        vocab_size = int(teacher.token_embedding.num_embeddings)

        text_encoder = HybridVarlenTextEncoder(
            vocab_size=vocab_size,
            d_model=teacher.d_model,
            embed_dim=teacher.embed_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            hidden_dim=text_hidden_dim,
            max_seq_len=max_seq_len,
            backend=backend,
            freeze_token_embedding=freeze_token_embedding,
        )
        text_encoder.init_from_clip_teacher(teacher, freeze_token_embedding=freeze_token_embedding)

        model = cls(
            vision_backbone=vision_backbone,
            text_encoder=text_encoder,
            fpn_dim=fpn_dim,
            d_model=teacher.d_model,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            decoder_hidden_dim=decoder_hidden_dim,
            con_dim=con_dim,
            max_seq_len=max_seq_len,
            use_c2_skip=use_c2_skip,
            backend=backend,
        )
        if return_teacher:
            return model, teacher
        return model

    def load_distilled_text_encoder(
        self,
        state_dict_or_path: Union[str, Path, Dict[str, Any]],
        strict: bool = True,
    ) -> Any:
        """Load Stage 1 distilled weights into HybridVarlenTextEncoder."""
        if isinstance(state_dict_or_path, (str, Path)):
            ckpt = torch.load(str(state_dict_or_path), map_location="cpu", weights_only=False)
        else:
            ckpt = state_dict_or_path

        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        cleaned = {
            (k[len("text_encoder.") :] if k.startswith("text_encoder.") else k): v
            for k, v in state.items()
        }
        return self.text_encoder.load_state_dict(cleaned, strict=strict)

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 0.01,
        vision_early_lr: Optional[float] = None,
        text_lr: Optional[float] = None,
        token_embed_lr: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Partition trainable parameters into differential-LR decay / no-decay groups."""
        no_decay_keywords = ("norm", "bias", "A_log", "dt_bias", "conv_weight", "embedding")

        def _is_no_decay(name: str, param: nn.Parameter) -> bool:
            return param.ndim <= 1 or any(kw in name for kw in no_decay_keywords)

        if vision_early_lr is None and text_lr is None and token_embed_lr is None:
            backbone_decay: List[nn.Parameter] = []
            backbone_no_decay: List[nn.Parameter] = []
            head_decay: List[nn.Parameter] = []
            head_no_decay: List[nn.Parameter] = []

            def _classify(
                module: nn.Module,
                decay_list: List[nn.Parameter],
                no_decay_list: List[nn.Parameter],
            ) -> None:
                for name, param in module.named_parameters():
                    if not param.requires_grad:
                        continue
                    if _is_no_decay(name, param):
                        no_decay_list.append(param)
                    else:
                        decay_list.append(param)

            _classify(self.vision_backbone, backbone_decay, backbone_no_decay)
            _classify(self.text_encoder, backbone_decay, backbone_no_decay)
            _classify(self.fpn_decoder, head_decay, head_no_decay)
            _classify(self.cross_modal_decoder, head_decay, head_no_decay)
            _classify(self.mask_head, head_decay, head_no_decay)

            groups = []
            if backbone_decay:
                groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
            if backbone_no_decay:
                groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
            if head_decay:
                groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
            if head_no_decay:
                groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
            return groups

        # 3-tier differential LR partitioning for Stage 3 full-unfreeze calibration.
        eff_early_lr = float(vision_early_lr) if vision_early_lr is not None else float(backbone_lr)
        eff_text_lr = float(text_lr) if text_lr is not None else float(backbone_lr)
        eff_tok_lr = float(token_embed_lr) if token_embed_lr is not None else eff_text_lr
        early_prefixes = ("conv1", "bn1", "conv2", "bn2", "conv3", "bn3", "stem", "layer1", "layer2", "layer3")

        bucket_order: List[Tuple[float, float]] = []
        buckets: Dict[Tuple[float, float], List[nn.Parameter]] = {}

        def _add_param(name: str, param: nn.Parameter, lr: float) -> None:
            if not param.requires_grad:
                return
            wd = 0.0 if _is_no_decay(name, param) else float(weight_decay)
            key = (float(lr), wd)
            if key not in buckets:
                buckets[key] = []
                bucket_order.append(key)
            buckets[key].append(param)

        for name, param in self.vision_backbone.named_parameters():
            lr = eff_early_lr if name.startswith(early_prefixes) else float(backbone_lr)
            _add_param(name, param, lr)

        for name, param in self.text_encoder.named_parameters():
            lr = eff_tok_lr if name.startswith("token_embedding") else eff_text_lr
            _add_param(name, param, lr)

        # Keep decoder / head groups last so param_groups[-1]["lr"] logs head_lr.
        for mod in (self.fpn_decoder, self.cross_modal_decoder, self.mask_head):
            for name, param in mod.named_parameters():
                _add_param(name, param, float(head_lr))

        return [
            {"params": buckets[key], "lr": key[0], "weight_decay": key[1]}
            for key in bucket_order
            if buckets[key]
        ]

    def forward_text_only(
        self,
        input_ids_packed: Optional[torch.Tensor] = None,
        cu_seqlens_self: Optional[torch.Tensor] = None,
        max_seqlen_self: Optional[int] = None,
        input_ids_padded: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run text-only forward pass for Stage 1 distillation."""
        return self.text_encoder(
            input_ids_packed=input_ids_packed,
            cu_seqlens_self=cu_seqlens_self,
            max_seqlen_self=max_seqlen_self,
            input_ids_padded=input_ids_padded,
            padding_mask=padding_mask,
            backend=backend if backend is not None else self.backend,
        )

    def forward(
        self,
        images: torch.Tensor,
        input_ids_packed: Optional[torch.Tensor] = None,
        cu_seqlens_self: Optional[torch.Tensor] = None,
        cu_seqlens_q_cross: Optional[torch.Tensor] = None,
        query_to_img_idx: Optional[torch.Tensor] = None,
        max_seqlen_self: Optional[int] = None,
        max_seqlen_q_cross: Optional[int] = None,
        input_ids_padded: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        queries_per_image: Optional[Sequence[int]] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        active_backend = self.backend if backend is None else backend
        if query_to_img_idx is None:
            raise ValueError("query_to_img_idx is required for RIS forward pass")

        vis_feats = self.vision_backbone(images)
        f_vis = self.fpn_decoder(vis_feats)

        text_out = self.text_encoder(
            input_ids_packed=input_ids_packed,
            cu_seqlens_self=cu_seqlens_self,
            max_seqlen_self=max_seqlen_self,
            input_ids_padded=input_ids_padded,
            padding_mask=padding_mask,
            backend=active_backend,
        )

        if active_backend == "pytorch_batched":
            dec_in = text_out["h_padded"]
        else:
            dec_in = text_out["h_packed"]

        dec_out = self.cross_modal_decoder(
            vis_feats=vis_feats,
            text_tokens=dec_in,
            cu_seqlens_self=cu_seqlens_self,
            cu_seqlens_q_cross=cu_seqlens_q_cross,
            query_to_img_idx=query_to_img_idx,
            max_seqlen_self=max_seqlen_self,
            max_seqlen_q_cross=max_seqlen_q_cross,
            padding_mask=padding_mask,
            backend=active_backend,
        )

        head_out = self.mask_head(
            f_vis=f_vis,
            t_grounded=dec_out["t_grounded"],
            query_to_img_idx=query_to_img_idx,
            zero_copy=(active_backend != "pytorch_batched"),
            queries_per_image=queries_per_image,
        )

        return {
            "mask_logits": head_out["mask_logits"],
            "t_sent": text_out["t_sent"],
            "t_grounded": dec_out["t_grounded"],
            "vis_con_feat": head_out["vis_con_feat"],
            "text_con_feat": head_out["text_con_feat"],
            "query_to_img_idx": query_to_img_idx,
        }


__all__ = ["HybridRIS"]
