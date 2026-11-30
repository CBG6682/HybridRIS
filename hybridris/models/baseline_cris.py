"""Baseline 1: Original CRIS (CLIP Text Encoder 77-token padded + duplicated visual SDPA Decoder)."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hybridris.models.text_encoder import _run_clip_transformer
from hybridris.models.vision_backbone import CLIPRN50Backbone
from hybridris.utils.packed_ops import build_2d_coord_grid, build_2d_sincos_pos_embed


class _ConvBNAct(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU block used in Original CRIS neck/projector."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _CRISNeck(nn.Module):
    """Multi-scale visual-sentence FPN neck duplicating features across N queries."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (512, 1024, 2048),
        embed_dim: int = 1024,
        out_dim: int = 512,
    ) -> None:
        super().__init__()
        c3_ch, c4_ch, c5_ch = [int(c) for c in in_channels]
        self.out_dim = int(out_dim)

        self.proj_c5 = _ConvBNAct(c5_ch, self.out_dim, kernel_size=1, padding=0)
        self.txt_proj = nn.Linear(embed_dim, self.out_dim, bias=True)

        self.fuse_c4 = _ConvBNAct(self.out_dim + c4_ch, self.out_dim, kernel_size=3, padding=1)
        self.fuse_c3 = _ConvBNAct(self.out_dim + c3_ch, self.out_dim, kernel_size=3, padding=1)
        self.down_c3 = _ConvBNAct(self.out_dim, self.out_dim, kernel_size=3, padding=1)
        self.coord_conv = _ConvBNAct(self.out_dim * 2 + 2, self.out_dim, kernel_size=1, padding=0)

    def forward(
        self,
        vis_feats: Dict[str, torch.Tensor],
        t_sent: torch.Tensor,
        query_to_img_idx: torch.Tensor,
    ) -> torch.Tensor:
        # Original CRIS duplicates backbone features N times before multimodal neck fusion.
        work_dtype = self.proj_c5.conv.weight.dtype
        c3 = vis_feats["c3"][query_to_img_idx].to(dtype=work_dtype)
        c4 = vis_feats["c4"][query_to_img_idx].to(dtype=work_dtype)
        c5 = vis_feats["c5"][query_to_img_idx].to(dtype=work_dtype)

        p5 = self.proj_c5(c5)
        t_gate = torch.sigmoid(self.txt_proj(t_sent.to(dtype=work_dtype))).unsqueeze(-1).unsqueeze(-1)
        fq5 = p5 * t_gate.to(dtype=p5.dtype)

        fq5_up = F.interpolate(fq5, size=c4.shape[-2:], mode="bilinear", align_corners=False).to(dtype=c4.dtype)
        fq4 = self.fuse_c4(torch.cat((fq5_up, c4), dim=1))

        fq4_up = F.interpolate(fq4, size=c3.shape[-2:], mode="bilinear", align_corners=False).to(dtype=c3.dtype)
        fq3 = self.fuse_c3(torch.cat((fq4_up, c3), dim=1))
        fq3_down = F.avg_pool2d(self.down_c3(fq3), kernel_size=2, stride=2).to(dtype=fq4.dtype)
        n_queries, _, h_f, w_f = fq4.shape
        if fq3_down.shape[-2:] != (h_f, w_f):
            fq3_down = F.interpolate(fq3_down, size=(h_f, w_f), mode="bilinear", align_corners=False)
        coords = build_2d_coord_grid(n_queries, h_f, w_f, device=fq4.device, dtype=fq4.dtype)
        return self.coord_conv(torch.cat((fq4, fq3_down, coords), dim=1))


class _CRISClipTextWrapper(nn.Module):
    """Standard 77-token padded CLIP Text Encoder returning word states and [EOS] embedding."""

    def __init__(self, clip_model: nn.Module, freeze: bool = False) -> None:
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

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, input_ids_clip77: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(input_ids_clip77.shape[1])
        weight_dtype = self.token_embedding.weight.dtype
        x = self.token_embedding(input_ids_clip77).to(dtype=weight_dtype)
        x = x + self.positional_embedding[:seq_len].to(dtype=weight_dtype, device=x.device)
        x = _run_clip_transformer(self.transformer, x, self.attn_mask, seq_len)

        word_feat = self.ln_final(x)
        eos_pos = input_ids_clip77.argmax(dim=-1)
        batch_idx = torch.arange(input_ids_clip77.shape[0], device=word_feat.device)
        eos = word_feat[batch_idx, eos_pos]

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                sent_feat = self.text_projection(eos)
            else:
                sent_feat = eos @ self.text_projection.to(dtype=eos.dtype, device=eos.device)
        else:
            sent_feat = eos
        return word_feat, sent_feat


class BaselineCRIS(nn.Module):
    """
    Baseline 1 (Original CRIS): fixed 77-token CLIP text + duplicated visual SDPA decoder.

    Matches HybridRIS forward/param_group interfaces for unified training, evaluation, and
    latency/VRAM benchmarking.
    """

    def __init__(
        self,
        vision_backbone: nn.Module,
        text_encoder: nn.Module,
        d_model: int = 512,
        embed_dim: int = 1024,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        proj_dim: int = 256,
        con_dim: int = 256,
    ) -> None:
        super().__init__()
        self.vision_backbone = vision_backbone
        self.text_encoder = text_encoder
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.proj_dim = int(proj_dim)
        self.con_dim = int(con_dim)

        out_ch = tuple(int(c) for c in vision_backbone.out_channels)
        self.neck = _CRISNeck(
            in_channels=(out_ch[1], out_ch[2], out_ch[3]),
            embed_dim=self.embed_dim,
            out_dim=self.d_model,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)

        self.vis_up1 = _ConvBNAct(self.d_model, self.proj_dim, kernel_size=3, padding=1)
        self.vis_up2 = _ConvBNAct(self.proj_dim, self.proj_dim, kernel_size=3, padding=1)
        self.txt_dyn_proj = nn.Linear(self.embed_dim, self.proj_dim + 1, bias=True)

        self.con_vis_proj = nn.Conv2d(self.proj_dim, self.con_dim, kernel_size=1, bias=False)
        self.con_text_proj = nn.Linear(self.embed_dim, self.con_dim, bias=False)
        self._pos_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    @classmethod
    def from_pretrained_clip(
        cls,
        model_name: str = "RN50",
        pretrained: str = "openai",
        freeze_stages: int = 3,
        freeze_bn: bool = True,
        freeze_text_encoder: bool = False,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        proj_dim: int = 256,
        con_dim: int = 256,
    ) -> "BaselineCRIS":
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        vision_backbone = CLIPRN50Backbone(
            visual=clip_model.visual,
            freeze_stages=freeze_stages,
            freeze_bn=freeze_bn,
        )
        text_encoder = _CRISClipTextWrapper(clip_model, freeze=freeze_text_encoder)
        return cls(
            vision_backbone=vision_backbone,
            text_encoder=text_encoder,
            d_model=text_encoder.d_model,
            embed_dim=text_encoder.embed_dim,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            proj_dim=proj_dim,
            con_dim=con_dim,
        )

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> List[Dict[str, Any]]:
        backbone_params = [p for p in self.vision_backbone.parameters() if p.requires_grad] + [
            p for p in self.text_encoder.parameters() if p.requires_grad
        ]
        head_params = (
            [p for p in self.neck.parameters() if p.requires_grad]
            + [p for p in self.decoder.parameters() if p.requires_grad]
            + [p for p in self.vis_up1.parameters() if p.requires_grad]
            + [p for p in self.vis_up2.parameters() if p.requires_grad]
            + [p for p in self.txt_dyn_proj.parameters() if p.requires_grad]
            + [p for p in self.con_vis_proj.parameters() if p.requires_grad]
            + [p for p in self.con_text_proj.parameters() if p.requires_grad]
        )
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    def forward(
        self,
        images: torch.Tensor,
        input_ids_clip77: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        **_: Any,
    ) -> Dict[str, torch.Tensor]:
        vis_feats = self.vision_backbone(images)
        word_feat, t_sent = self.text_encoder(input_ids_clip77)

        fq = self.neck(vis_feats, t_sent, query_to_img_idx)
        n_queries, d_c, h_f, w_f = fq.shape

        pos_key = (h_f, w_f, str(fq.device))
        if pos_key not in self._pos_cache:
            self._pos_cache[pos_key] = build_2d_sincos_pos_embed(
                h_f, w_f, d_c, device=fq.device, dtype=torch.float32
            )
        pos = self._pos_cache[pos_key].to(dtype=fq.dtype).unsqueeze(0)

        tgt = fq.flatten(2).transpose(1, 2) + pos  # (N, H*W, D)
        mem_pad_mask = input_ids_clip77 == 0
        decoded = self.decoder(
            tgt=tgt,
            memory=word_feat.to(dtype=tgt.dtype),
            memory_key_padding_mask=mem_pad_mask,
        )
        fq_dec = decoded.transpose(1, 2).reshape(n_queries, d_c, h_f, w_f)

        # Upsample 4x total (H/16 -> H/4) to match HybridRIS mask logit resolution.
        f_vis_dup = self.vis_up1(F.interpolate(fq_dec, scale_factor=2.0, mode="bilinear", align_corners=False))
        f_vis_dup = self.vis_up2(F.interpolate(f_vis_dup, scale_factor=2.0, mode="bilinear", align_corners=False))

        dyn = self.txt_dyn_proj(t_sent.to(dtype=self.txt_dyn_proj.weight.dtype))
        w_mask = dyn[:, :-1]
        b_mask = dyn[:, -1:].to(dtype=w_mask.dtype)
        f_mask = f_vis_dup.to(dtype=w_mask.dtype)
        mask_logits = torch.einsum("nc,nchw->nhw", w_mask, f_mask) + b_mask.unsqueeze(-1)

        vis_con_feat = F.normalize(
            self.con_vis_proj(f_vis_dup.to(dtype=self.con_vis_proj.weight.dtype)).float(),
            dim=1,
        )
        text_con_feat = F.normalize(
            self.con_text_proj(t_sent.to(dtype=self.con_text_proj.weight.dtype)).float(),
            dim=-1,
        )
        dup_query_idx = torch.arange(n_queries, dtype=torch.int64, device=images.device)

        return {
            "mask_logits": mask_logits,
            "t_sent": t_sent,
            "vis_con_feat": vis_con_feat,
            "text_con_feat": text_con_feat,
            "query_to_img_idx": dup_query_idx,
        }


__all__ = ["BaselineCRIS"]
