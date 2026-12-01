"""Stage 2 referring segmentation losses (BCE, Dice, Binary Text-Pixel & Overlap-Masked Contrastive)."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft binary Dice loss computed per query in FP32."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float()).flatten(1)
        tgt = targets.float().flatten(1)
        inter = (probs * tgt).sum(dim=1)
        denom = probs.sum(dim=1) + tgt.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


def _zero_copy_similarity(
    vis_con_feat: torch.Tensor,
    text_con_feat: torch.Tensor,
    query_to_img_idx: torch.Tensor,
    queries_per_image: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Compute (N, H, W) cosine similarity without duplicating vis_con_feat."""
    b_img = int(vis_con_feat.shape[0])
    n_queries = int(text_con_feat.shape[0])
    _, _, h, w = vis_con_feat.shape
    vis_f = vis_con_feat.float()
    txt_f = text_con_feat.float()

    if b_img == 1 and int(query_to_img_idx[0].item()) == 0 and bool((query_to_img_idx == 0).all()):
        return torch.einsum("nc,chw->nhw", txt_f, vis_f[0])

    if queries_per_image is not None and len(queries_per_image) == b_img:
        chunks = []
        offset = 0
        for b_idx, k_cnt in enumerate(queries_per_image):
            k = int(k_cnt)
            chunks.append(torch.einsum("kc,chw->khw", txt_f[offset : offset + k], vis_f[b_idx]))
            offset += k
        return torch.cat(chunks, dim=0)

    sim = txt_f.new_empty((n_queries, h, w))
    for b_idx in range(b_img):
        sel = (query_to_img_idx == b_idx).nonzero(as_tuple=True)[0]
        if sel.numel() > 0:
            sim[sel] = torch.einsum("kc,chw->khw", txt_f[sel], vis_f[b_idx])
    return sim


class BinaryTextPixelContrastiveLoss(nn.Module):
    """
    CRIS-style per-query binary text-to-pixel contrastive loss (Zero-Copy).

    Contrasts foreground pixels (Y_n=1) vs background pixels (Y_n=0) independently per query,
    eliminating gradient conflict when multiple paraphrases target the same object.
    """

    def __init__(self, temperature: float = 0.07, balanced: bool = True) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.balanced = bool(balanced)

    def forward(
        self,
        vis_con_feat: torch.Tensor,
        text_con_feat: torch.Tensor,
        masks: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        queries_per_image: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        sim = _zero_copy_similarity(
            vis_con_feat=vis_con_feat,
            text_con_feat=text_con_feat,
            query_to_img_idx=query_to_img_idx,
            queries_per_image=queries_per_image,
        )
        tgt = masks.float()
        if tgt.shape[-2:] != sim.shape[-2:]:
            tgt = F.interpolate(tgt.unsqueeze(1), size=sim.shape[-2:], mode="nearest").squeeze(1)

        logits = sim / self.temperature
        bce_map = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        if not self.balanced:
            return bce_map.mean()

        bce_flat = bce_map.flatten(1)
        pos_mask = (tgt.flatten(1) > 0.5).float()
        neg_mask = 1.0 - pos_mask

        pos_cnt = pos_mask.sum(dim=1)
        neg_cnt = neg_mask.sum(dim=1)
        has_pos = (pos_cnt > 0).float()
        has_neg = (neg_cnt > 0).float()

        pos_loss = (bce_flat * pos_mask).sum(dim=1) / pos_cnt.clamp(min=1.0)
        neg_loss = (bce_flat * neg_mask).sum(dim=1) / neg_cnt.clamp(min=1.0)
        denom = (has_pos + has_neg).clamp(min=1.0)
        return ((pos_loss * has_pos + neg_loss * has_neg) / denom).mean()


class OverlapMaskedInterQueryContrastiveLoss(nn.Module):
    """
    Symmetric InfoNCE across distinct queries while masking out same-object paraphrases.

    Negative pairs sharing the same ann_id or having same-image mask IoU >= iou_threshold
    are masked before softmax so synonymous descriptions are never pushed apart.
    Optionally restricts negatives to intra-image pairs and adds margin on same-class rivals.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        iou_threshold: float = 0.1,
        same_class_margin: float = 0.0,
        intra_image_only: bool = False,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.iou_threshold = float(iou_threshold)
        self.same_class_margin = float(same_class_margin)
        self.intra_image_only = bool(intra_image_only)

    def _pool_object_protos(
        self,
        vis_con_feat: torch.Tensor,
        masks: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        queries_per_image: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        b_img, c, _, _ = vis_con_feat.shape
        n_queries = int(masks.shape[0])
        vis_f = vis_con_feat.float()
        m_flat = masks.float().flatten(1)  # (N, H*W)
        areas = m_flat.sum(dim=1, keepdim=True).clamp(min=1.0)

        if b_img == 1 and int(query_to_img_idx[0].item()) == 0 and bool((query_to_img_idx == 0).all()):
            protos = torch.matmul(m_flat, vis_f[0].flatten(1).t()) / areas
            return F.normalize(protos, dim=-1)

        if queries_per_image is not None and len(queries_per_image) == b_img:
            chunks = []
            offset = 0
            for b_idx, k_cnt in enumerate(queries_per_image):
                k = int(k_cnt)
                v_b = vis_f[b_idx].flatten(1).t()
                p_b = torch.matmul(m_flat[offset : offset + k], v_b) / areas[offset : offset + k]
                chunks.append(p_b)
                offset += k
            return F.normalize(torch.cat(chunks, dim=0), dim=-1)

        protos = vis_f.new_zeros((n_queries, c))
        for b_idx in range(b_img):
            sel = (query_to_img_idx == b_idx).nonzero(as_tuple=True)[0]
            if sel.numel() > 0:
                v_b = vis_f[b_idx].flatten(1).t()
                protos[sel] = torch.matmul(m_flat[sel], v_b) / areas[sel]
        return F.normalize(protos, dim=-1)

    def forward(
        self,
        vis_con_feat: torch.Tensor,
        text_con_feat: torch.Tensor,
        masks: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        ann_ids: Optional[torch.Tensor] = None,
        category_ids: Optional[torch.Tensor] = None,
        queries_per_image: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        n_queries = int(text_con_feat.shape[0])
        if n_queries <= 1:
            return text_con_feat.sum() * 0.0

        tgt = masks.float()
        if tgt.shape[-2:] != vis_con_feat.shape[-2:]:
            tgt = F.interpolate(
                tgt.unsqueeze(1), size=vis_con_feat.shape[-2:], mode="nearest"
            ).squeeze(1)

        obj_protos = self._pool_object_protos(
            vis_con_feat=vis_con_feat,
            masks=tgt,
            query_to_img_idx=query_to_img_idx,
            queries_per_image=queries_per_image,
        )
        sim = torch.matmul(text_con_feat.float(), obj_protos.t()) / self.temperature

        m_bin = (tgt.flatten(1) > 0.5).float()
        inter = torch.matmul(m_bin, m_bin.t())
        area = m_bin.sum(dim=1)
        union = (area.unsqueeze(1) + area.unsqueeze(0) - inter).clamp(min=1.0)
        iou = inter / union

        same_img = query_to_img_idx.unsqueeze(1) == query_to_img_idx.unsqueeze(0)
        overlap_mask = same_img & (iou >= self.iou_threshold)
        if ann_ids is not None:
            overlap_mask = overlap_mask | (ann_ids.unsqueeze(1) == ann_ids.unsqueeze(0))

        eye = torch.eye(n_queries, dtype=torch.bool, device=sim.device)
        empty_mask = area <= 0.5
        exclude = (~eye) & (overlap_mask | empty_mask.unsqueeze(0) | empty_mask.unsqueeze(1))
        if self.intra_image_only:
            exclude = exclude | (~same_img)
        sim_masked = sim.masked_fill(exclude, -1e4)

        if self.same_class_margin > 0.0 and category_ids is not None:
            same_cat = (category_ids.unsqueeze(1) >= 0) & (
                category_ids.unsqueeze(1) == category_ids.unsqueeze(0)
            )
            hard_neg = (~eye) & (~exclude) & same_img & same_cat
            sim_masked = sim_masked + hard_neg.to(sim_masked.dtype) * (
                self.same_class_margin / self.temperature
            )

        labels = torch.arange(n_queries, dtype=torch.int64, device=sim.device)
        valid = area > 0.5
        if self.intra_image_only:
            valid = valid & ((~eye) & (~exclude)).any(dim=1)
        if not torch.any(valid):
            return text_con_feat.sum() * 0.0

        ce_row = F.cross_entropy(sim_masked, labels, reduction="none")
        ce_col = F.cross_entropy(sim_masked.t(), labels, reduction="none")
        return 0.5 * (ce_row[valid].mean() + ce_col[valid].mean())


class SameClassDistractorLoss(nn.Module):
    """
    Exclusive focal-BCE penalty suppressing sibling distractor instances in the same image.

    Distractor pixels come from other queries in the same image (higher weight on same COCO
    category), strictly excluding the query's own foreground mask and same-object paraphrases.
    """

    def __init__(
        self,
        focal_gamma: float = 1.0,
        other_class_weight: float = 0.25,
        overlap_exclude_iou: float = 0.5,
    ) -> None:
        super().__init__()
        self.focal_gamma = float(focal_gamma)
        self.other_class_weight = float(other_class_weight)
        self.overlap_exclude_iou = float(overlap_exclude_iou)

    def forward(
        self,
        mask_logits: torch.Tensor,
        masks: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        ann_ids: Optional[torch.Tensor] = None,
        category_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = mask_logits.float()
        tgt_f = masks.float()
        if tgt_f.shape[-2:] != logits_f.shape[-2:]:
            tgt_f = F.interpolate(tgt_f.unsqueeze(1), size=logits_f.shape[-2:], mode="nearest").squeeze(1)

        if logits_f.shape[0] <= 1:
            return logits_f.sum() * 0.0

        active_losses = []
        for b_idx in torch.unique(query_to_img_idx).tolist():
            sel = (query_to_img_idx == b_idx).nonzero(as_tuple=True)[0]
            k = int(sel.numel())
            if k <= 1:
                continue

            m_b = tgt_f[sel] > 0.5  # (K, H, W)
            m_flat = m_b.flatten(1).float()
            inter = torch.matmul(m_flat, m_flat.t())
            area = m_flat.sum(dim=1)
            union = (area.unsqueeze(1) + area.unsqueeze(0) - inter).clamp(min=1.0)
            iou = inter / union

            eye = torch.eye(k, dtype=torch.bool, device=logits_f.device)
            is_distinct = (~eye) & (iou < self.overlap_exclude_iou)
            if ann_ids is not None:
                ann_b = ann_ids[sel]
                is_distinct = is_distinct & (ann_b.unsqueeze(1) != ann_b.unsqueeze(0))

            if category_ids is not None:
                cat_b = category_ids[sel]
                is_same_cat = is_distinct & (cat_b.unsqueeze(1) >= 0) & (cat_b.unsqueeze(1) == cat_b.unsqueeze(0))
                is_diff_cat = is_distinct & (~is_same_cat)
            else:
                is_same_cat = is_distinct
                is_diff_cat = torch.zeros_like(is_distinct)

            same_d = (torch.einsum("pq,qhw->phw", is_same_cat.float(), m_b.float()) > 0.5) & (~m_b)
            diff_d = (torch.einsum("pq,qhw->phw", is_diff_cat.float(), m_b.float()) > 0.5) & (~m_b) & (~same_d)

            z = logits_f[sel]
            neg_bce = F.softplus(z)
            if self.focal_gamma > 0.0:
                neg_bce = neg_bce * (torch.sigmoid(z) ** self.focal_gamma)

            neg_flat = neg_bce.flatten(1)
            same_flat = same_d.flatten(1).float()
            diff_flat = diff_d.flatten(1).float()

            same_cnt = same_flat.sum(dim=1)
            diff_cnt = diff_flat.sum(dim=1)
            same_valid = same_cnt > 0.5
            diff_valid = (diff_cnt > 0.5) & (self.other_class_weight > 0.0)

            zeros_k = logits_f.new_zeros((k,))
            same_term = torch.where(
                same_valid,
                (neg_flat * same_flat).sum(dim=1) / same_cnt.clamp(min=1.0),
                zeros_k,
            )
            diff_term = torch.where(
                diff_valid,
                (neg_flat * diff_flat).sum(dim=1) / diff_cnt.clamp(min=1.0),
                zeros_k,
            )
            active = same_valid | diff_valid
            if torch.any(active):
                active_losses.append((same_term + self.other_class_weight * diff_term)[active])

        if not active_losses:
            return logits_f.sum() * 0.0
        return torch.cat(active_losses, dim=0).mean()


class BoundaryWeightedBCELoss(nn.Module):
    """Focus BCE gradient on thin morphological boundaries around the ground-truth mask."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2

    def forward(self, mask_logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        logits_f = mask_logits.float()
        tgt_f = masks.float()
        if tgt_f.shape[-2:] != logits_f.shape[-2:]:
            tgt_f = F.interpolate(tgt_f.unsqueeze(1), size=logits_f.shape[-2:], mode="nearest").squeeze(1)

        tgt_bin = (tgt_f > 0.5).float().unsqueeze(1)
        dilated = F.max_pool2d(tgt_bin, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        eroded = 1.0 - F.max_pool2d(
            1.0 - tgt_bin,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
        )
        boundary = (dilated - eroded).squeeze(1).clamp(min=0.0, max=1.0)

        bce = F.binary_cross_entropy_with_logits(logits_f, tgt_f, reduction="none")
        b_flat = boundary.flatten(1)
        b_sum = b_flat.sum(dim=1)
        valid = b_sum > 0.5
        if not torch.any(valid):
            return logits_f.sum() * 0.0

        per_query = (bce.flatten(1) * b_flat).sum(dim=1) / b_sum.clamp(min=1.0)
        return per_query[valid].mean()


class RISSegmentationLoss(nn.Module):
    """Unified Stage 2/3 objective: BCE + Dice + Binary/Inter Contrastive + Calibration Losses."""

    def __init__(
        self,
        lambda_bce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_con: float = 0.1,
        lambda_inter: float = 0.0,
        temperature: float = 0.07,
        dice_smooth: float = 1.0,
        iou_threshold: float = 0.1,
        lambda_distract: float = 0.0,
        distract_focal_gamma: float = 1.0,
        distract_other_class_weight: float = 0.25,
        lambda_boundary: float = 0.0,
        lambda_intra_con: float = 0.0,
        same_class_margin: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_bce = float(lambda_bce)
        self.lambda_dice = float(lambda_dice)
        self.lambda_con = float(lambda_con)
        self.lambda_inter = float(lambda_inter)
        self.lambda_distract = float(lambda_distract)
        self.lambda_boundary = float(lambda_boundary)
        self.lambda_intra_con = float(lambda_intra_con)

        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.con_loss = BinaryTextPixelContrastiveLoss(temperature=temperature, balanced=True)
        self.inter_loss = OverlapMaskedInterQueryContrastiveLoss(
            temperature=temperature,
            iou_threshold=iou_threshold,
        )
        self.intra_con_loss = OverlapMaskedInterQueryContrastiveLoss(
            temperature=temperature,
            iou_threshold=iou_threshold,
            same_class_margin=same_class_margin,
            intra_image_only=True,
        )
        self.distract_loss = SameClassDistractorLoss(
            focal_gamma=distract_focal_gamma,
            other_class_weight=distract_other_class_weight,
        )
        self.boundary_loss = BoundaryWeightedBCELoss(kernel_size=3)

    def forward(
        self,
        mask_logits: torch.Tensor,
        masks: torch.Tensor,
        vis_con_feat: Optional[torch.Tensor] = None,
        text_con_feat: Optional[torch.Tensor] = None,
        query_to_img_idx: Optional[torch.Tensor] = None,
        ann_ids: Optional[torch.Tensor] = None,
        category_ids: Optional[torch.Tensor] = None,
        queries_per_image: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        logits_f = mask_logits.float()
        tgt_f = masks.float()
        if tgt_f.shape[-2:] != logits_f.shape[-2:]:
            tgt_f = F.interpolate(tgt_f.unsqueeze(1), size=logits_f.shape[-2:], mode="nearest").squeeze(1)

        bce = F.binary_cross_entropy_with_logits(logits_f, tgt_f)
        dice = self.dice_loss(logits_f, tgt_f)
        total = self.lambda_bce * bce + self.lambda_dice * dice

        con = logits_f.new_zeros(())
        if (
            self.lambda_con > 0.0
            and vis_con_feat is not None
            and text_con_feat is not None
            and query_to_img_idx is not None
        ):
            con = self.con_loss(
                vis_con_feat=vis_con_feat,
                text_con_feat=text_con_feat,
                masks=tgt_f,
                query_to_img_idx=query_to_img_idx,
                queries_per_image=queries_per_image,
            )
            total = total + self.lambda_con * con

        inter = logits_f.new_zeros(())
        if (
            self.lambda_inter > 0.0
            and vis_con_feat is not None
            and text_con_feat is not None
            and query_to_img_idx is not None
        ):
            inter = self.inter_loss(
                vis_con_feat=vis_con_feat,
                text_con_feat=text_con_feat,
                masks=tgt_f,
                query_to_img_idx=query_to_img_idx,
                ann_ids=ann_ids,
                category_ids=category_ids,
                queries_per_image=queries_per_image,
            )
            total = total + self.lambda_inter * inter

        intra_con = logits_f.new_zeros(())
        if (
            self.lambda_intra_con > 0.0
            and vis_con_feat is not None
            and text_con_feat is not None
            and query_to_img_idx is not None
        ):
            intra_con = self.intra_con_loss(
                vis_con_feat=vis_con_feat,
                text_con_feat=text_con_feat,
                masks=tgt_f,
                query_to_img_idx=query_to_img_idx,
                ann_ids=ann_ids,
                category_ids=category_ids,
                queries_per_image=queries_per_image,
            )
            total = total + self.lambda_intra_con * intra_con

        distract = logits_f.new_zeros(())
        if self.lambda_distract > 0.0 and query_to_img_idx is not None:
            distract = self.distract_loss(
                mask_logits=logits_f,
                masks=tgt_f,
                query_to_img_idx=query_to_img_idx,
                ann_ids=ann_ids,
                category_ids=category_ids,
            )
            total = total + self.lambda_distract * distract

        boundary = logits_f.new_zeros(())
        if self.lambda_boundary > 0.0:
            boundary = self.boundary_loss(mask_logits=logits_f, masks=tgt_f)
            total = total + self.lambda_boundary * boundary

        return {
            "loss": total,
            "bce": bce.detach(),
            "dice": dice.detach(),
            "con": con.detach(),
            "inter": inter.detach(),
            "intra_con": intra_con.detach(),
            "distract": distract.detach(),
            "boundary": boundary.detach(),
        }


__all__ = [
    "DiceLoss",
    "BinaryTextPixelContrastiveLoss",
    "OverlapMaskedInterQueryContrastiveLoss",
    "SameClassDistractorLoss",
    "BoundaryWeightedBCELoss",
    "RISSegmentationLoss",
]
