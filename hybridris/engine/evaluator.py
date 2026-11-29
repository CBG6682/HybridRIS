"""RIS evaluation metrics (oIoU, mIoU, Pr@0.5/0.7/0.9) and evaluation loop."""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from tqdm.auto import tqdm

from hybridris.data.refcoco import unletterbox_logits


def compute_mask_iou(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
) -> Tuple[int, int, float]:
    """Compute pixel intersection, union, and IoU for two binary masks."""
    if isinstance(pred_mask, torch.Tensor):
        pred_b = (pred_mask.detach().cpu().numpy() > 0)
    else:
        pred_b = (np.asarray(pred_mask) > 0)

    if isinstance(gt_mask, torch.Tensor):
        gt_b = (gt_mask.detach().cpu().numpy() > 0)
    else:
        gt_b = (np.asarray(gt_mask) > 0)

    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    iou = float(inter) / float(union) if union > 0 else 0.0
    return inter, union, iou


class RISMetricMeter:
    """Accumulator for standard Referring Image Segmentation metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_inter: int = 0
        self.total_union: int = 0
        self.ious: List[float] = []

    def update(self, inter: int, union: int, iou: Optional[float] = None) -> None:
        self.total_inter += int(inter)
        self.total_union += int(union)
        val_iou = (float(inter) / float(union) if union > 0 else 0.0) if iou is None else float(iou)
        self.ious.append(val_iou)

    def update_masks(
        self,
        pred_mask: Union[np.ndarray, torch.Tensor],
        gt_mask: Union[np.ndarray, torch.Tensor],
    ) -> float:
        inter, union, iou = compute_mask_iou(pred_mask, gt_mask)
        self.update(inter, union, iou)
        return iou

    def compute(self) -> Dict[str, float]:
        n = len(self.ious)
        if n == 0:
            return {
                "oIoU": 0.0,
                "mIoU": 0.0,
                "Pr@0.5": 0.0,
                "Pr@0.7": 0.0,
                "Pr@0.9": 0.0,
                "num_samples": 0,
            }
        oiou = (100.0 * float(self.total_inter) / float(self.total_union)) if self.total_union > 0 else 0.0
        miou = 100.0 * sum(self.ious) / float(n)
        pr50 = 100.0 * sum(1 for x in self.ious if x >= 0.5) / float(n)
        pr70 = 100.0 * sum(1 for x in self.ious if x >= 0.7) / float(n)
        pr90 = 100.0 * sum(1 for x in self.ious if x >= 0.9) / float(n)
        return {
            "oIoU": oiou,
            "mIoU": miou,
            "Pr@0.5": pr50,
            "Pr@0.7": pr70,
            "Pr@0.9": pr90,
            "num_samples": n,
        }


def _move_batch_to_device(
    batch: Dict[str, Any],
    device: torch.device,
    image_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Transfer tensor batch fields to target device while keeping CPU metadata."""
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k == "images":
                out[k] = v.to(device=device, dtype=image_dtype, non_blocking=True)
            else:
                out[k] = v.to(device=device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_ris_model(
    model: torch.nn.Module,
    dataloader: Any,
    device: Union[str, torch.device],
    threshold: float = 0.5,
    backend: Optional[str] = None,
    use_fp16: bool = False,
    desc: str = "Eval",
) -> Dict[str, float]:
    """Evaluate HybridRIS or BaselineCRIS over a dataloader with tqdm progress reporting."""
    dev = torch.device(device)
    prev_backend = getattr(model, "backend", None)
    if backend is not None and hasattr(model, "set_backend"):
        model.set_backend(backend)

    model.eval()
    first_param = next(model.parameters(), None)
    param_dtype = first_param.dtype if first_param is not None else torch.float32
    img_dtype = torch.float16 if (param_dtype == torch.float16) else torch.float32
    amp_enabled = bool(use_fp16 and dev.type == "cuda")

    meter = RISMetricMeter()
    is_hybrid = hasattr(model, "set_backend")

    try:
        pbar = tqdm(dataloader, desc=desc, leave=False)
        for batch in pbar:
            dev_batch = _move_batch_to_device(batch, dev, img_dtype)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
                if is_hybrid:
                    out = model(
                        images=dev_batch["images"],
                        input_ids_packed=dev_batch.get("input_ids_packed"),
                        cu_seqlens_self=dev_batch.get("cu_seqlens_self"),
                        cu_seqlens_q_cross=dev_batch.get("cu_seqlens_q_cross"),
                        query_to_img_idx=dev_batch["query_to_img_idx"],
                        max_seqlen_self=dev_batch.get("max_seqlen_self"),
                        max_seqlen_q_cross=dev_batch.get("max_seqlen_q_cross"),
                        input_ids_padded=dev_batch.get("input_ids_padded"),
                        padding_mask=dev_batch.get("padding_mask"),
                        queries_per_image=dev_batch.get("queries_per_image"),
                    )
                else:
                    out = model(
                        images=dev_batch["images"],
                        input_ids_clip77=dev_batch["input_ids_clip77"],
                        query_to_img_idx=dev_batch["query_to_img_idx"],
                    )

            mask_logits = out["mask_logits"].detach().float().cpu()
            has_orig = ("orig_masks" in batch) and ("letterbox_params" in batch)

            if has_orig:
                q2i = batch["query_to_img_idx"].tolist()
                lb_params_list = batch["letterbox_params"]
                orig_masks = batch["orig_masks"]
                for idx in range(mask_logits.shape[0]):
                    restored = unletterbox_logits(mask_logits[idx], lb_params_list[int(q2i[idx])])
                    pred_bin = (torch.sigmoid(restored) >= threshold).numpy()
                    meter.update_masks(pred_bin, orig_masks[idx])
            else:
                gt_masks = batch["masks"].detach().cpu() > 0.5
                pred_bin = torch.sigmoid(mask_logits) >= threshold
                for idx in range(mask_logits.shape[0]):
                    meter.update_masks(pred_bin[idx], gt_masks[idx])

            stats = meter.compute()
            pbar.set_postfix(
                oIoU=f"{stats['oIoU']:.2f}",
                mIoU=f"{stats['mIoU']:.2f}",
                Pr50=f"{stats['Pr@0.5']:.2f}",
            )
    finally:
        if prev_backend is not None and backend is not None and hasattr(model, "set_backend"):
            model.set_backend(prev_backend)

    return meter.compute()


__all__ = [
    "compute_mask_iou",
    "RISMetricMeter",
    "evaluate_ris_model",
]
