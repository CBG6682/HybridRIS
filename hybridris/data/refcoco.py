"""RefCOCO/+/G-Ref dataset, CLIP varlen tokenization, COCO mask decoding, and letterbox ops."""

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from hybridris.data.hf_download import (
    coco_train2014_filename,
    load_filtered_ris_records_parquet,
    load_refcoco_hf_split,
    normalize_dataset_name,
    normalize_split_name,
)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# =========================================================================
# 1. Letterbox Geometry & Mask Decoding
# =========================================================================
def compute_letterbox_params(
    orig_h: int,
    orig_w: int,
    target_size: int = 416,
) -> Dict[str, Any]:
    """Compute aspect-ratio-preserving letterbox resize and symmetric padding parameters."""
    if orig_h <= 0 or orig_w <= 0 or target_size <= 0:
        raise ValueError(f"Invalid dimensions: orig=({orig_h}, {orig_w}), target={target_size}")
    scale = min(target_size / float(orig_h), target_size / float(orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    return {
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "target_size": int(target_size),
        "scale": float(scale),
        "new_h": int(new_h),
        "new_w": int(new_w),
        "pad_top": int(pad_top),
        "pad_bottom": int(pad_bottom),
        "pad_left": int(pad_left),
        "pad_right": int(pad_right),
    }


def letterbox_image(
    img: Image.Image,
    target_size: int = 416,
    fill_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Resize PIL image preserving aspect ratio and pad to (target_size, target_size)."""
    orig_w, orig_h = img.size
    params = compute_letterbox_params(orig_h=orig_h, orig_w=orig_w, target_size=target_size)
    resized = img.resize((params["new_w"], params["new_h"]), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), fill_color)
    canvas.paste(resized, (params["pad_left"], params["pad_top"]))
    return canvas, params


def image_to_clip_tensor(img: Image.Image) -> torch.Tensor:
    """Convert RGB PIL image to CLIP-normalized float32 tensor (3, H, W)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def letterbox_mask(
    mask: np.ndarray,
    params: Dict[str, Any],
    out_size: Optional[int] = None,
) -> np.ndarray:
    """Apply letterbox resize/padding to a 2D binary mask and optionally downsample to out_size."""
    target_size = int(params["target_size"])
    pil_mask = Image.fromarray((mask > 0).astype(np.uint8))
    resized = pil_mask.resize(
        (int(params["new_w"]), int(params["new_h"])),
        Image.Resampling.NEAREST,
    )
    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(resized, (int(params["pad_left"]), int(params["pad_top"])))
    if out_size is not None and int(out_size) != target_size:
        canvas = canvas.resize((int(out_size), int(out_size)), Image.Resampling.NEAREST)
    return (np.asarray(canvas, dtype=np.float32) > 0.5).astype(np.float32)


def unletterbox_logits(
    logits: torch.Tensor,
    params: Dict[str, Any],
) -> torch.Tensor:
    """
    Upsample predicted logits to letterbox space, remove padding, and restore (orig_h, orig_w).

    Supports (H, W) or (N, H, W) input tensors.
    """
    was_2d = logits.dim() == 2
    if was_2d:
        x = logits.unsqueeze(0).unsqueeze(0)
    elif logits.dim() == 3:
        x = logits.unsqueeze(1)
    else:
        raise ValueError(f"Expected 2D or 3D mask logits, got shape {tuple(logits.shape)}")

    target_size = int(params["target_size"])
    x_f = x.float()
    if x_f.shape[-2:] != (target_size, target_size):
        x_f = F.interpolate(x_f, size=(target_size, target_size), mode="bilinear", align_corners=False)

    top = int(params["pad_top"])
    left = int(params["pad_left"])
    new_h = int(params["new_h"])
    new_w = int(params["new_w"])
    cropped = x_f[:, :, top : top + new_h, left : left + new_w]

    restored = F.interpolate(
        cropped,
        size=(int(params["orig_h"]), int(params["orig_w"])),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)

    return restored.squeeze(0) if was_2d else restored


_CATEGORY_ID_RE = re.compile(r'"category_id"\s*:\s*(-?\d+)')


def extract_category_id(raw_anns: Any, fallback: int = -1) -> int:
    """Extract integer COCO category_id from dict, list, or JSON string annotations."""
    if raw_anns is None:
        return int(fallback)
    if isinstance(raw_anns, dict):
        val = raw_anns.get("category_id")
        return int(val) if val is not None else int(fallback)
    if isinstance(raw_anns, list):
        if raw_anns and isinstance(raw_anns[0], dict):
            val = raw_anns[0].get("category_id")
            return int(val) if val is not None else int(fallback)
        return int(fallback)
    if isinstance(raw_anns, str):
        m = _CATEGORY_ID_RE.search(raw_anns)
        if m:
            return int(m.group(1))
        if "category_id" in raw_anns:
            try:
                return extract_category_id(json.loads(raw_anns), fallback=fallback)
            except Exception:
                return int(fallback)
    return int(fallback)


def decode_coco_segmentation(
    raw_anns: Union[str, Dict[str, Any], List[Any]],
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """Decode COCO polygon or RLE segmentation annotation into binary uint8 mask (H, W)."""
    from pycocotools import mask as mask_utils

    ann = json.loads(raw_anns) if isinstance(raw_anns, str) else raw_anns
    seg = ann["segmentation"] if isinstance(ann, dict) and "segmentation" in ann else ann

    if isinstance(seg, list):
        if len(seg) == 0:
            return np.zeros((orig_h, orig_w), dtype=np.uint8)
        rles = mask_utils.frPyObjects(seg, orig_h, orig_w)
        rle = mask_utils.merge(rles)
        binary = mask_utils.decode(rle)
    elif isinstance(seg, dict):
        if isinstance(seg.get("counts"), list):
            rle = mask_utils.frPyObjects(seg, orig_h, orig_w)
        else:
            rle = seg
        binary = mask_utils.decode(rle)
    else:
        raise ValueError(f"Unsupported COCO segmentation format: {type(seg)}")

    if binary.ndim == 3:
        binary = np.any(binary, axis=2)
    return (binary > 0).astype(np.uint8)


# =========================================================================
# 2. CLIP Variable-Length & Padded-77 Tokenization
# =========================================================================
class CLIPVarlenTokenizer:
    """Tokenizer producing unpadded [BOS, ..., EOS] sequences and padded 77-token tensors."""

    def __init__(
        self,
        model_name: str = "RN50",
        context_length: int = 77,
        tokenize_fn: Optional[Callable[[List[str]], torch.Tensor]] = None,
        eos_token_id: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.context_length = int(context_length)
        self._custom_tokenize_fn = tokenize_fn is not None
        if tokenize_fn is not None:
            self._tokenize_fn = tokenize_fn
        else:
            import open_clip

            self._tokenize_fn = open_clip.get_tokenizer(model_name)

        if eos_token_id is not None:
            self.eos_token_id = int(eos_token_id)
        else:
            # OpenAI CLIP BPE uses 49406 for [BOS] and 49407 for [EOS]; infer from empty string.
            empty_tok = self._tokenize_fn([""])[0]
            nonzero = empty_tok.nonzero(as_tuple=False).flatten()
            self.eos_token_id = int(empty_tok[nonzero[-1]].item()) if nonzero.numel() >= 2 else 49407

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        if not state.get("_custom_tokenize_fn", False):
            state["_tokenize_fn"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._tokenize_fn is None and not self._custom_tokenize_fn:
            import open_clip

            self._tokenize_fn = open_clip.get_tokenizer(self.model_name)

    def encode_clip77(self, text: str) -> torch.Tensor:
        """Tokenize text into fixed-length (context_length,) int64 tensor for CLIP baselines."""
        tok = self._tokenize_fn([text])[0].to(dtype=torch.int64)
        if tok.numel() > self.context_length:
            tok = tok[: self.context_length].clone()
            tok[-1] = self.eos_token_id
        return tok.contiguous()

    def encode_varlen(self, text: str, max_len: Optional[int] = None) -> torch.Tensor:
        """Tokenize text and strip trailing <PAD> tokens while preserving terminating [EOS]."""
        limit = int(max_len) if max_len is not None else self.context_length
        tok = self._tokenize_fn([text])[0].to(dtype=torch.int64)
        eos_matches = (tok == self.eos_token_id).nonzero(as_tuple=False).flatten()
        if eos_matches.numel() > 0:
            end_idx = int(eos_matches[0].item()) + 1
            seq = tok[:end_idx]
        else:
            nonzero = tok.nonzero(as_tuple=False).flatten()
            end_idx = int(nonzero[-1].item()) + 1 if nonzero.numel() > 0 else 1
            seq = tok[:end_idx]

        if seq.numel() > limit:
            seq = seq[:limit].clone()
            seq[-1] = self.eos_token_id
        return seq.contiguous()


# =========================================================================
# 3. Record Extraction & PyTorch Dataset
# =========================================================================
def _parse_image_dims(row: Dict[str, Any]) -> Tuple[int, int, str]:
    """Extract canonical COCO image filename and dimensions from a HF dataset row."""
    image_id = int(row["image_id"])
    fallback_name = coco_train2014_filename(image_id)
    raw_info = row.get("raw_image_info")
    if isinstance(raw_info, str):
        info = json.loads(raw_info)
    elif isinstance(raw_info, dict):
        info = raw_info
    else:
        info = {}

    orig_h = int(info.get("height", row.get("height", 0)))
    orig_w = int(info.get("width", row.get("width", 0)))
    file_name = str(info.get("file_name") or fallback_name)
    return orig_h, orig_w, file_name


def extract_refcoco_records(
    hf_dataset: Any,
    dataset_name: str,
    split: str,
    exclude_image_ids: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Flatten HuggingFace RefCOCO rows into per-expression query records.

    Always resolves the canonical COCO filename from raw_image_info/image_id instead
    of the ref-suffixed `row['file_name']`.
    """
    ds_key = normalize_dataset_name(dataset_name)
    canon_split = normalize_split_name(ds_key, split)
    excluded = exclude_image_ids or set()
    records: List[Dict[str, Any]] = []

    for row in hf_dataset:
        image_id = int(row["image_id"])
        if image_id in excluded:
            continue

        orig_h, orig_w, file_name = _parse_image_dims(row)
        ann_id = int(row["ann_id"])
        ref_id = int(row.get("ref_id", ann_id))
        raw_anns = row.get("raw_anns", {})
        sentences = row.get("sentences") or []

        if sentences:
            for s_idx, sent_item in enumerate(sentences):
                if isinstance(sent_item, dict):
                    text = str(sent_item.get("raw") or sent_item.get("sent") or "").strip()
                    sent_id = int(sent_item.get("sent_id", s_idx))
                else:
                    text = str(sent_item).strip()
                    sent_id = s_idx
                if not text:
                    continue
                records.append(
                    {
                        "dataset": ds_key,
                        "split": canon_split,
                        "image_id": image_id,
                        "file_name": file_name,
                        "orig_h": orig_h,
                        "orig_w": orig_w,
                        "ann_id": ann_id,
                        "ref_id": ref_id,
                        "sent_id": sent_id,
                        "text": text,
                        "raw_anns": raw_anns,
                    }
                )
        else:
            for s_idx, cap in enumerate(row.get("captions") or []):
                text = str(cap).strip()
                if text:
                    records.append(
                        {
                            "dataset": ds_key,
                            "split": canon_split,
                            "image_id": image_id,
                            "file_name": file_name,
                            "orig_h": orig_h,
                            "orig_w": orig_w,
                            "ann_id": ann_id,
                            "ref_id": ref_id,
                            "sent_id": s_idx,
                            "text": text,
                            "raw_anns": raw_anns,
                        }
                    )
    return records


class RefCOCODataset(Dataset):
    """
    Referring Image Segmentation dataset supporting Image-Grouped Multi-Query batching.

    When grouped=True, __getitem__ yields one image paired with up to K referring expressions
    for Zero-Copy Multi-Query 1-Key Cross-Attention.
    """

    def __init__(
        self,
        images_dir: Optional[Union[str, Path]] = None,
        datasets: Sequence[str] = ("refcoco",),
        split: str = "train",
        tokenizer: Optional[CLIPVarlenTokenizer] = None,
        img_size: int = 416,
        mask_size: int = 104,
        grouped: bool = True,
        max_queries_per_image: Optional[int] = 8,
        is_train: bool = True,
        return_orig_masks: bool = False,
        exclude_image_ids: Optional[Set[int]] = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        records: Optional[List[Dict[str, Any]]] = None,
        cache_dir: Optional[str] = None,
        filtered_cache_dir: Optional[Union[str, Path]] = None,
        instance_diverse_sampling: bool = False,
        filter_same_class_only: bool = False,
    ) -> None:
        super().__init__()
        self.images_dir = Path(images_dir) if images_dir is not None else None
        self.datasets = [normalize_dataset_name(d) for d in datasets]
        self.split = split
        self.tokenizer = tokenizer if tokenizer is not None else CLIPVarlenTokenizer()
        self.img_size = int(img_size)
        self.mask_size = int(mask_size)
        self.grouped = bool(grouped)
        self.max_queries_per_image = max_queries_per_image
        self.is_train = bool(is_train)
        self.return_orig_masks = bool(return_orig_masks)
        self.seed = int(seed)
        self.instance_diverse_sampling = bool(instance_diverse_sampling)
        self.filter_same_class_only = bool(filter_same_class_only)
        self._rng = random.Random(self.seed)

        if records is not None:
            excluded = exclude_image_ids or set()
            all_records = [dict(r) for r in records if int(r["image_id"]) not in excluded]
        else:
            fc_dir = (
                Path(filtered_cache_dir)
                if filtered_cache_dir is not None
                else (self.images_dir.parent / "filtered_cache" if self.images_dir is not None else None)
            )
            if fc_dir is not None and (fc_dir / "ris_records.parquet").is_file():
                all_records = load_filtered_ris_records_parquet(
                    fc_dir,
                    datasets_list=self.datasets,
                    split=split,
                    exclude_image_ids=exclude_image_ids,
                )
            else:
                all_records = []
                for ds_name in self.datasets:
                    hf_ds = load_refcoco_hf_split(ds_name, split, cache_dir=cache_dir)
                    all_records.extend(
                        extract_refcoco_records(
                            hf_ds,
                            dataset_name=ds_name,
                            split=split,
                            exclude_image_ids=exclude_image_ids,
                        )
                    )

        for rec in all_records:
            if rec.get("category_id") is None:
                rec["category_id"] = extract_category_id(rec.get("raw_anns"), fallback=-1)
            else:
                rec["category_id"] = int(rec["category_id"])

        if self.grouped:
            by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for rec in all_records:
                by_image[int(rec["image_id"])].append(rec)
            self.items: List[List[Dict[str, Any]]] = list(by_image.values())
        else:
            self.items = [[rec] for rec in all_records]

        self.item_stats: List[Dict[str, Any]] = []
        for group in self.items:
            ann_to_cat: Dict[int, int] = {}
            for rec in group:
                aid = int(rec["ann_id"])
                if aid not in ann_to_cat:
                    ann_to_cat[aid] = int(rec.get("category_id", -1))
            cat_to_anns: Dict[int, Set[int]] = defaultdict(set)
            for aid, cid in ann_to_cat.items():
                if cid >= 0:
                    cat_to_anns[cid].add(aid)
            same_class_cats = sorted(c for c, anns in cat_to_anns.items() if len(anns) >= 2)
            self.item_stats.append(
                {
                    "num_anns": len(ann_to_cat),
                    "has_same_class_distractors": len(same_class_cats) > 0,
                    "same_class_cats": same_class_cats,
                }
            )

        if self.filter_same_class_only and self.grouped:
            kept_pairs = [
                (grp, st)
                for grp, st in zip(self.items, self.item_stats)
                if st["has_same_class_distractors"]
            ]
            if kept_pairs:
                self.items = [p[0] for p in kept_pairs]
                self.item_stats = [p[1] for p in kept_pairs]

        if max_samples is not None and len(self.items) > int(max_samples):
            rng_sub = random.Random(self.seed)
            indices = list(range(len(self.items)))
            if self.is_train:
                rng_sub.shuffle(indices)
            indices = sorted(indices[: int(max_samples)])
            self.items = [self.items[i] for i in indices]
            self.item_stats = [self.item_stats[i] for i in indices]

    def get_group_summary(self) -> Dict[str, int]:
        """Return counts of single-instance, multi-instance, and same-class distractor groups."""
        same_cls = sum(1 for st in self.item_stats if st["has_same_class_distractors"])
        multi_inst = sum(1 for st in self.item_stats if st["num_anns"] >= 2)
        total = len(self.items)
        return {
            "total_items": total,
            "same_class_items": same_cls,
            "multi_instance_items": multi_inst,
            "single_instance_items": total - multi_inst,
        }

    def get_sample_weights(
        self,
        same_class_weight: float = 1.0,
        multi_instance_weight: float = 1.0,
        single_instance_weight: float = 1.0,
    ) -> List[float]:
        """Compute per-item sampling weights emphasizing multi-instance / same-class images."""
        weights: List[float] = []
        for st in self.item_stats:
            if st["has_same_class_distractors"]:
                weights.append(float(same_class_weight))
            elif st["num_anns"] >= 2:
                weights.append(float(multi_instance_weight))
            else:
                weights.append(float(single_instance_weight))
        return weights

    def _select_instance_diverse(self, group: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        """Select up to k queries prioritizing sibling instances sharing the same COCO category."""
        by_ann_indices: Dict[int, List[int]] = defaultdict(list)
        ann_to_cat: Dict[int, int] = {}
        for idx, rec in enumerate(group):
            aid = int(rec["ann_id"])
            by_ann_indices[aid].append(idx)
            if aid not in ann_to_cat:
                ann_to_cat[aid] = int(rec.get("category_id", -1))

        cat_to_anns: Dict[int, List[int]] = defaultdict(list)
        for aid, cid in ann_to_cat.items():
            if cid >= 0:
                cat_to_anns[cid].append(aid)

        same_class_cats = [c for c, anns in cat_to_anns.items() if len(anns) >= 2]
        self._rng.shuffle(same_class_cats)
        same_class_ann_set = {aid for c in same_class_cats for aid in cat_to_anns[c]}
        other_anns = [aid for aid in by_ann_indices if aid not in same_class_ann_set]
        self._rng.shuffle(other_anns)

        selected: List[Dict[str, Any]] = []
        used_indices: Set[int] = set()

        for cid in same_class_cats:
            anns = list(cat_to_anns[cid])
            self._rng.shuffle(anns)
            for aid in anns:
                if len(selected) >= k:
                    break
                chosen_idx = self._rng.choice(by_ann_indices[aid])
                selected.append(group[chosen_idx])
                used_indices.add(chosen_idx)
            if len(selected) >= k:
                break

        if len(selected) < k:
            for aid in other_anns:
                if len(selected) >= k:
                    break
                chosen_idx = self._rng.choice(by_ann_indices[aid])
                selected.append(group[chosen_idx])
                used_indices.add(chosen_idx)

        if len(selected) < k:
            same_unused = [
                idx
                for idx, rec in enumerate(group)
                if idx not in used_indices and int(rec["ann_id"]) in same_class_ann_set
            ]
            self._rng.shuffle(same_unused)
            for idx in same_unused:
                if len(selected) >= k:
                    break
                selected.append(group[idx])
                used_indices.add(idx)

        if len(selected) < k:
            rem_unused = [idx for idx in range(len(group)) if idx not in used_indices]
            self._rng.shuffle(rem_unused)
            for idx in rem_unused:
                if len(selected) >= k:
                    break
                selected.append(group[idx])
                used_indices.add(idx)

        return selected

    def __len__(self) -> int:
        return len(self.items)

    def _load_pil_image(self, rec: Dict[str, Any]) -> Image.Image:
        if "pil_image" in rec and rec["pil_image"] is not None:
            return rec["pil_image"].convert("RGB")
        if "image_path" in rec and rec["image_path"] is not None:
            return Image.open(rec["image_path"]).convert("RGB")
        if self.images_dir is None:
            raise ValueError("images_dir must be specified when records do not embed images")
        img_path = self.images_dir / rec["file_name"]
        return Image.open(img_path).convert("RGB")

    def _decode_mask(self, rec: Dict[str, Any], orig_h: int, orig_w: int) -> np.ndarray:
        if "mask_array" in rec and rec["mask_array"] is not None:
            return (np.asarray(rec["mask_array"]) > 0).astype(np.uint8)
        return decode_coco_segmentation(rec["raw_anns"], orig_h=orig_h, orig_w=orig_w)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        group = self.items[idx]
        if self.grouped and self.max_queries_per_image is not None and len(group) > self.max_queries_per_image:
            if self.is_train:
                if self.instance_diverse_sampling:
                    selected = self._select_instance_diverse(group, int(self.max_queries_per_image))
                else:
                    selected = self._rng.sample(group, self.max_queries_per_image)
            else:
                selected = group[: self.max_queries_per_image]
        else:
            selected = group

        first = selected[0]
        pil_img = self._load_pil_image(first)
        orig_w, orig_h = pil_img.size
        lb_img, lb_params = letterbox_image(pil_img, target_size=self.img_size)
        img_tensor = image_to_clip_tensor(lb_img)

        token_ids_list: List[torch.Tensor] = []
        clip77_ids_list: List[torch.Tensor] = []
        texts: List[str] = []
        target_masks: List[np.ndarray] = []
        orig_masks: List[np.ndarray] = []
        ann_ids: List[int] = []
        ref_ids: List[int] = []
        category_ids: List[int] = []

        for rec in selected:
            text = rec["text"]
            texts.append(text)
            token_ids_list.append(self.tokenizer.encode_varlen(text))
            clip77_ids_list.append(self.tokenizer.encode_clip77(text))
            ann_ids.append(int(rec["ann_id"]))
            ref_ids.append(int(rec.get("ref_id", rec["ann_id"])))
            raw_cat = rec.get("category_id")
            category_ids.append(
                int(raw_cat) if raw_cat is not None else extract_category_id(rec.get("raw_anns"), fallback=-1)
            )

            raw_mask = self._decode_mask(rec, orig_h=orig_h, orig_w=orig_w)
            if self.return_orig_masks:
                orig_masks.append(raw_mask)
            target_masks.append(letterbox_mask(raw_mask, lb_params, out_size=self.mask_size))

        out: Dict[str, Any] = {
            "image": img_tensor,
            "token_ids_list": token_ids_list,
            "clip77_ids_list": clip77_ids_list,
            "texts": texts,
            "masks": torch.from_numpy(np.stack(target_masks, axis=0)).float(),
            "ann_ids": torch.tensor(ann_ids, dtype=torch.int64),
            "ref_ids": torch.tensor(ref_ids, dtype=torch.int64),
            "category_ids": torch.tensor(category_ids, dtype=torch.int64),
            "image_id": int(first["image_id"]),
            "letterbox_params": lb_params,
        }
        if self.return_orig_masks:
            out["orig_masks"] = orig_masks
        return out


__all__ = [
    "CLIP_MEAN",
    "CLIP_STD",
    "compute_letterbox_params",
    "letterbox_image",
    "image_to_clip_tensor",
    "letterbox_mask",
    "unletterbox_logits",
    "extract_category_id",
    "decode_coco_segmentation",
    "CLIPVarlenTokenizer",
    "extract_refcoco_records",
    "RefCOCODataset",
]
