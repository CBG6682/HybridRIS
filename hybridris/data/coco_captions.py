"""Stage 1 text distillation dataset combining RefCOCO expressions and MS-COCO captions."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from torch.utils.data import Dataset

from hybridris.data.hf_download import (
    load_filtered_distill_texts_parquet,
    load_refcoco_hf_split,
    normalize_dataset_name,
)
from hybridris.data.refcoco import CLIPVarlenTokenizer, extract_refcoco_records


def load_coco_caption_texts(
    captions_json: Union[str, Path],
    exclude_image_ids: Optional[Set[int]] = None,
) -> List[str]:
    """Load MS-COCO captions_train2014.json while excluding evaluation image_ids."""
    excluded = exclude_image_ids or set()
    with open(captions_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    texts: List[str] = []
    for ann in payload.get("annotations", []):
        if int(ann["image_id"]) in excluded:
            continue
        cap = str(ann.get("caption", "")).strip()
        if cap:
            texts.append(cap)
    return texts


class DistillTextDataset(Dataset):
    """Deduplicated text-only dataset for Stage 1 knowledge distillation."""

    def __init__(
        self,
        tokenizer: Optional[CLIPVarlenTokenizer] = None,
        refcoco_datasets: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
        captions_json: Optional[Union[str, Path]] = None,
        exclude_image_ids: Optional[Set[int]] = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        texts: Optional[Sequence[str]] = None,
        cache_dir: Optional[str] = None,
        filtered_cache_dir: Optional[Union[str, Path]] = None,
        split: str = "train",
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer if tokenizer is not None else CLIPVarlenTokenizer()
        self.seed = int(seed)

        raw_texts: List[str] = []
        if texts is not None:
            raw_texts.extend(str(t).strip() for t in texts)
        else:
            fc_dir = (
                Path(filtered_cache_dir)
                if filtered_cache_dir is not None
                else (
                    Path(captions_json).parent.parent / "filtered_cache"
                    if captions_json is not None
                    else None
                )
            )
            pq_name = "distill_train_texts.parquet" if split == "train" else "distill_val_texts.parquet"
            if fc_dir is not None and (fc_dir / pq_name).is_file():
                raw_texts.extend(load_filtered_distill_texts_parquet(fc_dir, split=split))
            else:
                for ds_name in refcoco_datasets:
                    ds_key = normalize_dataset_name(ds_name)
                    hf_ds = load_refcoco_hf_split(ds_key, "train", cache_dir=cache_dir)
                    recs = extract_refcoco_records(
                        hf_ds,
                        dataset_name=ds_key,
                        split="train",
                        exclude_image_ids=exclude_image_ids,
                    )
                    raw_texts.extend(r["text"] for r in recs)
                if captions_json is not None:
                    raw_texts.extend(
                        load_coco_caption_texts(captions_json, exclude_image_ids=exclude_image_ids)
                    )

        # Deduplicate while preserving deterministic order.
        seen: Set[str] = set()
        unique_texts: List[str] = []
        for t in raw_texts:
            clean = t.strip()
            if clean and clean not in seen:
                seen.add(clean)
                unique_texts.append(clean)

        if max_samples is not None and len(unique_texts) > int(max_samples):
            rng = random.Random(self.seed)
            indices = list(range(len(unique_texts)))
            rng.shuffle(indices)
            unique_texts = [unique_texts[i] for i in sorted(indices[: int(max_samples)])]

        self.texts = unique_texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        text = self.texts[idx]
        return {
            "token_ids": self.tokenizer.encode_varlen(text),
            "text": text,
        }


__all__ = [
    "load_coco_caption_texts",
    "DistillTextDataset",
]
