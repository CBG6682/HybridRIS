"""Collate functions producing Dual cu_seqlens packed batches and padded baseline batches."""

from typing import Any, Dict, List, Optional

import torch

from hybridris.utils.logging import ensure_spawn_compatible
from hybridris.utils.packed_ops import (
    build_dual_cu_seqlens,
    pack_sequences,
    pad_sequences,
)


class VarlenTextCollator:
    """Collate text-only Stage 1 items into both packed 1D tensors and padded batches."""

    def __init__(self, pad_token_id: int = 0, fixed_len: Optional[int] = None) -> None:
        self.pad_token_id = int(pad_token_id)
        self.fixed_len = fixed_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(batch) == 0:
            raise ValueError("Cannot collate an empty text batch")

        seqs = [item["token_ids"] for item in batch]
        texts = [item["text"] for item in batch]
        input_ids_packed, cu_seqlens_self, max_seqlen_self = pack_sequences(seqs)
        eos_indices = (cu_seqlens_self[1:].long() - 1).contiguous()
        input_ids_padded, padding_mask = pad_sequences(
            seqs,
            pad_value=self.pad_token_id,
            fixed_len=self.fixed_len,
        )
        return {
            "input_ids_packed": input_ids_packed,
            "cu_seqlens_self": cu_seqlens_self,
            "eos_indices": eos_indices,
            "max_seqlen_self": max_seqlen_self,
            "input_ids_padded": input_ids_padded,
            "padding_mask": padding_mask,
            "texts": texts,
        }


class VarlenRISCollator:
    """Collate image-grouped RIS items into Dual cu_seqlens packed and padded batches."""

    def __init__(
        self,
        pad_token_id: int = 0,
        include_padded: bool = True,
        include_clip77: bool = False,
        clip_context_len: int = 77,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.include_padded = bool(include_padded)
        self.include_clip77 = bool(include_clip77)
        self.clip_context_len = int(clip_context_len)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(batch) == 0:
            raise ValueError("Cannot collate an empty RIS batch")

        images = torch.stack([item["image"] for item in batch], dim=0).contiguous()
        queries_per_image: List[int] = []
        all_token_seqs: List[torch.Tensor] = []
        all_clip77_seqs: List[torch.Tensor] = []
        all_texts: List[str] = []
        all_masks: List[torch.Tensor] = []
        all_ann_ids: List[torch.Tensor] = []
        all_ref_ids: List[torch.Tensor] = []
        has_category_ids = all("category_ids" in item for item in batch)
        all_category_ids: List[torch.Tensor] = []
        image_ids: List[int] = []
        letterbox_params: List[Dict[str, Any]] = []
        orig_masks: List[Any] = []
        has_orig_masks = "orig_masks" in batch[0]

        for item in batch:
            seqs = item["token_ids_list"]
            queries_per_image.append(len(seqs))
            all_token_seqs.extend(seqs)
            all_texts.extend(item["texts"])
            all_masks.append(item["masks"])
            all_ann_ids.append(item["ann_ids"])
            all_ref_ids.append(item["ref_ids"])
            if has_category_ids:
                all_category_ids.append(item["category_ids"])
            image_ids.append(int(item["image_id"]))
            letterbox_params.append(item["letterbox_params"])
            if self.include_clip77:
                all_clip77_seqs.extend(item["clip77_ids_list"])
            if has_orig_masks:
                orig_masks.extend(item["orig_masks"])

        query_lengths = [int(s.shape[0]) for s in all_token_seqs]
        dual = build_dual_cu_seqlens(query_lengths, queries_per_image)
        input_ids_packed = torch.cat([s.contiguous() for s in all_token_seqs], dim=0).contiguous()

        out: Dict[str, Any] = {
            "images": images,
            "input_ids_packed": input_ids_packed,
            "cu_seqlens_self": dual["cu_seqlens_self"],
            "cu_seqlens_q_cross": dual["cu_seqlens_q_cross"],
            "max_seqlen_self": dual["max_seqlen_self"],
            "max_seqlen_q_cross": dual["max_seqlen_q_cross"],
            "eos_indices": dual["eos_indices"],
            "query_to_img_idx": dual["query_to_img_idx"],
            "queries_per_image": queries_per_image,
            "masks": torch.cat(all_masks, dim=0).contiguous(),
            "ann_ids": torch.cat(all_ann_ids, dim=0).contiguous(),
            "ref_ids": torch.cat(all_ref_ids, dim=0).contiguous(),
            "image_ids": image_ids,
            "letterbox_params": letterbox_params,
            "texts": all_texts,
        }
        if has_category_ids:
            out["category_ids"] = torch.cat(all_category_ids, dim=0).contiguous()
        if has_orig_masks:
            out["orig_masks"] = orig_masks

        if self.include_padded:
            input_ids_padded, padding_mask = pad_sequences(
                all_token_seqs,
                pad_value=self.pad_token_id,
            )
            out["input_ids_padded"] = input_ids_padded
            out["padding_mask"] = padding_mask

        if self.include_clip77:
            clip77_padded, _ = pad_sequences(
                all_clip77_seqs,
                pad_value=self.pad_token_id,
                fixed_len=self.clip_context_len,
            )
            out["input_ids_clip77"] = clip77_padded

        return out


def build_dataloader_kwargs(
    num_workers: int,
    pin_memory: bool,
    collate_fn: Any,
    persistent_workers: bool = True,
) -> Dict[str, Any]:
    """Build DataLoader kwargs with IPython-safe 'spawn' multiprocessing when num_workers > 0."""
    nw = max(0, int(num_workers))
    kwargs: Dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": bool(pin_memory),
        "collate_fn": collate_fn,
    }
    if nw > 0:
        ensure_spawn_compatible()
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["persistent_workers"] = bool(persistent_workers)
    return kwargs


__all__ = [
    "VarlenTextCollator",
    "VarlenRISCollator",
    "build_dataloader_kwargs",
]
