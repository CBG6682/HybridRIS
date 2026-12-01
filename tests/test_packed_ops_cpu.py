"""CPU unit tests for packed operations, Dual cu_seqlens, letterbox transforms, datasets, and config."""

import json
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
from PIL import Image

from hybridris.data.coco_captions import DistillTextDataset, load_coco_caption_texts
from hybridris.data.collate import VarlenRISCollator, VarlenTextCollator, build_dataloader_kwargs
from hybridris.data.hf_download import coco_train2014_filename, normalize_dataset_name, normalize_split_name
from hybridris.data.refcoco import (
    CLIPVarlenTokenizer,
    RefCOCODataset,
    compute_letterbox_params,
    extract_category_id,
    extract_refcoco_records,
    letterbox_image,
    letterbox_mask,
    unletterbox_logits,
)
from hybridris.utils.config import deep_merge, parse_cli_overrides
from hybridris.utils.packed_ops import (
    build_2d_coord_grid,
    build_2d_sincos_pos_embed,
    build_dual_cu_seqlens,
    build_image_kv_cu_seqlens,
    gather_eos_tokens,
    pack_sequences,
    packed_to_padded,
    padded_to_packed,
    segment_softmax_pool,
)


def _mock_tokenize(texts: List[str]) -> torch.Tensor:
    """Deterministic mock CLIP tokenizer (77-token padded with BOS=49406, EOS=49407)."""
    rows = []
    for text in texts:
        words = [w for w in text.strip().split() if w]
        tokens = [49406] + [100 + (sum(ord(ch) for ch in w) % 1000) for w in words[:75]] + [49407]
        padded = (tokens + [0] * 77)[:77]
        rows.append(padded)
    return torch.tensor(rows, dtype=torch.int64)


def test_build_dual_cu_seqlens() -> None:
    """Verify Dual cu_seqlens offsets, query_to_img_idx, and EOS indices across uneven images."""
    query_lengths = [4, 7, 3, 9, 5]
    queries_per_image = [2, 3]
    meta = build_dual_cu_seqlens(query_lengths, queries_per_image)

    assert meta["cu_seqlens_self"].dtype == torch.int32
    assert meta["cu_seqlens_self"].tolist() == [0, 4, 11, 14, 23, 28]
    assert meta["cu_seqlens_q_cross"].dtype == torch.int32
    assert meta["cu_seqlens_q_cross"].tolist() == [0, 11, 28]
    assert meta["query_to_img_idx"].tolist() == [0, 0, 1, 1, 1]
    assert meta["eos_indices"].tolist() == [3, 10, 13, 22, 27]
    assert meta["max_seqlen_self"] == 9
    assert meta["max_seqlen_q_cross"] == 17

    cu_kv = build_image_kv_cu_seqlens(batch_images=2, num_tokens_per_image=169)
    assert cu_kv.dtype == torch.int32
    assert cu_kv.tolist() == [0, 169, 338]


def test_pack_pad_roundtrip() -> None:
    """Verify pack_sequences, packed_to_padded, and padded_to_packed exact roundtrip."""
    seqs_1d = [
        torch.tensor([49406, 10, 20, 49407], dtype=torch.int64),
        torch.tensor([49406, 30, 49407], dtype=torch.int64),
        torch.tensor([49406, 40, 50, 60, 70, 49407], dtype=torch.int64),
    ]
    packed_1d, cu, max_l = pack_sequences(seqs_1d)
    assert max_l == 6
    assert cu.tolist() == [0, 4, 7, 13]

    padded_1d, mask_1d = packed_to_padded(packed_1d, cu, max_seqlen=max_l, pad_value=0)
    assert padded_1d.shape == (3, 6)
    assert mask_1d.sum(dim=1).tolist() == [4, 3, 6]
    repacked_1d, cu_rt, max_l_rt = padded_to_packed(padded_1d, mask_1d)
    assert torch.equal(repacked_1d, packed_1d)
    assert torch.equal(cu_rt, cu)
    assert max_l_rt == max_l

    seqs_2d = [torch.randn(l, 16) for l in (3, 5, 2)]
    packed_2d, cu_2d, max_2d = pack_sequences(seqs_2d)
    padded_2d, mask_2d = packed_to_padded(packed_2d, cu_2d)
    repacked_2d, cu_2d_rt, max_2d_rt = padded_to_packed(padded_2d, mask_2d)
    assert torch.allclose(repacked_2d, packed_2d)
    assert torch.equal(cu_2d_rt, cu_2d)
    assert max_2d_rt == max_2d


def test_gather_eos_and_segment_pool_no_leakage() -> None:
    """Verify gather_eos_tokens and segment_softmax_pool match reference and isolate gradients."""
    torch.manual_seed(0)
    lengths = [5, 3, 4]
    total_l = sum(lengths)
    dim = 16
    x = torch.randn(total_l, dim, requires_grad=True)
    scores = torch.randn(total_l, requires_grad=True)
    cu = torch.tensor([0, 5, 8, 12], dtype=torch.int32)

    eos = gather_eos_tokens(x, cu)
    assert torch.allclose(eos[0], x[4])
    assert torch.allclose(eos[1], x[7])
    assert torch.allclose(eos[2], x[11])

    pooled = segment_softmax_pool(x, scores, cu)
    assert pooled.shape == (3, dim)

    # Compare against explicit per-sentence softmax reference.
    ref_chunks = []
    for i in range(3):
        s, e = int(cu[i]), int(cu[i + 1])
        w = torch.softmax(scores[s:e], dim=0).unsqueeze(-1)
        ref_chunks.append((x[s:e] * w).sum(dim=0))
    ref = torch.stack(ref_chunks, dim=0)
    assert torch.allclose(pooled, ref, atol=1e-6, rtol=1e-5)

    # Perturbing sentence 1 must not alter pooled sentence 0 or backprop gradients to sentence 1.
    x2 = x.detach().clone()
    scores2 = scores.detach().clone()
    x2[5:8] += 100.0
    scores2[5:8] += 50.0
    pooled2 = segment_softmax_pool(x2, scores2, cu)
    assert torch.allclose(pooled2[0], pooled[0], atol=1e-6)
    assert torch.allclose(pooled2[2], pooled[2], atol=1e-6)

    loss_s0 = pooled[0].sum()
    gx, gs = torch.autograd.grad(loss_s0, (x, scores))
    assert torch.all(gx[5:] == 0.0)
    assert torch.all(gs[5:] == 0.0)


def test_2d_sincos_and_coord_grid() -> None:
    """Verify 2D sinusoidal positional embeddings and normalized [-1, 1] CoordConv grids."""
    pos = build_2d_sincos_pos_embed(height=13, width=13, dim=512)
    assert pos.shape == (169, 512)
    assert torch.isfinite(pos).all()
    assert not torch.allclose(pos[0], pos[1])
    assert not torch.allclose(pos[0], pos[13])

    coords = build_2d_coord_grid(batch_size=2, height=104, width=104)
    assert coords.shape == (2, 2, 104, 104)
    assert float(coords.min()) == pytest.approx(-1.0)
    assert float(coords.max()) == pytest.approx(1.0)
    assert float(coords[0, 0, 0, 0]) == pytest.approx(-1.0)
    assert float(coords[0, 0, 0, -1]) == pytest.approx(1.0)
    assert float(coords[0, 1, -1, 0]) == pytest.approx(1.0)


@pytest.mark.parametrize("orig_h,orig_w", [(480, 640), (640, 420)])
def test_letterbox_and_unletterbox_roundtrip(orig_h: int, orig_w: int) -> None:
    """Verify landscape and portrait masks preserve spatial alignment through letterbox/unletterbox."""
    pil_img = Image.new("RGB", (orig_w, orig_h), color=(120, 80, 40))
    lb_img, params = letterbox_image(pil_img, target_size=416)
    assert lb_img.size == (416, 416)
    assert params["pad_top"] + params["new_h"] + params["pad_bottom"] == 416
    assert params["pad_left"] + params["new_w"] + params["pad_right"] == 416

    gt = np.zeros((orig_h, orig_w), dtype=np.uint8)
    gt[orig_h // 4 : (3 * orig_h) // 4, orig_w // 4 : (3 * orig_w) // 4] = 1
    lb_mask = letterbox_mask(gt, params, out_size=104)
    assert lb_mask.shape == (104, 104)

    logits = torch.where(torch.from_numpy(lb_mask) > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
    restored = unletterbox_logits(logits, params)
    assert restored.shape == (orig_h, orig_w)

    pred = (restored > 0.0).numpy().astype(np.uint8)
    inter = np.logical_and(pred > 0, gt > 0).sum()
    union = np.logical_or(pred > 0, gt > 0).sum()
    iou = inter / max(1, union)
    assert iou > 0.90


def test_collators_and_leakage_filter() -> None:
    """Verify record extraction, leakage filtering, DistillTextDataset, and both collators."""
    assert normalize_dataset_name("g-ref") == "refcocog"
    assert normalize_dataset_name("refcocoplus") == "refcoco+"
    assert normalize_split_name("refcoco", "validation") == "val"
    assert coco_train2014_filename(580957) == "COCO_train2014_000000580957.jpg"

    raw_rows = [
        {
            "image_id": 101,
            "file_name": "COCO_train2014_000000000101_0.jpg",
            "ann_id": 11,
            "ref_id": 1,
            "raw_image_info": json.dumps(
                {"height": 200, "width": 300, "file_name": "COCO_train2014_000000000101.jpg"}
            ),
            "raw_anns": "{}",
            "sentences": [
                {"raw": "red car on left", "sent_id": 1},
                {"raw": "left red vehicle", "sent_id": 2},
            ],
        },
        {
            "image_id": 999,
            "file_name": "COCO_train2014_000000000999_0.jpg",
            "ann_id": 22,
            "ref_id": 2,
            "raw_image_info": json.dumps(
                {"height": 200, "width": 300, "file_name": "COCO_train2014_000000000999.jpg"}
            ),
            "raw_anns": "{}",
            "sentences": [{"raw": "leaked val image object", "sent_id": 3}],
        },
    ]
    recs = extract_refcoco_records(raw_rows, "refcoco", "train", exclude_image_ids={999})
    assert len(recs) == 2
    assert all(r["file_name"] == "COCO_train2014_000000000101.jpg" for r in recs)

    # Test COCO captions filtering.
    with tempfile.TemporaryDirectory() as tmp:
        cap_file = Path(tmp) / "captions_train2014.json"
        cap_file.write_text(
            json.dumps(
                {
                    "annotations": [
                        {"image_id": 101, "caption": "a red car parked"},
                        {"image_id": 999, "caption": "should be filtered out"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        caps = load_coco_caption_texts(cap_file, exclude_image_ids={999})
        assert caps == ["a red car parked"]

    tok = CLIPVarlenTokenizer(tokenize_fn=_mock_tokenize, eos_token_id=49407)
    distill_ds = DistillTextDataset(
        tokenizer=tok,
        texts=["cat on mat", "cat on mat", "dog running fast"],
    )
    assert len(distill_ds) == 2
    text_batch = VarlenTextCollator()( [distill_ds[0], distill_ds[1]] )
    assert text_batch["cu_seqlens_self"].tolist() == [0, 5, 10]
    assert text_batch["input_ids_padded"].shape == (2, 5)
    assert text_batch["padding_mask"].all()

    # Build synthetic grouped RefCOCODataset items (2 images, 2 queries on img 0, 1 query on img 1).
    img_a = Image.new("RGB", (320, 240), color=(20, 40, 60))
    img_b = Image.new("RGB", (240, 320), color=(60, 40, 20))
    mask_a = np.ones((240, 320), dtype=np.uint8)
    mask_b = np.ones((320, 240), dtype=np.uint8)

    synth_records = [
        {
            "image_id": 1,
            "ann_id": 10,
            "ref_id": 100,
            "text": "blue sky",
            "pil_image": img_a,
            "mask_array": mask_a,
        },
        {
            "image_id": 1,
            "ann_id": 11,
            "ref_id": 101,
            "text": "tall building on the right",
            "pil_image": img_a,
            "mask_array": mask_a,
        },
        {
            "image_id": 2,
            "ann_id": 20,
            "ref_id": 200,
            "text": "cat",
            "pil_image": img_b,
            "mask_array": mask_b,
        },
    ]
    ris_ds = RefCOCODataset(
        datasets=("refcoco",),
        split="val",
        tokenizer=tok,
        img_size=416,
        mask_size=104,
        grouped=True,
        is_train=False,
        return_orig_masks=True,
        records=synth_records,
    )
    assert len(ris_ds) == 2

    collator = VarlenRISCollator(include_padded=True, include_clip77=True)
    batch = collator([ris_ds[0], ris_ds[1]])
    assert batch["images"].shape == (2, 3, 416, 416)
    assert batch["masks"].shape == (3, 104, 104)
    assert batch["cu_seqlens_self"].tolist() == [0, 4, 11, 14]
    assert batch["cu_seqlens_q_cross"].tolist() == [0, 11, 14]
    assert batch["query_to_img_idx"].tolist() == [0, 0, 1]
    assert batch["input_ids_padded"].shape == (3, 7)
    assert batch["input_ids_clip77"].shape == (3, 77)
    assert len(batch["orig_masks"]) == 3


def test_config_merge_and_cli_overrides() -> None:
    """Verify nested dict merging and CLI key=value scalar type parsing."""
    base = {"model": {"d_model": 512, "gqa": {"h_q": 8, "h_kv": 4}}, "train": {"lr": 1e-4}}
    overrides = parse_cli_overrides(["model.gqa.h_kv=8", "train.amp=true", "train.epochs=15"])
    merged = deep_merge(base, overrides)
    assert merged["model"]["d_model"] == 512
    assert merged["model"]["gqa"]["h_kv"] == 8
    assert merged["train"]["amp"] is True
    assert merged["train"]["epochs"] == 15


def test_extract_category_id_instance_diverse_sampling_and_weights() -> None:
    """Verify category_id extraction, sibling same-class query sampling, and sample weights."""
    assert extract_category_id({"category_id": 17, "area": 100}) == 17
    assert extract_category_id('{"id": 1, "category_id": 42, "bbox": [0,0,1,1]}') == 42
    assert extract_category_id([{"category_id": 9}]) == 9
    assert extract_category_id("{}") == -1

    tok = CLIPVarlenTokenizer(tokenize_fn=_mock_tokenize, eos_token_id=49407)
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    m1 = np.zeros((64, 64), dtype=np.uint8)
    m1[:, :20] = 1
    m2 = np.zeros((64, 64), dtype=np.uint8)
    m2[:, 22:42] = 1
    m3 = np.zeros((64, 64), dtype=np.uint8)
    m3[:, 44:] = 1

    # Image 1: 2 same-class objects (category_id=28 -> ann 101 & 102 with 3 paraphrases each) + 1 diff class (cat=1)
    # Image 2: 2 different-class objects (cat=5, cat=6)
    # Image 3: 1 single-instance object (cat=7)
    records = []
    for p in range(3):
        records.append({
            "image_id": 1, "ann_id": 101, "ref_id": 101,
            "raw_anns": json.dumps({"category_id": 28}),
            "text": f"left bag {p}", "pil_image": img, "mask_array": m1,
        })
        records.append({
            "image_id": 1, "ann_id": 102, "ref_id": 102,
            "raw_anns": json.dumps({"category_id": 28}),
            "text": f"second bag {p}", "pil_image": img, "mask_array": m2,
        })
    records.append({
        "image_id": 1, "ann_id": 103, "ref_id": 103,
        "raw_anns": json.dumps({"category_id": 1}),
        "text": "person", "pil_image": img, "mask_array": m3,
    })
    records.append({
        "image_id": 2, "ann_id": 201, "ref_id": 201,
        "raw_anns": json.dumps({"category_id": 5}),
        "text": "chair", "pil_image": img, "mask_array": m1,
    })
    records.append({
        "image_id": 2, "ann_id": 202, "ref_id": 202,
        "raw_anns": json.dumps({"category_id": 6}),
        "text": "table", "pil_image": img, "mask_array": m2,
    })
    records.append({
        "image_id": 3, "ann_id": 301, "ref_id": 301,
        "raw_anns": json.dumps({"category_id": 7}),
        "text": "single dog", "pil_image": img, "mask_array": m1,
    })

    ds = RefCOCODataset(
        datasets=("refcoco",),
        split="train",
        tokenizer=tok,
        img_size=64,
        mask_size=16,
        grouped=True,
        max_queries_per_image=2,
        is_train=True,
        instance_diverse_sampling=True,
        records=records,
    )
    summary = ds.get_group_summary()
    assert summary == {
        "total_items": 3,
        "same_class_items": 1,
        "multi_instance_items": 2,
        "single_instance_items": 1,
    }
    weights = ds.get_sample_weights(same_class_weight=2.5, multi_instance_weight=1.2, single_instance_weight=1.0)
    assert weights == [2.5, 1.2, 1.0]

    # When max_queries_per_image=2 on image 1, sibling same-class ann_ids (101, 102) must both be sampled together.
    item0 = ds[0]
    assert set(item0["ann_ids"].tolist()) == {101, 102}
    assert item0["category_ids"].tolist() == [28, 28]

    collator = VarlenRISCollator(include_padded=False)
    batch = collator([item0, ds[2]])
    assert "category_ids" in batch
    assert batch["category_ids"].tolist() == [28, 28, 7]


def test_ensure_spawn_compatible_and_dataloader_kwargs() -> None:
    """Verify build_dataloader_kwargs sanitizes __main__.__spec__ for Python 3.13 spawn inside IPython."""
    import sys
    import types
    from multiprocessing import spawn as mp_spawn

    orig_main = sys.modules["__main__"]
    fake_main = types.ModuleType("__main__")
    fake_main.__file__ = "<ipython-input-1-deadbeef>"
    if hasattr(fake_main, "__spec__"):
        del fake_main.__spec__

    sys.modules["__main__"] = fake_main
    try:
        kw0 = build_dataloader_kwargs(num_workers=0, pin_memory=False, collate_fn=None)
        assert kw0 == {"num_workers": 0, "pin_memory": False, "collate_fn": None}
        assert not hasattr(fake_main, "__spec__")

        kw2 = build_dataloader_kwargs(num_workers=2, pin_memory=True, collate_fn=None, persistent_workers=False)
        assert kw2["multiprocessing_context"] == "spawn"
        assert kw2["persistent_workers"] is False
        assert getattr(fake_main, "__spec__", "MISSING") is None
        assert getattr(fake_main, "__file__", None) is None

        prep = mp_spawn.get_preparation_data("worker_probe")
        assert "init_main_from_path" not in prep
        assert "init_main_from_name" not in prep
    finally:
        sys.modules["__main__"] = orig_main
