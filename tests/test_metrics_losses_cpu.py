"""CPU unit tests for losses, RIS metrics, evaluator, HF checkpoint manager, and trainers."""

import io
import logging
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from hybridris.data.coco_captions import DistillTextDataset
from hybridris.data.collate import VarlenRISCollator, VarlenTextCollator
from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset
from hybridris.engine.evaluator import (
    RISMetricMeter,
    compute_mask_iou,
    compute_selection_and_mask_decomposition,
    evaluate_ris_model,
)
from hybridris.engine.hf_checkpoint import HFCheckpointManager, get_runtime_env_tag, resolve_hf_token
from hybridris.engine.trainer_distill import Stage1DistillTrainer
from hybridris.engine.trainer_seg import Stage2SegTrainer
from hybridris.losses.distill_loss import DistillLoss
from hybridris.losses.seg_loss import (
    BinaryTextPixelContrastiveLoss,
    OverlapMaskedInterQueryContrastiveLoss,
    RISSegmentationLoss,
)
from hybridris.models.hybrid_ris import HybridRIS
from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder
from hybridris.models.vision_backbone import DummyVisionBackbone
from hybridris.utils.logging import SecretRedactingFilter, get_logger, redact_secrets


def _mock_tokenize(texts: List[str]) -> torch.Tensor:
    rows = []
    for text in texts:
        words = [w for w in text.strip().split() if w]
        ids = [1] + [10 + (sum(ord(ch) for ch in w) % 200) for w in words[:15]] + [255]
        rows.append((ids + [0] * 20)[:20])
    return torch.tensor(rows, dtype=torch.int64)


class _TransformerStub(nn.Module):
    def __init__(self, d_model: int, nhead: int) -> None:
        super().__init__()
        self.batch_first = True
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        return self.enc(x, mask=attn_mask)


class _TinyCLIPStub(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 128, embed_dim: int = 128, n_ctx: int = 32):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_embedding = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        self.transformer = _TransformerStub(d_model=d_model, nhead=2)
        self.ln_final = nn.LayerNorm(d_model)
        self.text_projection = nn.Parameter(torch.randn(d_model, embed_dim) * 0.02)
        causal = torch.triu(torch.full((n_ctx, n_ctx), float("-inf")), diagonal=1)
        self.register_buffer("attn_mask", causal)


def test_distill_loss_packed_and_padded_match() -> None:
    """Verify DistillLoss produces identical loss/gradients for packed and masked padded inputs."""
    torch.manual_seed(0)
    h_pad_s = torch.randn(2, 6, 32, requires_grad=True)
    h_pad_t = torch.randn(2, 6, 32)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, True, False],
        ]
    )
    t_s = torch.randn(2, 64, requires_grad=True)
    t_t = torch.randn(2, 64)

    criterion = DistillLoss(lambda_mse=1.0, lambda_cos=1.0)
    out_pad = criterion(h_pad_s, h_pad_t, t_s, t_t, padding_mask=mask)

    h_pack_s = h_pad_s[mask].detach().clone().requires_grad_(True)
    h_pack_t = h_pad_t[mask].detach().clone()
    t_s2 = t_s.detach().clone().requires_grad_(True)
    out_pack = criterion(h_pack_s, h_pack_t, t_s2, t_t)

    assert torch.allclose(out_pad["loss"], out_pack["loss"], atol=1e-6)
    assert torch.allclose(out_pad["mse"], out_pack["mse"], atol=1e-6)
    assert torch.allclose(out_pad["cos"], out_pack["cos"], atol=1e-6)

    out_pad["loss"].backward()
    out_pack["loss"].backward()
    assert torch.allclose(h_pad_s.grad[mask], h_pack_s.grad, atol=1e-6)
    assert torch.all(h_pad_s.grad[~mask] == 0.0)


def test_seg_loss_zero_copy_vs_batched_and_paraphrase_safety() -> None:
    """Verify BinaryTextPixelContrastiveLoss zero-copy matches duplicated maps and avoids NaN."""
    torch.manual_seed(2)
    b_img, c_dim, h, w = 2, 16, 8, 8
    vis_con = F.normalize(torch.randn(b_img, c_dim, h, w), dim=1).requires_grad_(True)
    text_con = F.normalize(torch.randn(4, c_dim), dim=-1).requires_grad_(True)
    q2i = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    ann_ids = torch.tensor([101, 101, 202, 203], dtype=torch.int64)

    masks = torch.zeros(4, h, w)
    masks[0, :4, :4] = 1.0
    masks[1, :4, :4] = 1.0
    masks[2, 2:6, 2:6] = 1.0
    masks[3, 4:8, 4:8] = 1.0

    con_fn = BinaryTextPixelContrastiveLoss(temperature=0.07, balanced=True)
    loss_zc = con_fn(vis_con, text_con, masks, q2i, queries_per_image=[2, 2])
    loss_dup = con_fn(
        vis_con[q2i].detach(),
        text_con.detach(),
        masks,
        torch.arange(4, dtype=torch.int64),
    )
    assert torch.allclose(loss_zc, loss_dup, atol=1e-6)

    inter_fn = OverlapMaskedInterQueryContrastiveLoss(temperature=0.07, iou_threshold=0.1)
    loss_inter = inter_fn(vis_con, text_con, masks, q2i, ann_ids=ann_ids, queries_per_image=[2, 2])
    assert torch.isfinite(loss_inter)

    logits = torch.randn(4, h, w, requires_grad=True)
    full_loss_fn = RISSegmentationLoss(lambda_bce=1.0, lambda_dice=1.0, lambda_con=0.1, lambda_inter=0.05)
    res = full_loss_fn(
        mask_logits=logits,
        masks=masks,
        vis_con_feat=vis_con,
        text_con_feat=text_con,
        query_to_img_idx=q2i,
        ann_ids=ann_ids,
        queries_per_image=[2, 2],
    )
    res["loss"].backward()
    assert torch.isfinite(res["loss"])
    assert vis_con.grad is not None and torch.isfinite(vis_con.grad).all()


def test_ris_metric_meter_exact_oiou_miou_pr() -> None:
    """Verify exact hand-computed oIoU, mIoU, and Pr@0.5/0.7/0.9 calculations."""
    meter = RISMetricMeter()
    # Sample 1: inter=3, union=4 -> IoU=0.75 (passes Pr@0.5 & Pr@0.7)
    gt1 = np.array([[1, 1], [1, 1]], dtype=np.uint8)
    pr1 = np.array([[1, 1], [1, 0]], dtype=np.uint8)
    # Sample 2: inter=2, union=5 -> IoU=0.40 (fails Pr@0.5)
    gt2 = np.array([[1, 1, 1, 1, 0]], dtype=np.uint8)
    pr2 = np.array([[1, 1, 0, 0, 1]], dtype=np.uint8)

    i1, u1, iou1 = compute_mask_iou(pr1, gt1)
    assert (i1, u1) == (3, 4) and iou1 == pytest.approx(0.75)

    meter.update_masks(pr1, gt1)
    meter.update_masks(pr2, gt2)
    stats = meter.compute()

    assert stats["num_samples"] == 2
    assert stats["oIoU"] == pytest.approx(100.0 * 5.0 / 9.0)
    assert stats["mIoU"] == pytest.approx(100.0 * (0.75 + 0.40) / 2.0)
    assert stats["Pr@0.5"] == pytest.approx(50.0)
    assert stats["Pr@0.7"] == pytest.approx(50.0)
    assert stats["Pr@0.9"] == pytest.approx(0.0)


def test_secret_redaction_filter(monkeypatch) -> None:
    """Verify log filtering and secret redaction mask HF_TOKEN and hf_* values."""
    fake_secret = "hf_" + "FakeTokenValueForUnitTestingOnly123456"
    other_secret = "hf_" + "AnotherSecretTokenValue987654"
    monkeypatch.setenv("HF_TOKEN", fake_secret)

    masked = redact_secrets(f"auth failed for token={fake_secret} and bare {other_secret}")
    assert fake_secret not in masked
    assert other_secret not in masked
    assert "***REDACTED***" in masked

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    test_logger = get_logger("hybridris.test_redact")
    assert any(isinstance(f, SecretRedactingFilter) for f in test_logger.filters)
    test_logger.handlers.clear()
    test_logger.addHandler(handler)
    test_logger.warning("Failed with token=%s", fake_secret)
    output = stream.getvalue()
    assert fake_secret not in output
    assert "***REDACTED***" in output


def test_stage1_and_stage2_local_resume_fallback_and_skip(monkeypatch) -> None:
    """Verify HFCheckpointManager token resolution, resume fallback, epoch continuation, and skip."""
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "test_dummy_env_token")
    resolved = resolve_hf_token()
    if resolved != "test_dummy_env_token":
        pytest.fail(f"Expected env HF_TOKEN precedence, got {redact_secrets(str(resolved))}")
    assert "py" in get_runtime_env_tag()

    tok = CLIPVarlenTokenizer(tokenize_fn=_mock_tokenize, eos_token_id=255)
    clip_stub = _TinyCLIPStub(vocab_size=256, d_model=128, embed_dim=128, n_ctx=32)
    teacher = CLIPTeacherTextEncoder(clip_stub)

    student = HybridVarlenTextEncoder(
        vocab_size=256,
        d_model=128,
        embed_dim=128,
        num_macro_blocks=1,
        delta_per_block=1,
        num_q_heads=2,
        num_kv_heads=1,
        hidden_dim=256,
        chunk_size=16,
        conv_size=4,
        max_seq_len=32,
        backend="pytorch_varlen",
        freeze_token_embedding=True,
    )
    student.init_from_clip_teacher(teacher, freeze_token_embedding=True)

    text_ds = DistillTextDataset(
        tokenizer=tok,
        texts=["red car left", "blue sky", "tall dog", "small chair"],
    )
    text_loader = DataLoader(text_ds, batch_size=2, shuffle=False, collate_fn=VarlenTextCollator())

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_mgr = HFCheckpointManager(repo_id="CBG6682/HybridRIS", local_dir=tmp, enabled=False)

        # Stage 1: train 1 epoch starting from fallback (no last.pt yet).
        s1_t1 = Stage1DistillTrainer(
            student=student,
            teacher=teacher,
            train_loader=text_loader,
            val_loader=text_loader,
            ckpt_manager=ckpt_mgr,
            stage_prefix="smoke/stage1",
            device="cpu",
            epochs=1,
            lr=1e-3,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        res1 = s1_t1.fit()
        assert not res1["skipped"] and res1["epochs_completed"] == 1
        assert ckpt_mgr.local_path("smoke/stage1", "last.pt").is_file()
        assert ckpt_mgr.local_path("smoke/stage1", "best.pt").is_file()

        # Re-running at epochs=1 must skip automatically.
        s1_skip = Stage1DistillTrainer(
            student=student,
            teacher=teacher,
            train_loader=text_loader,
            val_loader=text_loader,
            ckpt_manager=ckpt_mgr,
            stage_prefix="smoke/stage1",
            device="cpu",
            epochs=1,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        assert s1_skip.fit()["skipped"] is True

        # Resuming Stage 1 to epochs=2 runs only epoch 2.
        s1_t2 = Stage1DistillTrainer(
            student=student,
            teacher=teacher,
            train_loader=text_loader,
            val_loader=text_loader,
            ckpt_manager=ckpt_mgr,
            stage_prefix="smoke/stage1",
            device="cpu",
            epochs=2,
            lr=1e-3,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        res2 = s1_t2.fit()
        assert not res2["skipped"] and len(res2["history"]) == 2
        assert res2["history"][-1]["epoch"] == 2

        # Stage 2: load Stage 1 best.pt automatically and train 1 epoch -> resume to epoch 2.
        img_a = Image.new("RGB", (64, 64), color=(10, 20, 30))
        mask_a = np.zeros((64, 64), dtype=np.uint8)
        mask_a[16:48, 16:48] = 1
        records = [
            {"image_id": 1, "ann_id": 1, "ref_id": 1, "text": "center box", "pil_image": img_a, "mask_array": mask_a},
            {"image_id": 1, "ann_id": 2, "ref_id": 2, "text": "square object", "pil_image": img_a, "mask_array": mask_a},
            {"image_id": 2, "ann_id": 3, "ref_id": 3, "text": "left box", "pil_image": img_a, "mask_array": mask_a},
        ]
        ris_ds = RefCOCODataset(
            datasets=("refcoco",),
            split="val",
            tokenizer=tok,
            img_size=64,
            mask_size=16,
            grouped=True,
            is_train=False,
            return_orig_masks=True,
            records=records,
        )
        ris_loader = DataLoader(
            ris_ds,
            batch_size=2,
            shuffle=False,
            collate_fn=VarlenRISCollator(include_padded=False),
        )

        vision = DummyVisionBackbone(out_channels=(32, 64, 128, 256), freeze_stages=3, freeze_bn=True)
        seg_student = HybridVarlenTextEncoder(
            vocab_size=256,
            d_model=128,
            embed_dim=128,
            num_macro_blocks=1,
            delta_per_block=1,
            num_q_heads=2,
            num_kv_heads=1,
            hidden_dim=256,
            chunk_size=16,
            conv_size=4,
            max_seq_len=32,
            backend="pytorch_varlen",
            freeze_token_embedding=True,
        )
        seg_model = HybridRIS(
            vision_backbone=vision,
            text_encoder=seg_student,
            fpn_dim=64,
            d_model=128,
            num_q_heads=2,
            num_kv_heads=1,
            decoder_hidden_dim=256,
            con_dim=64,
            max_seq_len=32,
            use_c2_skip=True,
            backend="pytorch_varlen",
        )

        s2_t1 = Stage2SegTrainer(
            model=seg_model,
            train_loader=ris_loader,
            val_loader=ris_loader,
            ckpt_manager=ckpt_mgr,
            stage_prefix="smoke/stage2",
            stage1_prefix="smoke/stage1",
            device="cpu",
            epochs=1,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        s2_res1 = s2_t1.fit()
        assert not s2_res1["skipped"] and s2_res1["epochs_completed"] == 1
        assert ckpt_mgr.local_path("smoke/stage2", "last.pt").is_file()
        assert ckpt_mgr.local_path("smoke/stage2", "best.pt").is_file()

        s2_t2 = Stage2SegTrainer(
            model=seg_model,
            train_loader=ris_loader,
            val_loader=ris_loader,
            ckpt_manager=ckpt_mgr,
            stage_prefix="smoke/stage2",
            stage1_prefix="smoke/stage1",
            device="cpu",
            epochs=2,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        s2_res2 = s2_t2.fit()
        assert not s2_res2["skipped"] and len(s2_res2["history"]) == 2
        assert s2_res2["history"][-1]["epoch"] == 2

        eval_stats = evaluate_ris_model(seg_model, ris_loader, device="cpu", desc="Test Eval")
        assert eval_stats["num_samples"] == 3
        assert 0.0 <= eval_stats["oIoU"] <= 100.0


def test_selection_vs_mask_decomposition_and_history_json() -> None:
    """Verify selection/mask metric decomposition, cumulative history JSON, and tokenizer pickling."""
    import json
    import pickle

    # 1. Multi-object decomposition: 1 image (img_id=1) with 2 distinct GT objects (ann 10 and 20).
    gt_left = np.zeros((10, 10), dtype=np.uint8)
    gt_left[:, :4] = 1
    gt_right = np.zeros((10, 10), dtype=np.uint8)
    gt_right[:, 6:] = 1

    # Query 0 (short, len=6): correctly selects left object (IoU = 1.0 -> hit, Pr@0.9 pass).
    prob0 = np.full((10, 10), 0.1, dtype=np.float32)
    prob0[:, :4] = 0.9
    # Query 1 (long, len=15): wrong object selected (peaks on left instead of right).
    prob1 = np.full((10, 10), 0.1, dtype=np.float32)
    prob1[:, :4] = 0.85

    dec = compute_selection_and_mask_decomposition(
        prob_maps=[prob0, prob1],
        gt_masks=[gt_left, gt_right],
        image_ids=[1, 1],
        ann_ids=[10, 20],
        token_lengths=[6, 15],
        threshold=0.5,
    )
    assert dec["num_samples"] == 2
    assert dec["num_multi_obj_queries"] == 2
    assert dec["PointAcc"] == pytest.approx(50.0)
    assert dec["InstSel@1"] == pytest.approx(50.0)
    assert dec["InstSel@1_short"] == pytest.approx(100.0)
    assert dec["InstSel@1_long"] == pytest.approx(0.0)
    assert dec["num_hits_05"] == 1
    assert dec["Cond-mIoU@0.5"] == pytest.approx(100.0)
    assert dec["Cond-Pr@0.7|hit"] == pytest.approx(100.0)
    assert dec["Cond-Pr@0.9|hit"] == pytest.approx(100.0)

    # 2. Tokenizer pickling roundtrip (required for multiprocessing_context='spawn').
    tok = CLIPVarlenTokenizer(tokenize_fn=_mock_tokenize, eos_token_id=255)
    raw = pickle.dumps(tok)
    tok2 = pickle.loads(raw)
    assert torch.equal(tok.encode_varlen("red car"), tok2.encode_varlen("red car"))

    # 3. Cumulative history_path JSON persistence across resume.
    clip_stub = _TinyCLIPStub(vocab_size=256, d_model=128, embed_dim=128, n_ctx=32)
    teacher = CLIPTeacherTextEncoder(clip_stub)
    student = HybridVarlenTextEncoder(
        vocab_size=256,
        d_model=128,
        embed_dim=128,
        num_macro_blocks=1,
        delta_per_block=1,
        num_q_heads=2,
        num_kv_heads=1,
        hidden_dim=256,
        chunk_size=16,
        conv_size=4,
        max_seq_len=32,
        backend="pytorch_varlen",
        freeze_token_embedding=True,
    )
    text_ds = DistillTextDataset(tokenizer=tok, texts=["a cat", "a dog"], seed=42)
    text_loader = DataLoader(text_ds, batch_size=2, shuffle=False, collate_fn=VarlenTextCollator())

    with tempfile.TemporaryDirectory() as tmp:
        hist_file = Path(tmp) / "history" / "s1.json"
        mgr = HFCheckpointManager(local_dir=tmp, enabled=False)
        Stage1DistillTrainer(
            student=student,
            teacher=teacher,
            train_loader=text_loader,
            val_loader=text_loader,
            ckpt_manager=mgr,
            stage_prefix="s1_test",
            device="cpu",
            epochs=1,
            use_amp=False,
            resume_from_last=False,
            upload_checkpoints=False,
            log_interval=1,
            history_path=hist_file,
        ).fit()
        Stage1DistillTrainer(
            student=student,
            teacher=teacher,
            train_loader=text_loader,
            val_loader=text_loader,
            ckpt_manager=mgr,
            stage_prefix="s1_test",
            device="cpu",
            epochs=2,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
            log_interval=1,
            history_path=hist_file,
        ).fit()
        loaded_hist = json.loads(hist_file.read_text(encoding="utf-8"))
        assert [h["epoch"] for h in loaded_hist] == [1, 2]
        hf_hist = mgr.local_path("s1_test", "history.json")
        assert hf_hist.is_file() and len(json.loads(hf_hist.read_text(encoding="utf-8"))) == 2
