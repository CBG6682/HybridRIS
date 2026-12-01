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
    BoundaryWeightedBCELoss,
    OverlapMaskedInterQueryContrastiveLoss,
    RISSegmentationLoss,
    SameClassDistractorLoss,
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


def test_same_class_distractor_boundary_and_intra_contrastive_losses() -> None:
    """Verify SameClassDistractorLoss, BoundaryWeightedBCELoss, and hard-margin intra-image contrastive."""
    torch.manual_seed(5)
    # 3 queries on 1 image: q0 & q1 are distinct same-class objects (ann 10 & 11, cat 28); q2 is diff class (ann 12, cat 1).
    # q3 is a paraphrase of q0 (same ann_id=10, same mask).
    h, w = 8, 8
    masks = torch.zeros(4, h, w)
    masks[0, :, :2] = 1.0
    masks[1, :, 3:5] = 1.0
    masks[2, :, 6:8] = 1.0
    masks[3, :, :2] = 1.0

    q2i = torch.zeros(4, dtype=torch.int64)
    ann_ids = torch.tensor([10, 11, 12, 10], dtype=torch.int64)
    cat_ids = torch.tensor([28, 28, 1, 28], dtype=torch.int64)

    logits = torch.full((4, h, w), 2.0, requires_grad=True)
    dis_fn = SameClassDistractorLoss(focal_gamma=1.0, other_class_weight=0.2, overlap_exclude_iou=0.5)
    loss_dis = dis_fn(logits, masks, q2i, ann_ids=ann_ids, category_ids=cat_ids)
    assert torch.isfinite(loss_dis) and float(loss_dis.item()) > 0.0
    loss_dis.backward()

    # For q0: positive target mask [:, :2] must receive ZERO distractor grad (no paraphrase/target conflict).
    assert torch.all(logits.grad[0, :, :2] == 0.0)
    # Same-class rival pixels [:, 3:5] must receive strictly stronger penalty grad than diff-class pixels [:, 6:8].
    grad_same_cls = float(logits.grad[0, :, 3:5].mean().item())
    grad_diff_cls = float(logits.grad[0, :, 6:8].mean().item())
    assert grad_same_cls > grad_diff_cls > 0.0

    # BoundaryWeightedBCELoss focuses gradient strictly on boundary ring, zero inside interior.
    bnd_fn = BoundaryWeightedBCELoss(kernel_size=3)
    m_box = torch.zeros(1, 10, 10)
    m_box[0, 2:8, 2:8] = 1.0
    z_box = torch.zeros(1, 10, 10, requires_grad=True)
    loss_bnd = bnd_fn(z_box, m_box)
    assert torch.isfinite(loss_bnd) and float(loss_bnd.item()) > 0.0
    loss_bnd.backward()
    assert torch.all(z_box.grad[0, 4:6, 4:6] == 0.0)
    assert float(z_box.grad[0, 2, 2].abs().item()) > 0.0

    # Intra-image contrastive with same-class margin stays finite & excludes paraphrases.
    vis_con = F.normalize(torch.randn(1, 16, h, w), dim=1).requires_grad_(True)
    text_con = F.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
    intra_fn = OverlapMaskedInterQueryContrastiveLoss(
        temperature=0.07,
        iou_threshold=0.1,
        same_class_margin=0.10,
        intra_image_only=True,
    )
    loss_intra = intra_fn(vis_con, text_con, masks, q2i, ann_ids=ann_ids, category_ids=cat_ids)
    assert torch.isfinite(loss_intra) and float(loss_intra.item()) > 0.0

    # Unified RISSegmentationLoss combines all terms cleanly.
    logits_u = torch.randn(4, h, w, requires_grad=True)
    unified = RISSegmentationLoss(
        lambda_bce=1.0,
        lambda_dice=1.0,
        lambda_con=0.1,
        lambda_inter=0.05,
        lambda_intra_con=0.10,
        same_class_margin=0.10,
        lambda_distract=0.50,
        lambda_boundary=0.25,
    )
    out = unified(logits_u, masks, vis_con, text_con, q2i, ann_ids=ann_ids, category_ids=cat_ids)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and float(out["distract"].item()) > 0.0 and float(out["boundary"].item()) > 0.0


def test_stage3_init_from_stage2_ema_and_multi_val_resume() -> None:
    """Verify Stage 3 loads stage2/last.pt fresh, runs baseline guard, EMA, multi-split val & resume."""
    import json

    tok = CLIPVarlenTokenizer(tokenize_fn=_mock_tokenize, eos_token_id=255)
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    m1 = np.zeros((64, 64), dtype=np.uint8)
    m1[8:32, 8:32] = 1
    m2 = np.zeros((64, 64), dtype=np.uint8)
    m2[32:56, 32:56] = 1
    records = [
        {"image_id": 1, "ann_id": 10, "ref_id": 10, "raw_anns": json.dumps({"category_id": 3}), "text": "top left car", "pil_image": img, "mask_array": m1},
        {"image_id": 1, "ann_id": 11, "ref_id": 11, "raw_anns": json.dumps({"category_id": 3}), "text": "bottom right car", "pil_image": img, "mask_array": m2},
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
    ris_loader = DataLoader(ris_ds, batch_size=2, shuffle=False, collate_fn=VarlenRISCollator(include_padded=False))

    def _make_model():
        vis = DummyVisionBackbone(out_channels=(32, 64, 128, 256), freeze_stages=-1, freeze_bn=True)
        txt = HybridVarlenTextEncoder(
            vocab_size=256, d_model=128, embed_dim=128, num_macro_blocks=1, delta_per_block=1,
            num_q_heads=2, num_kv_heads=1, hidden_dim=256, chunk_size=16, conv_size=4,
            max_seq_len=32, backend="pytorch_varlen", freeze_token_embedding=False,
        )
        return HybridRIS(
            vision_backbone=vis, text_encoder=txt, fpn_dim=64, d_model=128, num_q_heads=2, num_kv_heads=1,
            decoder_hidden_dim=256, con_dim=64, max_seq_len=32, use_c2_skip=True, backend="pytorch_varlen",
        )

    with tempfile.TemporaryDirectory() as tmp:
        mgr = HFCheckpointManager(repo_id="CBG6682/HybridRIS", local_dir=tmp, enabled=False)
        s2_model = _make_model()
        mgr.save_checkpoint(
            "stage2",
            "last.pt",
            {"stage": "stage2", "epoch": 15, "best_metric": 68.12, "model_state_dict": s2_model.state_dict()},
            upload=False,
        )

        # Fresh Stage 3 model starts with different weights; trainer must load stage2/last.pt cleanly.
        s3_model = _make_model()
        t_ep1 = Stage2SegTrainer(
            model=s3_model,
            train_loader=ris_loader,
            val_loaders={"refcoco/val": ris_loader, "refcoco+/val": ris_loader},
            ckpt_manager=mgr,
            stage_prefix="stage3",
            stage1_prefix=None,
            init_from_prefix="stage2",
            init_from_filename="last.pt",
            device="cpu",
            epochs=1,
            backbone_lr=5e-6,
            head_lr=2e-5,
            vision_early_lr=2e-6,
            text_lr=5e-6,
            token_embed_lr=2e-6,
            lambda_distract=0.5,
            lambda_boundary=0.25,
            lambda_intra_con=0.1,
            ema_decay=0.99,
            eval_baseline_before_train=True,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        res1 = t_ep1.fit()
        assert res1["epochs_completed"] == 1
        assert mgr.local_path("stage3", "best.pt").is_file()
        last1 = torch.load(str(mgr.local_path("stage3", "last.pt")), map_location="cpu", weights_only=False)
        assert "ema_state_dict" in last1 and len(last1["ema_state_dict"]) > 0
        assert "splits" in res1["history"][0]["val"]
        assert "refcoco/val" in res1["history"][0]["val"]["splits"]

        # Resume to epoch 2 cleanly.
        t_ep2 = Stage2SegTrainer(
            model=_make_model(),
            train_loader=ris_loader,
            val_loaders={"refcoco/val": ris_loader, "refcoco+/val": ris_loader},
            ckpt_manager=mgr,
            stage_prefix="stage3",
            stage1_prefix=None,
            init_from_prefix="stage2",
            init_from_filename="last.pt",
            device="cpu",
            epochs=2,
            backbone_lr=5e-6,
            head_lr=2e-5,
            vision_early_lr=2e-6,
            text_lr=5e-6,
            token_embed_lr=2e-6,
            lambda_distract=0.5,
            lambda_boundary=0.25,
            lambda_intra_con=0.1,
            ema_decay=0.99,
            eval_baseline_before_train=True,
            use_amp=False,
            resume_from_last=True,
            upload_checkpoints=False,
        )
        res2 = t_ep2.fit()
        assert not res2["skipped"] and [h["epoch"] for h in res2["history"]] == [1, 2]
