"""CLI script for mini-subset smoke training, HF auto-resume verification, and inference plot."""

import argparse
import gc
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config
from hybridris.utils.logging import get_default_data_dir, get_logger
from hybridris.utils.seed import seed_everything

logger = get_logger("hybridris.smoke_test")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for smoke training, HF resume verification, and inference visualization."""
    parser = argparse.ArgumentParser(description="Run smoke train, HF auto-resume test, and mask inference")
    parser.add_argument("--config", type=str, default="configs/smoke_test.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--output-image", type=str, default="outputs/smoke_predictions.png")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-upload", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    import matplotlib.pyplot as plt
    import open_clip
    import torch
    from torch.utils.data import DataLoader

    from hybridris.data.coco_captions import DistillTextDataset
    from hybridris.data.collate import VarlenRISCollator, VarlenTextCollator
    from hybridris.data.hf_download import (
        collect_eval_image_ids,
        load_filtered_distill_texts_parquet,
        load_refcoco_hf_split,
        prepare_all_datasets,
    )
    from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset, extract_refcoco_records, unletterbox_logits
    from hybridris.engine.evaluator import compute_mask_iou, evaluate_ris_model
    from hybridris.engine.hf_checkpoint import HFCheckpointManager, resolve_hf_token
    from hybridris.engine.trainer_distill import Stage1DistillTrainer
    from hybridris.engine.trainer_seg import Stage2SegTrainer
    from hybridris.models.hybrid_ris import HybridRIS
    from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    if args.hf_repo is not None:
        cfg["hf"]["repo_id"] = args.hf_repo
    if args.no_upload:
        cfg["hf"]["upload_checkpoints"] = False

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    s_data = cfg["data"]
    s_model = cfg["model"]
    s_train = cfg["train"]
    s_hf = cfg["hf"]
    upload = bool(s_hf.get("upload_checkpoints", True))
    hf_repo_id = s_hf.get("repo_id", "CBG6682/HybridRIS")

    data_dir = Path(args.data_dir or s_data.get("data_dir") or get_default_data_dir())
    filtered_cache_dir = data_dir / "filtered_cache"
    if not (data_dir / "train2014").is_dir() or not (filtered_cache_dir / "distill_train_texts.parquet").is_file():
        prepare_all_datasets(
            data_dir=data_dir,
            include_captions=True,
            include_images=True,
            hf_repo_id=hf_repo_id,
            push_to_hf=upload,
        )

    backend = s_model.get("backend", "kernel") if dev.type == "cuda" else "pytorch_varlen"

    smoke_ckpt_dir = Path(s_train.get("checkpoints_dir", "./checkpoints_smoke"))
    shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)
    smoke_mgr = HFCheckpointManager(
        repo_id=hf_repo_id,
        local_dir=smoke_ckpt_dir,
        enabled=bool(s_hf.get("enabled", True)),
    )

    eval_ids = collect_eval_image_ids(
        data_dir=data_dir,
        hf_repo_id=hf_repo_id,
        push_to_hf=upload,
    )
    tok = CLIPVarlenTokenizer(s_model.get("clip_model_name", "RN50"))

    s1_train_ds = DistillTextDataset(
        tokenizer=tok,
        refcoco_datasets=s_data["train_datasets"],
        captions_json=data_dir / "annotations" / "captions_train2014.json",
        exclude_image_ids=eval_ids,
        max_samples=int(s_data["max_distill_train_samples"]),
        filtered_cache_dir=filtered_cache_dir,
        split="train",
    )
    if (filtered_cache_dir / "distill_val_texts.parquet").is_file():
        val_texts = load_filtered_distill_texts_parquet(filtered_cache_dir, split="val")
    else:
        val_recs = extract_refcoco_records(load_refcoco_hf_split("refcoco", "val"), "refcoco", "val")
        val_texts = [r["text"] for r in val_recs]
    s1_val_ds = DistillTextDataset(
        tokenizer=tok,
        texts=val_texts,
        max_samples=int(s_data["max_distill_val_samples"]),
    )
    s1_train_loader = DataLoader(s1_train_ds, batch_size=int(s_data["distill_batch_size"]), shuffle=True, collate_fn=VarlenTextCollator())
    s1_val_loader = DataLoader(s1_val_ds, batch_size=int(s_data["distill_batch_size"]), shuffle=False, collate_fn=VarlenTextCollator())

    s2_train_ds = RefCOCODataset(
        images_dir=data_dir / "train2014",
        datasets=s_data["train_datasets"],
        split="train",
        tokenizer=tok,
        grouped=True,
        max_queries_per_image=int(s_data["max_queries_per_image"]),
        is_train=True,
        exclude_image_ids=eval_ids,
        max_samples=int(s_data["max_train_images"]),
    )
    s2_val_ds = RefCOCODataset(
        images_dir=data_dir / "train2014",
        datasets=[s_data["val_dataset"]],
        split=s_data["val_split"],
        tokenizer=tok,
        grouped=True,
        max_queries_per_image=None,
        is_train=False,
        return_orig_masks=True,
        max_samples=int(s_data["max_val_images"]),
    )
    s2_collator = VarlenRISCollator(include_padded=False, include_clip77=False)
    s2_train_loader = DataLoader(s2_train_ds, batch_size=int(s_data["seg_batch_images"]), shuffle=True, collate_fn=s2_collator)
    s2_val_loader = DataLoader(s2_val_ds, batch_size=int(s_data["seg_batch_images"]), shuffle=False, collate_fn=s2_collator)

    # 1. Fresh 2-epoch smoke training (Stage 1 -> Stage 2)
    clip_name = s_model.get("clip_model_name", "RN50")
    clip_pretrained = s_model.get("clip_pretrained", "openai")
    freeze_stages = int(s_model.get("freeze_stages", 3))
    freeze_bn = bool(s_model.get("freeze_bn", True))
    freeze_tok = bool(s_model.get("freeze_token_embedding", True))
    d_model = int(s_model.get("d_model", 512))
    fpn_dim = int(s_model.get("fpn_dim", 256))
    con_dim = int(s_model.get("con_dim", 256))
    num_q_heads = int(s_model.get("num_q_heads", 8))
    num_kv_heads = int(s_model.get("num_kv_heads", 4))
    text_hidden_dim = int(s_model.get("text_hidden_dim", 1536))
    decoder_hidden_dim = int(s_model.get("decoder_hidden_dim", 1536))
    max_seq_len = int(s_model.get("max_seq_len", 512))
    use_c2_skip = bool(s_model.get("use_c2_skip", True))

    clip_model, _, _ = open_clip.create_model_and_transforms(
        clip_name,
        pretrained=clip_pretrained,
    )
    teacher = CLIPTeacherTextEncoder(clip_model)
    student = HybridVarlenTextEncoder(
        vocab_size=int(teacher.token_embedding.num_embeddings),
        d_model=d_model,
        embed_dim=int(teacher.embed_dim),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        hidden_dim=text_hidden_dim,
        max_seq_len=max_seq_len,
        backend=backend,
        freeze_token_embedding=freeze_tok,
    )
    student.init_from_clip_teacher(teacher, freeze_token_embedding=freeze_tok)

    s1_init = Stage1DistillTrainer(
        student=student,
        teacher=teacher,
        train_loader=s1_train_loader,
        val_loader=s1_val_loader,
        ckpt_manager=smoke_mgr,
        stage_prefix=s_hf["stage1_prefix"],
        device=dev,
        epochs=int(s_train["stage1_epochs_initial"]),
        lr=float(s_train["stage1_lr"]),
        resume_from_last=False,
        upload_checkpoints=upload,
    ).fit()
    logger.info("[Smoke 1/3] Stage 1 initial best_metric=%.4f", s1_init["best_metric"])

    seg_model = HybridRIS.from_pretrained_clip(
        model_name=clip_name,
        pretrained=clip_pretrained,
        backend=backend,
        freeze_stages=freeze_stages,
        freeze_bn=freeze_bn,
        freeze_token_embedding=freeze_tok,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        text_hidden_dim=text_hidden_dim,
        decoder_hidden_dim=decoder_hidden_dim,
        fpn_dim=fpn_dim,
        con_dim=con_dim,
        max_seq_len=max_seq_len,
        use_c2_skip=use_c2_skip,
    )
    s2_init = Stage2SegTrainer(
        model=seg_model,
        train_loader=s2_train_loader,
        val_loader=s2_val_loader,
        ckpt_manager=smoke_mgr,
        stage_prefix=s_hf["stage2_prefix"],
        stage1_prefix=s_hf["stage1_prefix"],
        device=dev,
        epochs=int(s_train["stage2_epochs_initial"]),
        backbone_lr=float(s_train["backbone_lr"]),
        head_lr=float(s_train["head_lr"]),
        resume_from_last=False,
        upload_checkpoints=upload,
    ).fit()
    logger.info("[Smoke 1/3] Stage 2 initial best_oIoU=%.2f", s2_init["best_metric"])

    # 2. Simulate session interruption by wiping local smoke checkpoints only when HF upload succeeded
    if upload and resolve_hf_token() and smoke_mgr.last_upload_ok:
        logger.info("[Smoke 2/3] Deleting local smoke checkpoints to test HF auto-resume...")
        shutil.rmtree(smoke_ckpt_dir, ignore_errors=True)
    else:
        logger.info(
            "[Smoke 2/3] Testing local resume from last.pt (upload=%s, last_upload_ok=%s)...",
            upload,
            smoke_mgr.last_upload_ok,
        )

    smoke_mgr_r = HFCheckpointManager(
        repo_id=s_hf.get("repo_id", "CBG6682/HybridRIS"),
        local_dir=smoke_ckpt_dir,
        enabled=bool(s_hf.get("enabled", True)),
    )
    student_r = HybridVarlenTextEncoder(
        vocab_size=int(teacher.token_embedding.num_embeddings),
        d_model=d_model,
        embed_dim=int(teacher.embed_dim),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        hidden_dim=text_hidden_dim,
        max_seq_len=max_seq_len,
        backend=backend,
        freeze_token_embedding=freeze_tok,
    )
    s1_resumed = Stage1DistillTrainer(
        student=student_r,
        teacher=teacher,
        train_loader=s1_train_loader,
        val_loader=s1_val_loader,
        ckpt_manager=smoke_mgr_r,
        stage_prefix=s_hf["stage1_prefix"],
        device=dev,
        epochs=int(s_train["stage1_epochs_resumed"]),
        lr=float(s_train["stage1_lr"]),
        resume_from_last=True,
        upload_checkpoints=upload,
    ).fit()
    assert not s1_resumed["skipped"] and len(s1_resumed["history"]) == int(s_train["stage1_epochs_resumed"])
    assert s1_resumed["history"][-1]["epoch"] == int(s_train["stage1_epochs_resumed"])
    logger.info("[Smoke 2/3] Stage 1 resumed cleanly at Epoch %d.", s1_resumed["history"][-1]["epoch"])

    seg_model_r = HybridRIS.from_pretrained_clip(
        model_name=clip_name,
        pretrained=clip_pretrained,
        backend=backend,
        freeze_stages=freeze_stages,
        freeze_bn=freeze_bn,
        freeze_token_embedding=freeze_tok,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        text_hidden_dim=text_hidden_dim,
        decoder_hidden_dim=decoder_hidden_dim,
        fpn_dim=fpn_dim,
        con_dim=con_dim,
        max_seq_len=max_seq_len,
        use_c2_skip=use_c2_skip,
    )
    s2_resumed = Stage2SegTrainer(
        model=seg_model_r,
        train_loader=s2_train_loader,
        val_loader=s2_val_loader,
        ckpt_manager=smoke_mgr_r,
        stage_prefix=s_hf["stage2_prefix"],
        stage1_prefix=s_hf["stage1_prefix"],
        device=dev,
        epochs=int(s_train["stage2_epochs_resumed"]),
        backbone_lr=float(s_train["backbone_lr"]),
        head_lr=float(s_train["head_lr"]),
        resume_from_last=True,
        upload_checkpoints=upload,
    ).fit()
    assert not s2_resumed["skipped"] and len(s2_resumed["history"]) == int(s_train["stage2_epochs_resumed"])
    assert s2_resumed["history"][-1]["epoch"] == int(s_train["stage2_epochs_resumed"])
    logger.info("[Smoke 2/3] Stage 2 resumed cleanly at Epoch %d.", s2_resumed["history"][-1]["epoch"])

    s2_skip = Stage2SegTrainer(
        model=seg_model_r,
        train_loader=s2_train_loader,
        val_loader=s2_val_loader,
        ckpt_manager=smoke_mgr_r,
        stage_prefix=s_hf["stage2_prefix"],
        stage1_prefix=s_hf["stage1_prefix"],
        device=dev,
        epochs=int(s_train["stage2_epochs_resumed"]),
        resume_from_last=True,
        upload_checkpoints=False,
    ).fit()
    assert s2_skip["skipped"] is True
    logger.info("[Smoke 2/3] Completed-stage auto-skip verified.")

    # 3. Inference from best.pt + save visualization figure
    best_path = smoke_mgr_r.download_checkpoint(s_hf["stage2_prefix"], "best.pt")
    best_payload = torch.load(str(best_path), map_location="cpu", weights_only=False)
    seg_model_r.load_state_dict(best_payload["model_state_dict"])
    seg_model_r = seg_model_r.to(dev).eval()
    if dev.type == "cuda":
        seg_model_r = seg_model_r.half()

    eval_stats = evaluate_ris_model(
        seg_model_r,
        s2_val_loader,
        device=dev,
        use_fp16=(dev.type == "cuda"),
        desc="Smoke Best Eval",
    )
    logger.info("[Smoke 3/3] Best checkpoint eval: %s", eval_stats)

    vis_batch = next(iter(s2_val_loader))
    img_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    with torch.no_grad():
        pred_out = seg_model_r(
            images=vis_batch["images"].to(dev, dtype=img_dtype),
            input_ids_packed=vis_batch["input_ids_packed"].to(dev),
            cu_seqlens_self=vis_batch["cu_seqlens_self"].to(dev),
            cu_seqlens_q_cross=vis_batch["cu_seqlens_q_cross"].to(dev),
            query_to_img_idx=vis_batch["query_to_img_idx"].to(dev),
            max_seqlen_self=vis_batch["max_seqlen_self"],
            max_seqlen_q_cross=vis_batch["max_seqlen_q_cross"],
            queries_per_image=vis_batch["queries_per_image"],
        )

    n_show = min(3, pred_out["mask_logits"].shape[0])
    fig, axes = plt.subplots(n_show, 3, figsize=(11, 3.5 * n_show))
    if n_show == 1:
        axes = [axes]
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

    for q_idx in range(n_show):
        img_idx = int(vis_batch["query_to_img_idx"][q_idx].item())
        img_vis = (vis_batch["images"][img_idx].cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        gt_orig = vis_batch["orig_masks"][q_idx]
        lb_p = vis_batch["letterbox_params"][img_idx]
        pred_orig = (torch.sigmoid(unletterbox_logits(pred_out["mask_logits"][q_idx].float().cpu(), lb_p)) >= 0.5).numpy()
        _, _, iou_val = compute_mask_iou(pred_orig, gt_orig)

        axes[q_idx][0].imshow(img_vis)
        axes[q_idx][0].set_title(f"Query: {vis_batch['texts'][q_idx][:38]}")
        axes[q_idx][1].imshow(gt_orig, cmap="gray")
        axes[q_idx][1].set_title("Ground Truth")
        axes[q_idx][2].imshow(pred_orig, cmap="gray")
        axes[q_idx][2].set_title(f"Prediction (IoU={iou_val:.3f})")
        for ax in axes[q_idx]:
            ax.axis("off")

    out_img = Path(args.output_image)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(out_img), dpi=150)
    plt.close(fig)
    logger.info("[Smoke 3/3] Saved inference visualization to %s", out_img)

    del seg_model_r, seg_model, student_r, student, teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
