"""CLI script for Stage 2 End-to-End Referring Image Segmentation training."""

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config, parse_cli_overrides
from hybridris.utils.logging import get_default_data_dir, get_logger
from hybridris.utils.seed import seed_everything

logger = get_logger("hybridris.train_seg")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Stage 2 segmentation training."""
    parser = argparse.ArgumentParser(description="Stage 2: End-to-End HybridRIS / BaselineCRIS Training")
    parser.add_argument("--config", type=str, default="configs/stage2_train.yaml")
    parser.add_argument("--arch", type=str, choices=["hybrid_ris", "baseline_cris"], default=None)
    parser.add_argument("--backend", type=str, choices=["kernel", "pytorch_varlen", "pytorch_batched"], default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--checkpoints-dir", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--stage-prefix", type=str, default=None)
    parser.add_argument("--stage1-prefix", type=str, default=None)
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-images", type=int, default=None)
    parser.add_argument("--max-queries-per-image", type=int, default=None)
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--max-val-images", type=int, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--resume", dest="resume", action="store_true", default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--history-json", type=str, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    return parser


def run_train_seg(
    cfg: Dict[str, Any],
    device: Optional[str] = None,
    stage1_ckpt: Optional[str] = None,
    history_json: Optional[str] = None,
    log_interval: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute Stage 2 end-to-end segmentation training."""
    import torch
    from torch.utils.data import DataLoader

    from hybridris.data.collate import VarlenRISCollator
    from hybridris.data.hf_download import collect_eval_image_ids, prepare_all_datasets
    from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset
    from hybridris.engine.hf_checkpoint import HFCheckpointManager
    from hybridris.engine.trainer_seg import Stage2SegTrainer
    from hybridris.models.baseline_cris import BaselineCRIS
    from hybridris.models.hybrid_ris import HybridRIS

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    hf_cfg = cfg["hf"]

    data_dir = Path(data_cfg.get("data_dir") or get_default_data_dir())
    images_dir = data_dir / "train2014"
    hf_repo_id = hf_cfg.get("repo_id", "CBG6682/HybridRIS")
    push_to_hf = bool(hf_cfg.get("upload_checkpoints", True))
    logger.info("[Stage2 1/4] Verifying dataset cache & images in %s...", data_dir)
    if not images_dir.is_dir() or not any(images_dir.iterdir()):
        prepare_all_datasets(
            data_dir=data_dir,
            include_captions=False,
            include_images=True,
            hf_repo_id=hf_repo_id,
            push_to_hf=push_to_hf,
        )

    eval_image_ids = collect_eval_image_ids(
        data_dir=data_dir,
        hf_repo_id=hf_repo_id,
        push_to_hf=push_to_hf,
    )
    logger.info("[Stage2 2/4] Loading RefCOCO/+/g train & val datasets...")
    tok = CLIPVarlenTokenizer(model_name=model_cfg.get("clip_model_name", "RN50"))

    train_ds = RefCOCODataset(
        images_dir=images_dir,
        datasets=data_cfg.get("train_datasets", ("refcoco", "refcoco+", "refcocog")),
        split="train",
        tokenizer=tok,
        img_size=int(data_cfg.get("img_size", 416)),
        mask_size=int(data_cfg.get("mask_size", 104)),
        grouped=bool(data_cfg.get("grouped", True)),
        max_queries_per_image=data_cfg.get("max_queries_per_image", 8),
        is_train=True,
        return_orig_masks=False,
        exclude_image_ids=eval_image_ids,
        max_samples=data_cfg.get("max_train_images"),
        seed=seed,
    )
    val_ds = RefCOCODataset(
        images_dir=images_dir,
        datasets=[data_cfg.get("val_dataset", "refcoco")],
        split=data_cfg.get("val_split", "val"),
        tokenizer=tok,
        img_size=int(data_cfg.get("img_size", 416)),
        mask_size=int(data_cfg.get("mask_size", 104)),
        grouped=bool(data_cfg.get("grouped", True)),
        max_queries_per_image=None,
        is_train=False,
        return_orig_masks=True,
        max_samples=data_cfg.get("max_val_images"),
        seed=seed,
    )

    arch = model_cfg.get("arch", "hybrid_ris")
    backend = model_cfg.get("backend", "kernel")
    collator = VarlenRISCollator(
        include_padded=(backend == "pytorch_batched"),
        include_clip77=(arch == "baseline_cris"),
    )

    num_workers = int(data_cfg.get("num_workers", 2))
    pin_mem = dev_str.startswith("cuda")
    loader_kw: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_mem,
        "collate_fn": collator,
    }
    if num_workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["persistent_workers"] = True

    train_bs = int(data_cfg.get("batch_images", 8))
    val_bs = int(data_cfg.get("val_batch_images", data_cfg.get("batch_images", 8)))
    train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, **loader_kw)
    logger.info(
        "[Stage2 2/4] Datasets ready: train_imgs=%d (%d steps/epoch, bs=%d, workers=%d) | val_imgs=%d",
        len(train_ds),
        len(train_loader),
        train_bs,
        num_workers,
        len(val_ds),
    )
    logger.info("[Stage2 3/4] Building %s model (backend=%s)...", arch, backend)

    if arch == "hybrid_ris":
        model = HybridRIS.from_pretrained_clip(
            model_name=model_cfg.get("clip_model_name", "RN50"),
            pretrained=model_cfg.get("clip_pretrained", "openai"),
            backend=backend,
            freeze_stages=int(model_cfg.get("freeze_stages", 3)),
            freeze_bn=bool(model_cfg.get("freeze_bn", True)),
            freeze_token_embedding=bool(model_cfg.get("freeze_token_embedding", True)),
            num_q_heads=int(model_cfg.get("num_q_heads", 8)),
            num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
            text_hidden_dim=int(model_cfg.get("text_hidden_dim", 1536)),
            decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 1536)),
            fpn_dim=int(model_cfg.get("fpn_dim", 256)),
            con_dim=int(model_cfg.get("con_dim", 256)),
            max_seq_len=int(model_cfg.get("max_seq_len", 512)),
            use_c2_skip=bool(model_cfg.get("use_c2_skip", True)),
        )
        stage1_prefix = hf_cfg.get("stage1_prefix", "stage1")
    elif arch == "baseline_cris":
        model = BaselineCRIS.from_pretrained_clip(
            model_name=model_cfg.get("clip_model_name", "RN50"),
            pretrained=model_cfg.get("clip_pretrained", "openai"),
            freeze_stages=int(model_cfg.get("freeze_stages", 3)),
            freeze_bn=bool(model_cfg.get("freeze_bn", True)),
            proj_dim=int(model_cfg.get("fpn_dim", 256)),
            con_dim=int(model_cfg.get("con_dim", 256)),
        )
        stage1_prefix = None
    else:
        raise ValueError(f"Unsupported arch={arch!r}")

    ckpt_mgr = HFCheckpointManager(
        repo_id=hf_cfg.get("repo_id", "CBG6682/HybridRIS"),
        local_dir=train_cfg.get("checkpoints_dir", "./checkpoints"),
        enabled=bool(hf_cfg.get("enabled", True)),
    )
    stage_prefix = hf_cfg.get("stage_prefix", "stage2")
    eff_history_path = history_json or f"outputs/history/{stage_prefix.replace('/', '_')}_history.json"
    logger.info("[Stage2 4/4] Starting Stage 2 trainer (history=%s)...", eff_history_path)
    trainer = Stage2SegTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        ckpt_manager=ckpt_mgr,
        stage_prefix=stage_prefix,
        stage1_prefix=stage1_prefix,
        stage1_ckpt_path=stage1_ckpt,
        device=dev_str,
        epochs=int(train_cfg.get("epochs", 15)),
        backbone_lr=float(train_cfg.get("backbone_lr", 1e-5)),
        head_lr=float(train_cfg.get("head_lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        grad_accum_steps=int(train_cfg.get("grad_accum_steps", 1)),
        lambda_bce=float(loss_cfg.get("lambda_bce", 1.0)),
        lambda_dice=float(loss_cfg.get("lambda_dice", 1.0)),
        lambda_con=float(loss_cfg.get("lambda_con", 0.1)),
        lambda_inter=float(loss_cfg.get("lambda_inter", 0.0)),
        temperature=float(loss_cfg.get("temperature", 0.07)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        eval_threshold=float(train_cfg.get("eval_threshold", 0.5)),
        use_amp=bool(train_cfg.get("use_amp", True)),
        resume_from_last=bool(train_cfg.get("resume_from_last", True)),
        upload_checkpoints=bool(hf_cfg.get("upload_checkpoints", True)),
        log_interval=log_interval,
        history_path=eff_history_path,
    )
    try:
        result = trainer.fit()
        logger.info("Stage 2 completed: skipped=%s epochs=%s best=%.4f", result.get("skipped"), result.get("epochs_completed"), result.get("best_metric"))
        return result
    finally:
        del trainer, model
        gc.collect()
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = parse_cli_overrides(args.override) if args.override else {}
    cfg = load_config(args.config, overrides=overrides)

    if args.arch is not None:
        cfg["model"]["arch"] = args.arch
    if args.backend is not None:
        cfg["model"]["backend"] = args.backend
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.checkpoints_dir is not None:
        cfg["train"]["checkpoints_dir"] = args.checkpoints_dir
    if args.hf_repo is not None:
        cfg["hf"]["repo_id"] = args.hf_repo
    if args.stage_prefix is not None:
        cfg["hf"]["stage_prefix"] = args.stage_prefix
    if args.stage1_prefix is not None:
        cfg["hf"]["stage1_prefix"] = args.stage1_prefix
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_images is not None:
        cfg["data"]["batch_images"] = args.batch_images
    if args.max_queries_per_image is not None:
        cfg["data"]["max_queries_per_image"] = args.max_queries_per_image
    if args.max_train_images is not None:
        cfg["data"]["max_train_images"] = args.max_train_images
    if args.max_val_images is not None:
        cfg["data"]["max_val_images"] = args.max_val_images
    if args.backbone_lr is not None:
        cfg["train"]["backbone_lr"] = args.backbone_lr
    if args.head_lr is not None:
        cfg["train"]["head_lr"] = args.head_lr
    if args.grad_accum_steps is not None:
        cfg["train"]["grad_accum_steps"] = args.grad_accum_steps
    if args.resume is not None:
        cfg["train"]["resume_from_last"] = args.resume
    if args.no_upload:
        cfg["hf"]["upload_checkpoints"] = False

    run_train_seg(
        cfg,
        device=args.device,
        stage1_ckpt=args.stage1_ckpt,
        history_json=args.history_json,
        log_interval=args.log_interval,
    )
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
