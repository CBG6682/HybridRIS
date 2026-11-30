"""CLI script for Stage 1 Text Encoder Knowledge Distillation."""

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

logger = get_logger("hybridris.train_distill")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Stage 1 distillation."""
    parser = argparse.ArgumentParser(description="Stage 1: CLIP -> HybridVarlenTextEncoder Distillation")
    parser.add_argument("--config", type=str, default="configs/stage1_distill.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--checkpoints-dir", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--stage-prefix", type=str, default=None)
    parser.add_argument("--backend", type=str, choices=["kernel", "pytorch_varlen", "pytorch_batched"], default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", dest="resume", action="store_true", default=None)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--history-json", type=str, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    return parser


def run_distill(
    cfg: Dict[str, Any],
    device: Optional[str] = None,
    history_json: Optional[str] = None,
    log_interval: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 knowledge distillation pipeline from parsed config."""
    import open_clip
    import torch
    from torch.utils.data import DataLoader

    from hybridris.data.coco_captions import DistillTextDataset
    from hybridris.data.collate import VarlenTextCollator
    from hybridris.data.hf_download import (
        build_filtered_metadata_cache,
        collect_eval_image_ids,
        load_filtered_distill_texts_parquet,
        load_refcoco_hf_split,
        prepare_coco_captions,
    )
    from hybridris.data.refcoco import CLIPVarlenTokenizer, extract_refcoco_records
    from hybridris.engine.hf_checkpoint import HFCheckpointManager
    from hybridris.engine.trainer_distill import Stage1DistillTrainer
    from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    hf_cfg = cfg["hf"]

    data_dir = Path(data_cfg.get("data_dir") or get_default_data_dir())
    refcoco_datasets = data_cfg.get("refcoco_datasets", ("refcoco", "refcoco+", "refcocog"))
    include_captions = bool(data_cfg.get("include_captions", True))
    hf_repo_id = hf_cfg.get("repo_id", "CBG6682/HybridRIS")
    push_to_hf = bool(hf_cfg.get("upload_checkpoints", True))

    logger.info("[Stage1 1/4] Synchronizing filtered Parquet metadata cache in %s...", data_dir)
    filtered_cache_dir = build_filtered_metadata_cache(
        data_dir=data_dir,
        include_captions=include_captions,
        datasets_list=refcoco_datasets,
        hf_repo_id=hf_repo_id,
        push_to_hf=push_to_hf,
    )
    eval_image_ids = collect_eval_image_ids(
        data_dir=data_dir,
        datasets_list=refcoco_datasets,
        hf_repo_id=hf_repo_id,
        push_to_hf=push_to_hf,
    )

    captions_json = data_dir / "annotations" / "captions_train2014.json"
    if include_captions and not (filtered_cache_dir / "distill_train_texts.parquet").is_file() and not captions_json.is_file():
        captions_json = prepare_coco_captions(data_dir)

    logger.info("[Stage1 2/4] Tokenizing & indexing Stage 1 text datasets...")
    tok = CLIPVarlenTokenizer(model_name=model_cfg.get("clip_model_name", "RN50"))
    train_ds = DistillTextDataset(
        tokenizer=tok,
        refcoco_datasets=refcoco_datasets,
        captions_json=captions_json if include_captions else None,
        exclude_image_ids=eval_image_ids,
        max_samples=data_cfg.get("max_train_samples"),
        seed=seed,
        filtered_cache_dir=filtered_cache_dir,
        split="train",
    )

    if (filtered_cache_dir / "distill_val_texts.parquet").is_file():
        val_texts = load_filtered_distill_texts_parquet(filtered_cache_dir, split="val")
    else:
        val_hf = load_refcoco_hf_split("refcoco", "val")
        val_texts = [r["text"] for r in extract_refcoco_records(val_hf, "refcoco", "val")]
    val_ds = DistillTextDataset(
        tokenizer=tok,
        texts=val_texts,
        max_samples=data_cfg.get("max_val_samples", 4096),
        seed=seed,
    )

    collator = VarlenTextCollator()
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(data_cfg.get("batch_size", 256))
    loader_kw: Dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (dev_str.startswith("cuda")),
        "collate_fn": collator,
    }
    if num_workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
        loader_kw["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    logger.info(
        "[Stage1 2/4] Datasets ready: train=%d (%d steps/epoch, bs=%d, workers=%d) | val=%d",
        len(train_ds),
        len(train_loader),
        batch_size,
        num_workers,
        len(val_ds),
    )

    logger.info("[Stage1 3/4] Initializing CLIP teacher and HybridVarlenTextEncoder...")
    clip_model, _, _ = open_clip.create_model_and_transforms(
        model_cfg.get("clip_model_name", "RN50"),
        pretrained=model_cfg.get("clip_pretrained", "openai"),
    )
    teacher = CLIPTeacherTextEncoder(clip_model)
    student = HybridVarlenTextEncoder(
        vocab_size=int(teacher.token_embedding.num_embeddings),
        d_model=int(model_cfg.get("d_model", teacher.d_model)),
        embed_dim=int(model_cfg.get("embed_dim", teacher.embed_dim)),
        num_macro_blocks=int(model_cfg.get("num_macro_blocks", 2)),
        delta_per_block=int(model_cfg.get("delta_per_block", 3)),
        num_q_heads=int(model_cfg.get("num_q_heads", 8)),
        num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
        hidden_dim=int(model_cfg.get("hidden_dim", 1536)),
        chunk_size=int(model_cfg.get("chunk_size", 64)),
        conv_size=int(model_cfg.get("conv_size", 4)),
        max_seq_len=int(model_cfg.get("max_seq_len", 512)),
        backend=model_cfg.get("backend", "kernel"),
        freeze_token_embedding=bool(model_cfg.get("freeze_token_embedding", True)),
    )
    student.init_from_clip_teacher(
        teacher,
        freeze_token_embedding=bool(model_cfg.get("freeze_token_embedding", True)),
    )

    ckpt_mgr = HFCheckpointManager(
        repo_id=hf_cfg.get("repo_id", "CBG6682/HybridRIS"),
        local_dir=train_cfg.get("checkpoints_dir", "./checkpoints"),
        enabled=bool(hf_cfg.get("enabled", True)),
    )
    stage_prefix = hf_cfg.get("stage_prefix", "stage1")
    eff_history_path = history_json or f"outputs/history/{stage_prefix.replace('/', '_')}_history.json"
    logger.info("[Stage1 4/4] Starting distillation trainer (history=%s)...", eff_history_path)
    trainer = Stage1DistillTrainer(
        student=student,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        ckpt_manager=ckpt_mgr,
        stage_prefix=stage_prefix,
        device=dev_str,
        epochs=int(train_cfg.get("epochs", 10)),
        lr=float(train_cfg.get("lr", 5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.05)),
        lambda_mse=float(loss_cfg.get("lambda_mse", 1.0)),
        lambda_cos=float(loss_cfg.get("lambda_cos", 1.0)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        use_amp=bool(train_cfg.get("use_amp", True)),
        resume_from_last=bool(train_cfg.get("resume_from_last", True)),
        upload_checkpoints=bool(hf_cfg.get("upload_checkpoints", True)),
        log_interval=log_interval,
        history_path=eff_history_path,
    )
    try:
        result = trainer.fit()
        logger.info("Stage 1 completed: skipped=%s epochs=%s best=%.4f", result.get("skipped"), result.get("epochs_completed"), result.get("best_metric"))
        return result
    finally:
        del trainer, student, teacher
        gc.collect()
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = parse_cli_overrides(args.override) if args.override else {}
    cfg = load_config(args.config, overrides=overrides)

    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.checkpoints_dir is not None:
        cfg["train"]["checkpoints_dir"] = args.checkpoints_dir
    if args.hf_repo is not None:
        cfg["hf"]["repo_id"] = args.hf_repo
    if args.stage_prefix is not None:
        cfg["hf"]["stage_prefix"] = args.stage_prefix
    if args.backend is not None:
        cfg["model"]["backend"] = args.backend
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.max_train_samples is not None:
        cfg["data"]["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        cfg["data"]["max_val_samples"] = args.max_val_samples
    if args.resume is not None:
        cfg["train"]["resume_from_last"] = args.resume
    if args.no_upload:
        cfg["hf"]["upload_checkpoints"] = False

    run_distill(
        cfg,
        device=args.device,
        history_json=args.history_json,
        log_interval=args.log_interval,
    )
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
