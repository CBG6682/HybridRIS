"""CLI evaluation script computing oIoU, mIoU, and Pr@0.5/0.7/0.9 across RefCOCO splits."""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config, parse_cli_overrides
from hybridris.utils.logging import get_default_data_dir, get_logger

logger = get_logger("hybridris.eval")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for RIS accuracy evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate HybridRIS / BaselineCRIS on RefCOCO, RefCOCO+, G-Ref")
    parser.add_argument("--config", type=str, default="configs/benchmark.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--stage-prefix", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--checkpoints-dir", type=str, default="./checkpoints")
    parser.add_argument("--arch", type=str, choices=["hybrid_ris", "baseline_cris"], default="hybrid_ris")
    parser.add_argument("--backend", type=str, choices=["kernel", "pytorch_varlen", "pytorch_batched"], default="kernel")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--skip-if-missing", action="store_true", help="Exit 0 gracefully when no checkpoint exists")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--override", nargs="*", default=[])
    return parser


def run_eval(
    cfg: Dict[str, Any],
    checkpoint: Optional[str] = None,
    checkpoints_dir: str = "./checkpoints",
    arch: str = "hybrid_ris",
    backend: str = "kernel",
    datasets_filter: Optional[List[str]] = None,
    max_images: Optional[int] = None,
    threshold: Optional[float] = None,
    fp16: bool = True,
    skip_if_missing: bool = False,
    output_json: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Run original-resolution RIS evaluation across all configured splits."""
    import torch
    from torch.utils.data import DataLoader

    from hybridris.data.collate import VarlenRISCollator
    from hybridris.data.hf_download import normalize_dataset_name, prepare_all_datasets
    from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset
    from hybridris.engine.evaluator import evaluate_ris_model
    from hybridris.engine.hf_checkpoint import HFCheckpointManager
    from hybridris.models.baseline_cris import BaselineCRIS
    from hybridris.models.hybrid_ris import HybridRIS

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    hf_cfg = cfg.get("hf", {})
    bench_cfg = cfg.get("benchmark", {})

    ckpt_path = Path(checkpoint) if checkpoint is not None else None
    if ckpt_path is None:
        mgr = HFCheckpointManager(
            repo_id=hf_cfg.get("repo_id", "CBG6682/HybridRIS"),
            local_dir=checkpoints_dir,
            enabled=True,
        )
        ckpt_path = mgr.download_checkpoint(hf_cfg.get("stage2_prefix", "stage2"), "best.pt")

    if ckpt_path is None or not ckpt_path.is_file():
        if skip_if_missing:
            logger.info("No checkpoint found for evaluation; skipping (--skip-if-missing).")
            return {}
        raise FileNotFoundError(
            "No checkpoint provided or downloaded from HuggingFace Hub (--checkpoint or HF best.pt)."
        )

    data_dir = Path(data_cfg.get("data_dir") or get_default_data_dir())
    images_dir = data_dir / "train2014"
    if not images_dir.is_dir() or not any(images_dir.iterdir()):
        prepare_all_datasets(
            data_dir=data_dir,
            include_captions=False,
            include_images=True,
            hf_repo_id=hf_cfg.get("repo_id", "CBG6682/HybridRIS"),
            push_to_hf=bool(hf_cfg.get("upload_checkpoints", True)),
        )

    if arch == "hybrid_ris":
        model = HybridRIS.from_pretrained_clip(
            model_name=model_cfg.get("clip_model_name", "RN50"),
            pretrained=model_cfg.get("clip_pretrained", "openai"),
            backend=backend,
            num_q_heads=int(model_cfg.get("num_q_heads", 8)),
            num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
            text_hidden_dim=int(model_cfg.get("text_hidden_dim", 1536)),
            decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 1536)),
            fpn_dim=int(model_cfg.get("fpn_dim", 256)),
            con_dim=int(model_cfg.get("con_dim", 256)),
            max_seq_len=int(model_cfg.get("max_seq_len", 512)),
            use_c2_skip=bool(model_cfg.get("use_c2_skip", True)),
        )
    else:
        model = BaselineCRIS.from_pretrained_clip(
            model_name=model_cfg.get("clip_model_name", "RN50"),
            pretrained=model_cfg.get("clip_pretrained", "openai"),
            proj_dim=int(model_cfg.get("fpn_dim", 256)),
            con_dim=int(model_cfg.get("con_dim", 256)),
        )

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state_dict, strict=True)
    model = model.to(dev)
    use_fp16 = bool(fp16 and dev.type == "cuda")
    if use_fp16:
        model = model.half()

    tok = CLIPVarlenTokenizer(model_name=model_cfg.get("clip_model_name", "RN50"))
    collator = VarlenRISCollator(
        include_padded=(backend == "pytorch_batched"),
        include_clip77=(arch == "baseline_cris"),
    )

    eval_splits = data_cfg.get(
        "eval_splits",
        {
            "refcoco": ["val", "testA", "testB"],
            "refcoco+": ["val", "testA", "testB"],
            "refcocog": ["val", "test"],
        },
    )
    allowed = {normalize_dataset_name(d) for d in datasets_filter} if datasets_filter else None
    eval_thr = float(threshold if threshold is not None else bench_cfg.get("eval_threshold", 0.5))

    results: Dict[str, Dict[str, float]] = {}
    header = f"{'Dataset':<10} | {'Split':<6} | {'oIoU':>7} | {'mIoU':>7} | {'Pr@0.5':>7} | {'Pr@0.7':>7} | {'Pr@0.9':>7} | {'N':>6}"
    print("\n" + header)
    print("-" * len(header))

    for ds_name, splits in eval_splits.items():
        canon = normalize_dataset_name(ds_name)
        if allowed is not None and canon not in allowed:
            continue
        for sp in splits:
            ds = RefCOCODataset(
                images_dir=images_dir,
                datasets=[canon],
                split=sp,
                tokenizer=tok,
                img_size=int(data_cfg.get("img_size", 416)),
                mask_size=int(data_cfg.get("mask_size", 104)),
                grouped=True,
                max_queries_per_image=None,
                is_train=False,
                return_orig_masks=True,
                max_samples=max_images,
            )
            eval_num_workers = int(data_cfg.get("num_workers", 2))
            eval_loader_kw: Dict[str, Any] = {
                "batch_size": int(data_cfg.get("batch_images", 8)),
                "shuffle": False,
                "num_workers": eval_num_workers,
                "pin_memory": (dev.type == "cuda"),
                "collate_fn": collator,
            }
            if eval_num_workers > 0:
                eval_loader_kw["multiprocessing_context"] = "spawn"
                eval_loader_kw["persistent_workers"] = True
            loader = DataLoader(ds, **eval_loader_kw)
            metrics = evaluate_ris_model(
                model=model,
                dataloader=loader,
                device=dev,
                threshold=eval_thr,
                backend=backend if arch == "hybrid_ris" else None,
                use_fp16=use_fp16,
                desc=f"{canon}/{sp}",
            )
            results[f"{canon}/{sp}"] = metrics
            print(
                f"{canon:<10} | {sp:<6} | {metrics['oIoU']:>7.2f} | {metrics['mIoU']:>7.2f} | "
                f"{metrics['Pr@0.5']:>7.2f} | {metrics['Pr@0.7']:>7.2f} | {metrics['Pr@0.9']:>7.2f} | "
                f"{int(metrics['num_samples']):>6}"
            )

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info("Saved evaluation JSON to %s", out_path)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = parse_cli_overrides(args.override) if args.override else {}
    cfg = load_config(args.config, overrides=overrides)

    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.hf_repo is not None:
        cfg.setdefault("hf", {})["repo_id"] = args.hf_repo
    if args.stage_prefix is not None:
        cfg.setdefault("hf", {})["stage2_prefix"] = args.stage_prefix

    run_eval(
        cfg=cfg,
        checkpoint=args.checkpoint,
        checkpoints_dir=args.checkpoints_dir,
        arch=args.arch,
        backend=args.backend,
        datasets_filter=args.datasets,
        max_images=args.max_images,
        threshold=args.threshold,
        fp16=args.fp16,
        skip_if_missing=args.skip_if_missing,
        output_json=args.output_json,
        device=args.device,
    )


if __name__ == "__main__":
    main()
