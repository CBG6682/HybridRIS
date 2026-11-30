"""Generate publication figures (training, T4 benchmark, grounding ablation, demo, parity) into assets/."""

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config
from hybridris.utils.logging import get_default_data_dir, get_logger

logger = get_logger("hybridris.generate_assets")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for automated asset figure generation and optional HF upload."""
    parser = argparse.ArgumentParser(description="Generate HybridRIS visual evaluation figures into assets/")
    parser.add_argument("--config", type=str, default="configs/benchmark.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default="CBG6682/HybridRIS")
    parser.add_argument("--checkpoints-dir", type=str, default="./checkpoints")
    parser.add_argument("--outputs-dir", type=str, default="./outputs")
    parser.add_argument("--assets-dir", type=str, default="./assets")
    parser.add_argument("--stage1-prefix", type=str, default="stage1")
    parser.add_argument("--stage2-prefix", type=str, default="stage2")
    parser.add_argument("--num-demo-images", type=int, default=3)
    parser.add_argument("--upload-to-hf", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser


def _load_stage_history(
    mgr,
    outputs_dir: Path,
    stage_prefix: str,
) -> List[Dict[str, Any]]:
    import torch

    clean = stage_prefix.replace("/", "_")
    local_json = outputs_dir / "history" / f"{clean}_history.json"
    if local_json.is_file():
        return json.loads(local_json.read_text(encoding="utf-8"))

    dl_json = mgr.download_file(stage_prefix, "history.json")
    if dl_json is not None and dl_json.is_file():
        return json.loads(dl_json.read_text(encoding="utf-8"))

    last_pt = mgr.download_checkpoint(stage_prefix, "last.pt")
    if last_pt is not None and last_pt.is_file():
        payload = torch.load(str(last_pt), map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and payload.get("history"):
            return list(payload["history"])
    return []


def _plot_training_curves(
    s1_hist: List[Dict[str, Any]],
    s2_hist: List[Dict[str, Any]],
    save_path: Path,
) -> bool:
    if not s1_hist and not s2_hist:
        return False

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel 1: Stage 1 Loss & CosSim
    ax = axes[0]
    if s1_hist:
        ep1 = [h["epoch"] for h in s1_hist]
        tr1 = [h["train"]["loss"] for h in s1_hist]
        sim1 = [h["train"].get("cos_sim", 0.0) for h in s1_hist]
        ax.plot(ep1, tr1, marker="o", label="Train Loss", color="#1f77b4")
        if all(h.get("val") is not None for h in s1_hist):
            va1 = [h["val"]["loss"] for h in s1_hist]
            ax.plot(ep1, va1, marker="s", linestyle="--", label="Val Loss", color="#ff7f0e")
        ax2 = ax.twinx()
        ax2.plot(ep1, sim1, marker="^", linestyle=":", label="EOS CosSim", color="#2ca02c")
        ax2.set_ylabel("Cosine Similarity", color="#2ca02c")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Distillation Loss")
        ax.set_title("Stage 1: Text Distillation")
        ax.grid(True, linestyle="--", alpha=0.4)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    else:
        ax.text(0.5, 0.5, "No Stage 1 history", ha="center", va="center")
        ax.set_title("Stage 1: Text Distillation")

    # Panel 2: Stage 2 Loss Components
    ax = axes[1]
    if s2_hist:
        ep2 = [h["epoch"] for h in s2_hist]
        ax.plot(ep2, [h["train"]["loss"] for h in s2_hist], marker="o", label="Total Loss")
        ax.plot(ep2, [h["train"].get("bce", 0.0) for h in s2_hist], marker=".", linestyle="--", label="BCE")
        ax.plot(ep2, [h["train"].get("dice", 0.0) for h in s2_hist], marker=".", linestyle="-.", label="Dice")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Segmentation Loss")
        ax.set_title("Stage 2: Train Loss Curves")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Stage 2 history", ha="center", va="center")
        ax.set_title("Stage 2: Train Loss Curves")

    # Panel 3: Stage 2 Validation oIoU / mIoU / Pr@0.5
    ax = axes[2]
    if s2_hist and any(h.get("val") is not None for h in s2_hist):
        ep2 = [h["epoch"] for h in s2_hist if h.get("val") is not None]
        vals = [h["val"] for h in s2_hist if h.get("val") is not None]
        ax.plot(ep2, [v["oIoU"] for v in vals], marker="o", label="Val oIoU")
        ax.plot(ep2, [v["mIoU"] for v in vals], marker="s", label="Val mIoU")
        ax.plot(ep2, [v["Pr@0.5"] for v in vals], marker="^", linestyle="--", label="Val Pr@0.5")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric (%)")
        ax.set_title("Stage 2: Validation Metrics")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Stage 2 val metrics", ha="center", va="center")
        ax.set_title("Stage 2: Validation Metrics")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)
    return True


def _plot_t4_benchmark(perf_json: Path, save_path: Path) -> bool:
    if not perf_json.is_file():
        return False

    import matplotlib.pyplot as plt

    payload = json.loads(perf_json.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    breakdown = payload.get("breakdown", {})
    if not rows:
        return False

    models_order = []
    for r in rows:
        if r["model"] not in models_order:
            models_order.append(r["model"])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    panels = [
        (axes[0, 0], "p50_ms", "E2E Latency P50 (ms, lower is better)", "Latency (ms)"),
        (axes[0, 1], "qps", "Throughput (Queries/sec, higher is better)", "Queries / sec"),
        (axes[1, 0], "peak_vram_mb", "Peak VRAM Allocated (MB, lower is better)", "VRAM (MB)"),
    ]
    for ax, field, title, ylabel in panels:
        for m in models_order:
            sub = sorted([r for r in rows if r["model"] == m], key=lambda x: x["n_queries"])
            ax.plot([r["n_queries"] for r in sub], [r[field] for r in sub], marker="o", linewidth=2, label=m)
        ax.set_title(title)
        ax.set_xlabel("Queries per Image (N)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    ax_bd = axes[1, 1]
    if breakdown:
        labels = [k.replace("_ms", "") for k in breakdown.keys()]
        vals = [float(breakdown[k]) for k in breakdown.keys()]
        y_pos = list(range(len(labels)))
        bars = ax_bd.barh(y_pos, vals, color="#4c72b0")
        ax_bd.set_yticks(y_pos)
        ax_bd.set_yticklabels(labels, fontsize=9)
        ax_bd.invert_yaxis()
        ax_bd.set_xlabel("Latency P50 (ms)")
        ax_bd.set_title("hybrid_kernel Module Breakdown (Max N)")
        ax_bd.grid(axis="x", linestyle="--", alpha=0.4)
        for b, v in zip(bars, vals):
            ax_bd.text(v, b.get_y() + b.get_height() / 2.0, f" {v:.2f} ms", va="center", fontsize=8)
    else:
        ax_bd.text(0.5, 0.5, "No breakdown available", ha="center", va="center")
        ax_bd.set_title("hybrid_kernel Module Breakdown")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)
    return True


def _plot_correctness_parity(report_json: Path, save_path: Path) -> bool:
    if not report_json.is_file():
        return False

    import matplotlib.pyplot as plt

    results = json.loads(report_json.read_text(encoding="utf-8"))
    labels: List[str] = []
    cos_vals: List[float] = []
    err_vals: List[float] = []

    for suite_res in results:
        sname = suite_res.get("suite", "?")
        for k, v in suite_res.items():
            if isinstance(v, dict) and "cos_sim" in v:
                labels.append(f"{sname}.{k}")
                cos_vals.append(float(v["cos_sim"]))
                err_vals.append(max(1e-7, float(v["max_abs_err"])))
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, dict) and "cos_sim" in sv:
                        labels.append(f"{sname}.{k}.{sk}")
                        cos_vals.append(float(sv["cos_sim"]))
                        err_vals.append(max(1e-7, float(sv["max_abs_err"])))

    if not labels:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(15.5, max(5.2, 0.28 * len(labels))))
    y_pos = list(range(len(labels)))

    axes[0].barh(y_pos, cos_vals, color="#2ca02c")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.95, 1.001)
    axes[0].set_xlabel("Cosine Similarity (target >= 0.985)")
    axes[0].set_title("CUDA Kernel vs PyTorch Parity (CosSim)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(y_pos, err_vals, color="#dd8452")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(["" for _ in labels])
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Max Abs Error (log scale)")
    axes[1].set_title("CUDA Kernel vs PyTorch Parity (MaxAbsErr)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)
    return True


def _plot_qualitative_demo(
    cfg: Dict[str, Any],
    mgr,
    stage2_prefix: str,
    data_dir: Path,
    num_demo_images: int,
    save_path: Path,
    device,
) -> bool:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    from hybridris.data.collate import VarlenRISCollator
    from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset, unletterbox_logits
    from hybridris.engine.evaluator import compute_mask_iou
    from hybridris.models.hybrid_ris import HybridRIS

    ckpt_path = mgr.download_checkpoint(stage2_prefix, "best.pt")
    if ckpt_path is None or not ckpt_path.is_file():
        return False

    images_dir = data_dir / "train2014"
    if not images_dir.is_dir():
        return False

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    backend = "kernel" if device.type == "cuda" else "pytorch_varlen"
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
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    img_dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        model = model.half()

    tok = CLIPVarlenTokenizer(model_name=model_cfg.get("clip_model_name", "RN50"))
    ds = RefCOCODataset(
        images_dir=images_dir,
        datasets=["refcoco", "refcoco+", "refcocog"],
        split="val",
        tokenizer=tok,
        img_size=int(data_cfg.get("img_size", 416)),
        mask_size=int(data_cfg.get("mask_size", 104)),
        grouped=True,
        max_queries_per_image=None,
        is_train=False,
        return_orig_masks=True,
    )

    selected_items: List[int] = []
    for idx, grp in enumerate(ds.items):
        uniq_aids = {int(r["ann_id"]) for r in grp}
        if len(uniq_aids) >= 3 and (images_dir / grp[0]["file_name"]).is_file():
            selected_items.append(idx)
            if len(selected_items) >= max(1, int(num_demo_images)):
                break
    if not selected_items:
        selected_items = list(range(min(len(ds), max(1, int(num_demo_images)))))
    if not selected_items:
        return False

    collator = VarlenRISCollator(include_padded=False, include_clip77=False)
    palette = [(0.95, 0.25, 0.25), (0.15, 0.75, 0.35), (0.20, 0.55, 0.98)]

    n_rows = len(selected_items)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 4.1 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for row_idx, item_idx in enumerate(selected_items):
        raw_grp = ds.items[item_idx]
        # Pick 3 queries pointing to distinct ann_ids when possible.
        seen_aid = set()
        pick_indices: List[int] = []
        for qi, rec in enumerate(raw_grp):
            aid = int(rec["ann_id"])
            if aid not in seen_aid:
                seen_aid.add(aid)
                pick_indices.append(qi)
            if len(pick_indices) == 3:
                break

        sample = ds[item_idx]
        batch = collator([sample])
        with torch.no_grad():
            out = model(
                images=batch["images"].to(device, dtype=img_dtype),
                input_ids_packed=batch["input_ids_packed"].to(device),
                cu_seqlens_self=batch["cu_seqlens_self"].to(device),
                cu_seqlens_q_cross=batch["cu_seqlens_q_cross"].to(device),
                query_to_img_idx=batch["query_to_img_idx"].to(device),
                max_seqlen_self=batch["max_seqlen_self"],
                max_seqlen_q_cross=batch["max_seqlen_q_cross"],
                queries_per_image=batch["queries_per_image"],
            )

        img_path = images_dir / raw_grp[0]["file_name"]
        orig_rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
        lb_p = batch["letterbox_params"][0]
        logits = out["mask_logits"].detach().float().cpu()

        for col_idx in range(3):
            ax = axes[row_idx][col_idx]
            if col_idx >= len(pick_indices):
                ax.axis("off")
                continue
            qi = pick_indices[col_idx]
            gt = batch["orig_masks"][qi] > 0
            pred_prob = torch.sigmoid(unletterbox_logits(logits[qi], lb_p)).numpy()
            pred_bin = pred_prob >= 0.5
            _, _, iou_val = compute_mask_iou(pred_bin, gt)

            overlay = orig_rgb.copy()
            color = np.array(palette[col_idx % len(palette)], dtype=np.float32)
            overlay[pred_bin] = 0.45 * overlay[pred_bin] + 0.55 * color
            ax.imshow(overlay)
            ax.contour(gt.astype(np.float32), levels=[0.5], colors=["yellow"], linewidths=1.5)
            q_txt = batch["texts"][qi]
            if len(q_txt) > 36:
                q_txt = q_txt[:33] + "..."
            ax.set_title(f'"{q_txt}"\nIoU={iou_val*100:.1f}% (yellow=GT)', fontsize=8.5)
            ax.axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)
    del model
    gc.collect()
    return True


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    import torch

    from hybridris.engine.hf_checkpoint import HFCheckpointManager

    outputs_dir = Path(args.outputs_dir)
    out_assets_dir = outputs_dir / "assets"
    repo_assets_dir = Path(args.assets_dir)
    out_assets_dir.mkdir(parents=True, exist_ok=True)
    repo_assets_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir or cfg["data"].get("data_dir") or get_default_data_dir())
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mgr = HFCheckpointManager(repo_id=args.hf_repo, local_dir=args.checkpoints_dir, enabled=True)

    generated: List[Path] = []

    # 1. Training curves
    s1_hist = _load_stage_history(mgr, outputs_dir, args.stage1_prefix)
    s2_hist = _load_stage_history(mgr, outputs_dir, args.stage2_prefix)
    p_train = out_assets_dir / "training_curves.png"
    if _plot_training_curves(s1_hist, s2_hist, p_train):
        generated.append(p_train)

    # 2. T4 benchmark 4-panel
    p_perf = out_assets_dir / "t4_benchmark.png"
    if _plot_t4_benchmark(outputs_dir / "benchmark" / "perf_results.json", p_perf):
        generated.append(p_perf)
    elif (outputs_dir / "benchmark" / "t4_benchmark.png").is_file():
        shutil.copy2(outputs_dir / "benchmark" / "t4_benchmark.png", p_perf)
        generated.append(p_perf)

    # 3. Language-grounding vs mask-quality ablation
    p_ground = out_assets_dir / "grounding_ablation.png"
    bench_ground_png = outputs_dir / "benchmark" / "grounding_ablation.png"
    bench_ground_json = outputs_dir / "benchmark" / "grounding_ablation.json"
    if bench_ground_json.is_file():
        from scripts.bench_grounding import plot_grounding_ablation

        plot_grounding_ablation(json.loads(bench_ground_json.read_text(encoding="utf-8")), p_ground)
        generated.append(p_ground)
    elif bench_ground_png.is_file():
        shutil.copy2(bench_ground_png, p_ground)
        generated.append(p_ground)

    # 4. Multi-query qualitative predictions
    p_demo = out_assets_dir / "qualitative_demo.png"
    if _plot_qualitative_demo(
        cfg=cfg,
        mgr=mgr,
        stage2_prefix=args.stage2_prefix,
        data_dir=data_dir,
        num_demo_images=args.num_demo_images,
        save_path=p_demo,
        device=dev,
    ):
        generated.append(p_demo)

    # 5. CUDA correctness parity
    p_parity = out_assets_dir / "correctness_parity.png"
    if _plot_correctness_parity(outputs_dir / "correctness_report.json", p_parity):
        generated.append(p_parity)

    for src in generated:
        dst = repo_assets_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        logger.info("Generated asset: %s (copied to %s)", src, dst)
        if args.upload_to_hf:
            mgr.upload_asset(dst, f"assets/{dst.name}")

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
