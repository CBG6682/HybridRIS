"""Comprehensive T4 latency (P50/P95), throughput, module breakdown, and Peak VRAM benchmark."""

import argparse
import csv
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config
from hybridris.utils.logging import get_logger
from hybridris.utils.seed import seed_everything

logger = get_logger("hybridris.bench_perf")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for latency and VRAM benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark BaselineCRIS vs Hybrid PyTorch Naive vs Hybrid Varlen CUDA")
    parser.add_argument("--config", type=str, default="configs/benchmark.yaml")
    parser.add_argument("--query-counts", nargs="*", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="*",
        choices=["baseline_cris", "hybrid_pytorch_batched", "hybrid_kernel"],
        default=None,
    )
    parser.add_argument("--img-size", type=int, default=416)
    parser.add_argument("--min-len", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--use-dummy-clip", action="store_true", help="Use RN50-shaped offline stub instead of downloading CLIP")
    parser.add_argument("--run-ncu", action="store_true", help="Attempt optional NVIDIA Nsight Compute profiling")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--save-plot", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def _build_offline_clip_stub(d_model: int = 512, embed_dim: int = 1024, n_ctx: int = 77):
    import torch
    import torch.nn as nn

    class _TransformerStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.batch_first = True
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,
                dim_feedforward=d_model * 4,
                dropout=0.0,
                batch_first=True,
                activation="gelu",
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=12)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            return self.enc(x, mask=attn_mask)

    class _ClipStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_embedding = nn.Embedding(49408, d_model)
            self.positional_embedding = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
            self.transformer = _TransformerStub()
            self.ln_final = nn.LayerNorm(d_model)
            self.text_projection = nn.Parameter(torch.randn(d_model, embed_dim) * 0.02)
            causal = torch.triu(torch.full((n_ctx, n_ctx), float("-inf")), diagonal=1)
            self.register_buffer("attn_mask", causal)

    return _ClipStub()


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _build_model_for_bench(name: str, model_cfg: Dict[str, Any], use_dummy_clip: bool, device):
    import open_clip

    from hybridris.models.baseline_cris import BaselineCRIS, _CRISClipTextWrapper
    from hybridris.models.hybrid_ris import HybridRIS
    from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder
    from hybridris.models.vision_backbone import DummyVisionBackbone

    if not use_dummy_clip:
        if name == "baseline_cris":
            model = BaselineCRIS.from_pretrained_clip(
                model_name=model_cfg.get("clip_model_name", "RN50"),
                pretrained=model_cfg.get("clip_pretrained", "openai"),
                proj_dim=int(model_cfg.get("fpn_dim", 256)),
                con_dim=int(model_cfg.get("con_dim", 256)),
            )
        else:
            backend = "kernel" if name == "hybrid_kernel" else "pytorch_batched"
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
        vision = DummyVisionBackbone(out_channels=(256, 512, 1024, 2048))
        clip_stub = _build_offline_clip_stub()
        if name == "baseline_cris":
            model = BaselineCRIS(
                vision_backbone=vision,
                text_encoder=_CRISClipTextWrapper(clip_stub),
                d_model=512,
                embed_dim=1024,
                nhead=8,
                num_decoder_layers=3,
                proj_dim=int(model_cfg.get("fpn_dim", 256)),
                con_dim=int(model_cfg.get("con_dim", 256)),
            )
        else:
            backend = "kernel" if name == "hybrid_kernel" else "pytorch_batched"
            teacher = CLIPTeacherTextEncoder(clip_stub)
            text_enc = HybridVarlenTextEncoder(
                vocab_size=49408,
                d_model=512,
                embed_dim=1024,
                num_macro_blocks=2,
                delta_per_block=3,
                num_q_heads=int(model_cfg.get("num_q_heads", 8)),
                num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
                hidden_dim=int(model_cfg.get("text_hidden_dim", 1536)),
                max_seq_len=int(model_cfg.get("max_seq_len", 512)),
                backend=backend,
            )
            text_enc.init_from_clip_teacher(teacher)
            model = HybridRIS(
                vision_backbone=vision,
                text_encoder=text_enc,
                fpn_dim=int(model_cfg.get("fpn_dim", 256)),
                d_model=512,
                num_q_heads=int(model_cfg.get("num_q_heads", 8)),
                num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
                decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 1536)),
                con_dim=int(model_cfg.get("con_dim", 256)),
                max_seq_len=int(model_cfg.get("max_seq_len", 512)),
                use_c2_skip=bool(model_cfg.get("use_c2_skip", True)),
                backend=backend,
            )

    del open_clip
    return model.to(device).eval().half()


def _make_single_image_queries(
    n_queries: int,
    img_size: int,
    min_len: int,
    max_len: int,
    device,
    seed: int = 42,
):
    import torch
    from hybridris.utils.packed_ops import build_dual_cu_seqlens, pack_sequences, pad_sequences

    gen = torch.Generator(device="cpu").manual_seed(seed + n_queries)
    lengths = torch.randint(min_len, max_len + 1, (n_queries,), generator=gen).tolist()
    seqs = []
    clip77_seqs = []
    for l in lengths:
        interior = torch.randint(100, 40000, (max(1, l - 2),), generator=gen, dtype=torch.int64)
        seq = torch.cat(
            (torch.tensor([49406], dtype=torch.int64), interior, torch.tensor([49407], dtype=torch.int64))
        )
        seqs.append(seq.to(device))
        c77 = torch.zeros(77, dtype=torch.int64, device=device)
        c77[: seq.numel()] = seq.to(device)
        clip77_seqs.append(c77)

    dual = build_dual_cu_seqlens([int(s.numel()) for s in seqs], [n_queries], device=device)
    packed, _, _ = pack_sequences(seqs)
    padded, pad_mask = pad_sequences(seqs, pad_value=0)
    clip77 = torch.stack(clip77_seqs, dim=0)
    image = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float16)

    return {
        "images": image,
        "input_ids_packed": packed,
        "cu_seqlens_self": dual["cu_seqlens_self"],
        "cu_seqlens_q_cross": dual["cu_seqlens_q_cross"],
        "query_to_img_idx": dual["query_to_img_idx"],
        "max_seqlen_self": dual["max_seqlen_self"],
        "max_seqlen_q_cross": dual["max_seqlen_q_cross"],
        "input_ids_padded": padded,
        "padding_mask": pad_mask,
        "input_ids_clip77": clip77,
        "queries_per_image": [n_queries],
    }


def _measure_module_breakdown(model, batch, device, warmup: int, iters: int) -> Dict[str, float]:
    import torch

    def _time_fn(fn):
        for _ in range(warmup):
            with torch.no_grad():
                fn()
        torch.cuda.synchronize(device)
        times = []
        for _ in range(iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            with torch.no_grad():
                fn()
            e_ev.record()
            torch.cuda.synchronize(device)
            times.append(float(s_ev.elapsed_time(e_ev)))
        times.sort()
        return _percentile(times, 0.50)

    with torch.no_grad():
        vis_feats = model.vision_backbone(batch["images"])
        f_vis = model.fpn_decoder(vis_feats)
        txt_out = model.text_encoder(
            input_ids_packed=batch["input_ids_packed"],
            cu_seqlens_self=batch["cu_seqlens_self"],
            max_seqlen_self=batch["max_seqlen_self"],
        )
        dec_out = model.cross_modal_decoder(
            vis_feats=vis_feats,
            text_tokens=txt_out["h_packed"],
            cu_seqlens_self=batch["cu_seqlens_self"],
            cu_seqlens_q_cross=batch["cu_seqlens_q_cross"],
            query_to_img_idx=batch["query_to_img_idx"],
            max_seqlen_self=batch["max_seqlen_self"],
            max_seqlen_q_cross=batch["max_seqlen_q_cross"],
        )

    return {
        "vision_backbone_ms": _time_fn(lambda: model.vision_backbone(batch["images"])),
        "shared_fpn_ms": _time_fn(lambda: model.fpn_decoder(vis_feats)),
        "hybrid_text_encoder_ms": _time_fn(
            lambda: model.text_encoder(
                input_ids_packed=batch["input_ids_packed"],
                cu_seqlens_self=batch["cu_seqlens_self"],
                max_seqlen_self=batch["max_seqlen_self"],
            )
        ),
        "cross_modal_decoder_ms": _time_fn(
            lambda: model.cross_modal_decoder(
                vis_feats=vis_feats,
                text_tokens=txt_out["h_packed"],
                cu_seqlens_self=batch["cu_seqlens_self"],
                cu_seqlens_q_cross=batch["cu_seqlens_q_cross"],
                query_to_img_idx=batch["query_to_img_idx"],
                max_seqlen_self=batch["max_seqlen_self"],
                max_seqlen_q_cross=batch["max_seqlen_q_cross"],
            )
        ),
        "dynamic_mask_head_ms": _time_fn(
            lambda: model.mask_head(
                f_vis=f_vis,
                t_grounded=dec_out["t_grounded"],
                query_to_img_idx=batch["query_to_img_idx"],
                zero_copy=True,
                queries_per_image=batch["queries_per_image"],
            )
        ),
    }


def _plot_benchmark(rows: List[Dict[str, Any]], save_path: Path) -> None:
    import matplotlib.pyplot as plt

    models_order = []
    for r in rows:
        if r["model"] not in models_order:
            models_order.append(r["model"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [
        ("p50_ms", "E2E Latency P50 (ms, lower is better)", "Latency (ms)"),
        ("qps", "Throughput (Queries/sec, higher is better)", "Queries / sec"),
        ("peak_vram_mb", "Peak VRAM Allocated (MB, lower is better)", "VRAM (MB)"),
    ]
    for ax, (field, title, ylabel) in zip(axes, metrics):
        for m in models_order:
            sub = sorted([r for r in rows if r["model"] == m], key=lambda x: x["n_queries"])
            xs = [r["n_queries"] for r in sub]
            ys = [r[field] for r in sub]
            ax.plot(xs, ys, marker="o", linewidth=2, label=m)
        ax.set_title(title)
        ax.set_xlabel("Queries per Image (N)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)


def _try_ncu_profile(output_dir: Path) -> str:
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        return "ncu not installed in PATH; skipped hardware counter profiling."

    probe_cmd = [
        ncu_bin,
        "--launch-count",
        "1",
        "--metrics",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        sys.executable,
        "-c",
        "import torch; x=torch.randn(64,64,device='cuda',dtype=torch.float16); _=(x@x); torch.cuda.synchronize()",
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True)
    if proc.returncode != 0 or "ERR_NVGPUCTRPERM" in (proc.stdout + proc.stderr):
        return (
            "ncu permission denied (ERR_NVGPUCTRPERM) inside cloud container; "
            "using torch.cuda.Event + max_memory_allocated metrics."
        )
    report_path = output_dir / "ncu_probe.txt"
    report_path.write_text(proc.stdout, encoding="utf-8")
    return f"ncu probe succeeded; log saved to {report_path}"


def run_perf_benchmark(
    cfg: Dict[str, Any],
    query_counts: Optional[List[int]] = None,
    models: Optional[List[str]] = None,
    img_size: int = 416,
    min_len: int = 5,
    max_len: int = 40,
    warmup: Optional[int] = None,
    iters: Optional[int] = None,
    use_dummy_clip: bool = False,
    run_ncu: bool = False,
    output_dir: Optional[str] = None,
    save_plot: Optional[str] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run latency, throughput, breakdown, and Peak VRAM benchmarks across models."""
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run latency/VRAM benchmarks.")

    seed_everything(int(cfg.get("seed", 42)))
    dev = torch.device(device)
    model_cfg = cfg["model"]
    bench_cfg = cfg["benchmark"]

    q_counts = [int(n) for n in (query_counts or bench_cfg.get("query_counts", [1, 4, 8, 16, 32]))]
    model_names = list(models or bench_cfg.get("models", ["baseline_cris", "hybrid_pytorch_batched", "hybrid_kernel"]))
    n_warmup = int(warmup if warmup is not None else bench_cfg.get("warmup_iters", 10))
    n_iters = int(iters if iters is not None else bench_cfg.get("measure_iters", 50))
    out_dir = Path(output_dir or bench_cfg.get("output_dir", "./outputs/benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path(save_plot) if save_plot else (out_dir / "t4_benchmark.png")

    rows: List[Dict[str, Any]] = []
    breakdown: Dict[str, float] = {}

    for m_name in model_names:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        model = _build_model_for_bench(m_name, model_cfg, use_dummy_clip=use_dummy_clip, device=dev)
        torch.cuda.synchronize(dev)
        static_vram_mb = float(torch.cuda.memory_allocated(dev)) / (1024.0 * 1024.0)

        for n_q in q_counts:
            batch = _make_single_image_queries(
                n_queries=n_q,
                img_size=img_size,
                min_len=min_len,
                max_len=max_len,
                device=dev,
            )

            def _step(model=model):
                if m_name == "baseline_cris":
                    return model(
                        images=batch["images"],
                        input_ids_clip77=batch["input_ids_clip77"],
                        query_to_img_idx=batch["query_to_img_idx"],
                    )
                if m_name == "hybrid_pytorch_batched":
                    return model(
                        images=batch["images"],
                        input_ids_padded=batch["input_ids_padded"],
                        padding_mask=batch["padding_mask"],
                        query_to_img_idx=batch["query_to_img_idx"],
                    )
                return model(
                    images=batch["images"],
                    input_ids_packed=batch["input_ids_packed"],
                    cu_seqlens_self=batch["cu_seqlens_self"],
                    cu_seqlens_q_cross=batch["cu_seqlens_q_cross"],
                    query_to_img_idx=batch["query_to_img_idx"],
                    max_seqlen_self=batch["max_seqlen_self"],
                    max_seqlen_q_cross=batch["max_seqlen_q_cross"],
                    queries_per_image=batch["queries_per_image"],
                )

            for _ in range(n_warmup):
                with torch.no_grad():
                    _step()
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

            latencies_ms: List[float] = []
            for _ in range(n_iters):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                with torch.no_grad():
                    _step()
                ev_e.record()
                torch.cuda.synchronize(dev)
                latencies_ms.append(float(ev_s.elapsed_time(ev_e)))

            peak_vram_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            latencies_ms.sort()
            p50 = _percentile(latencies_ms, 0.50)
            p95 = _percentile(latencies_ms, 0.95)
            mean_ms = sum(latencies_ms) / float(len(latencies_ms))
            qps = float(n_q) / max(1e-6, p50 / 1000.0)

            rows.append(
                {
                    "model": m_name,
                    "n_queries": n_q,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "mean_ms": mean_ms,
                    "qps": qps,
                    "static_vram_mb": static_vram_mb,
                    "peak_vram_mb": peak_vram_mb,
                    "act_vram_mb": max(0.0, peak_vram_mb - static_vram_mb),
                }
            )

        if m_name == "hybrid_kernel":
            max_n_batch = _make_single_image_queries(
                n_queries=max(q_counts),
                img_size=img_size,
                min_len=min_len,
                max_len=max_len,
                device=dev,
            )
            breakdown = _measure_module_breakdown(model, max_n_batch, dev, n_warmup, n_iters)

        del model
        torch.cuda.empty_cache()

    header = (
        f"{'Model':<24} | {'N':>3} | {'P50(ms)':>8} | {'P95(ms)':>8} | "
        f"{'QPS':>8} | {'PeakVRAM(MB)':>12} | {'ActVRAM(MB)':>11}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:<24} | {r['n_queries']:>3} | {r['p50_ms']:>8.3f} | {r['p95_ms']:>8.3f} | "
            f"{r['qps']:>8.1f} | {r['peak_vram_mb']:>12.2f} | {r['act_vram_mb']:>11.2f}"
        )

    if breakdown:
        print(f"\nModule Breakdown for hybrid_kernel (N={max(q_counts)}):")
        for k, v in breakdown.items():
            print(f"  - {k}: {v:.3f} ms")

    ncu_status = _try_ncu_profile(out_dir) if run_ncu else "skipped"
    if run_ncu:
        print(f"\nNCU Status: {ncu_status}")

    payload = {
        "gpu_name": torch.cuda.get_device_name(dev),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
        "breakdown": breakdown,
        "ncu_status": ncu_status,
    }
    (out_dir / "perf_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_dir / "perf_results.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _plot_benchmark(rows, plot_path)
    logger.info("Saved benchmark artifacts to %s and %s", out_dir, plot_path)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run_perf_benchmark(
        cfg=cfg,
        query_counts=args.query_counts,
        models=args.models,
        img_size=args.img_size,
        min_len=args.min_len,
        max_len=args.max_len,
        warmup=args.warmup,
        iters=args.iters,
        use_dummy_clip=args.use_dummy_clip,
        run_ncu=args.run_ncu,
        output_dir=args.output_dir,
        save_plot=args.save_plot,
        device=args.device,
    )


if __name__ == "__main__":
    main()
