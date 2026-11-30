"""Benchmark language-backbone object selection vs end-to-end mask quality decomposition."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.config import load_config
from hybridris.utils.logging import get_default_data_dir, get_logger, get_tqdm
from hybridris.utils.seed import seed_everything

logger = get_logger("hybridris.bench_grounding")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for isolated language grounding vs conditional mask benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark CLIP vs Hybrid text backbone selection & E2E selection vs mask quality"
    )
    parser.add_argument("--config", type=str, default="configs/benchmark.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--checkpoints-dir", type=str, default="./checkpoints")
    parser.add_argument("--stage1-prefix", type=str, default="stage1")
    parser.add_argument("--stage2-prefix", type=str, default="stage2")
    parser.add_argument("--baseline-prefix", type=str, default="baseline_cris")
    parser.add_argument("--datasets", nargs="*", default=["refcoco", "refcoco+", "refcocog"])
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output-json", type=str, default="outputs/benchmark/grounding_ablation.json")
    parser.add_argument("--save-plot", type=str, default="outputs/benchmark/grounding_ablation.png")
    parser.add_argument("--device", type=str, default=None)
    return parser


def _tight_bbox_with_margin(
    mask,
    orig_w: int,
    orig_h: int,
    margin_ratio: float = 0.10,
) -> Optional[Tuple[int, int, int, int]]:
    import numpy as np

    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    dx = int(round(bw * margin_ratio))
    dy = int(round(bh * margin_ratio))
    return (
        max(0, x0 - dx),
        max(0, y0 - dy),
        min(orig_w, x1 + dx),
        min(orig_h, y1 + dy),
    )


def _encode_queries_clip(teacher, tok, texts: Sequence[str], device, batch_size: int = 64):
    import torch
    import torch.nn.functional as F

    feats = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        seqs = [tok.encode_varlen(t) for t in chunk]
        max_l = max(int(s.shape[0]) for s in seqs)
        pad = torch.zeros((len(seqs), max_l), dtype=torch.int64, device=device)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.bool, device=device)
        for j, s in enumerate(seqs):
            l = int(s.shape[0])
            pad[j, :l] = s.to(device)
            mask[j, :l] = True
        with torch.no_grad():
            out = teacher(pad, padding_mask=mask)
            feats.append(F.normalize(out["t_sent"].float(), dim=-1).cpu())
    return torch.cat(feats, dim=0)


def _encode_queries_hybrid(encoder, tok, texts: Sequence[str], device, batch_size: int = 64):
    import torch
    import torch.nn.functional as F
    from hybridris.utils.packed_ops import pack_sequences

    feats = []
    use_fp16 = getattr(encoder, "backend", "kernel") == "kernel" and device.type == "cuda"
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        seqs = [tok.encode_varlen(t).to(device) for t in chunk]
        packed, cu, max_l = pack_sequences(seqs)
        with torch.no_grad():
            if use_fp16:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out = encoder(input_ids_packed=packed, cu_seqlens_self=cu, max_seqlen_self=max_l)
            else:
                out = encoder(input_ids_packed=packed, cu_seqlens_self=cu, max_seqlen_self=max_l)
            feats.append(F.normalize(out["t_sent"].float(), dim=-1).cpu())
    return torch.cat(feats, dim=0)


def _time_standalone_text_encoder(name: str, encoder, tok, texts: Sequence[str], device, batch_size: int = 64):
    import torch
    from hybridris.utils.packed_ops import pack_sequences

    sample_texts = list(texts[: min(len(texts), batch_size * 8)])
    if not sample_texts:
        return 0.0, 0.0

    batches = []
    for i in range(0, len(sample_texts), batch_size):
        chunk = sample_texts[i : i + batch_size]
        seqs = [tok.encode_varlen(t) for t in chunk]
        if name == "clip_original":
            max_l = max(int(s.shape[0]) for s in seqs)
            pad = torch.zeros((len(seqs), max_l), dtype=torch.int64, device=device)
            mask = torch.zeros((len(seqs), max_l), dtype=torch.bool, device=device)
            for j, s in enumerate(seqs):
                l = int(s.shape[0])
                pad[j, :l] = s.to(device)
                mask[j, :l] = True
            batches.append((len(chunk), pad, mask))
        else:
            dev_seqs = [s.to(device) for s in seqs]
            packed, cu, max_l = pack_sequences(dev_seqs)
            batches.append((len(chunk), packed, cu, max_l))

    def _run_batch(b):
        if name == "clip_original":
            _, pad, mask = b
            return encoder(pad, padding_mask=mask)
        _, packed, cu, max_l = b
        return encoder(input_ids_packed=packed, cu_seqlens_self=cu, max_seqlen_self=max_l)

    with torch.no_grad():
        for _ in range(3):
            _run_batch(batches[0])
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms: List[float] = []
        total_q = 0
        total_ms = 0.0
        for b in batches:
            if device.type == "cuda":
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                _run_batch(b)
                ev_e.record()
                torch.cuda.synchronize(device)
                ms = float(ev_s.elapsed_time(ev_e))
            else:
                t0 = time.perf_counter()
                _run_batch(b)
                ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(ms)
            total_q += int(b[0])
            total_ms += ms

    latencies_ms.sort()
    p50_ms = latencies_ms[len(latencies_ms) // 2]
    qps = float(total_q) / max(1e-6, total_ms / 1000.0)
    return p50_ms, qps


def _load_state_dict(ckpt_path: Path):
    import torch

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload


def _build_hybrid_text_encoder(model_cfg: Dict[str, Any], vocab_size: int, embed_dim: int, backend: str):
    from hybridris.models.text_encoder import HybridVarlenTextEncoder

    return HybridVarlenTextEncoder(
        vocab_size=int(vocab_size),
        d_model=int(model_cfg.get("d_model", 512)),
        embed_dim=int(model_cfg.get("embed_dim", embed_dim)),
        num_macro_blocks=int(model_cfg.get("num_macro_blocks", 2)),
        delta_per_block=int(model_cfg.get("delta_per_block", 3)),
        num_q_heads=int(model_cfg.get("num_q_heads", 8)),
        num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
        hidden_dim=int(model_cfg.get("text_hidden_dim", model_cfg.get("hidden_dim", 1536))),
        chunk_size=int(model_cfg.get("chunk_size", 64)),
        conv_size=int(model_cfg.get("conv_size", 4)),
        max_seq_len=int(model_cfg.get("max_seq_len", 512)),
        backend=backend,
        freeze_token_embedding=bool(model_cfg.get("freeze_token_embedding", True)),
    )


def _build_hybrid_ris(model_cfg: Dict[str, Any], backend: str):
    from hybridris.models.hybrid_ris import HybridRIS

    return HybridRIS.from_pretrained_clip(
        model_name=model_cfg.get("clip_model_name", "RN50"),
        pretrained=model_cfg.get("clip_pretrained", "openai"),
        backend=backend,
        num_q_heads=int(model_cfg.get("num_q_heads", 8)),
        num_kv_heads=int(model_cfg.get("num_kv_heads", 4)),
        text_hidden_dim=int(model_cfg.get("text_hidden_dim", model_cfg.get("hidden_dim", 1536))),
        decoder_hidden_dim=int(model_cfg.get("decoder_hidden_dim", 1536)),
        fpn_dim=int(model_cfg.get("fpn_dim", 256)),
        con_dim=int(model_cfg.get("con_dim", 256)),
        max_seq_len=int(model_cfg.get("max_seq_len", 512)),
        use_c2_skip=bool(model_cfg.get("use_c2_skip", True)),
    )


def _eval_part1_isolated(
    datasets: Sequence[str],
    split: str,
    images_dir: Path,
    clip_model,
    preprocess_val,
    tok,
    text_encoders: Dict[str, Any],
    max_images: Optional[int],
    device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from hybridris.data.hf_download import normalize_dataset_name
    from hybridris.data.refcoco import RefCOCODataset, decode_coco_segmentation

    rows: List[Dict[str, Any]] = []
    sample_texts_for_speed: List[str] = []
    tqdm_fn = get_tqdm()

    for ds_raw in datasets:
        canon = normalize_dataset_name(ds_raw)
        ds = RefCOCODataset(
            images_dir=images_dir,
            datasets=[canon],
            split=split,
            tokenizer=tok,
            grouped=True,
            is_train=False,
            return_orig_masks=True,
            max_samples=max_images,
        )

        # Collect multi-object images (>= 2 distinct ann_ids) and unique object visual embeddings.
        query_items: List[Tuple[int, str, int, int]] = []  # (img_group_idx, text, target_pos, tok_len)
        vis_feats_by_group: Dict[int, torch.Tensor] = {}

        for g_idx, group in enumerate(tqdm_fn(ds.items, desc=f"Part1 {canon}/{split}", leave=False)):
            unique_recs: Dict[int, Dict[str, Any]] = {}
            for rec in group:
                aid = int(rec["ann_id"])
                if aid not in unique_recs:
                    unique_recs[aid] = rec
            if len(unique_recs) < 2:
                continue

            img_path = images_dir / group[0]["file_name"]
            if not img_path.is_file():
                continue
            pil_img = Image.open(img_path).convert("RGB")
            orig_w, orig_h = pil_img.size

            cand_aids: List[int] = []
            crop_tensors = []
            for aid, rec in unique_recs.items():
                gt_mask = decode_coco_segmentation(rec["raw_anns"], orig_h=orig_h, orig_w=orig_w)
                bbox = _tight_bbox_with_margin(gt_mask, orig_w=orig_w, orig_h=orig_h, margin_ratio=0.10)
                if bbox is None:
                    continue
                crop_tensors.append(preprocess_val(pil_img.crop(bbox)))
                cand_aids.append(aid)

            if len(cand_aids) < 2:
                continue

            crop_batch = torch.stack(crop_tensors, dim=0).to(device)
            with torch.no_grad():
                v_emb = F.normalize(clip_model.encode_image(crop_batch).float(), dim=-1).cpu()
            vis_feats_by_group[g_idx] = v_emb
            aid_to_pos = {aid: p for p, aid in enumerate(cand_aids)}

            for rec in group:
                aid = int(rec["ann_id"])
                if aid not in aid_to_pos:
                    continue
                txt = rec["text"]
                tok_len = int(tok.encode_varlen(txt).numel())
                query_items.append((g_idx, txt, aid_to_pos[aid], tok_len))

        if not query_items:
            logger.warning("No multi-object images found for %s/%s; skipping Part 1 row.", canon, split)
            continue

        all_texts = [q[1] for q in query_items]
        if len(sample_texts_for_speed) < 512:
            sample_texts_for_speed.extend(all_texts[: 512 - len(sample_texts_for_speed)])

        clip_embs = _encode_queries_clip(text_encoders["clip_original"], tok, all_texts, device)
        for enc_name, enc_mod in text_encoders.items():
            if enc_name == "clip_original":
                q_embs = clip_embs
            else:
                q_embs = _encode_queries_hybrid(enc_mod, tok, all_texts, device)

            cos_vs_clip = float(F.cosine_similarity(q_embs, clip_embs, dim=-1).mean().item())
            hits = 0
            hits_short = 0
            n_short = 0
            hits_long = 0
            n_long = 0
            rr_sum = 0.0

            for idx, (g_idx, _, target_pos, tok_len) in enumerate(query_items):
                sims = torch.mv(vis_feats_by_group[g_idx], q_embs[idx])
                top_pos = int(torch.argmax(sims).item())
                is_hit = top_pos == target_pos
                hits += int(is_hit)
                order = torch.argsort(sims, descending=True).tolist()
                rank = order.index(target_pos) + 1
                rr_sum += 1.0 / float(rank)
                if tok_len <= 10:
                    n_short += 1
                    hits_short += int(is_hit)
                else:
                    n_long += 1
                    hits_long += int(is_hit)

            n_tot = len(query_items)
            rows.append(
                {
                    "dataset": f"{canon}/{split}",
                    "backbone": enc_name,
                    "Sel@1": 100.0 * hits / float(n_tot),
                    "MRR": rr_sum / float(n_tot),
                    "Sel@1_short": 100.0 * hits_short / float(max(1, n_short)) if n_short else 0.0,
                    "Sel@1_long": 100.0 * hits_long / float(max(1, n_long)) if n_long else 0.0,
                    "CosSim_vs_CLIP": cos_vs_clip,
                    "num_queries": n_tot,
                    "num_images": len(vis_feats_by_group),
                }
            )

    speed: Dict[str, Any] = {}
    for enc_name, enc_mod in text_encoders.items():
        p50_ms, qps = _time_standalone_text_encoder(enc_name, enc_mod, tok, sample_texts_for_speed, device)
        speed[enc_name] = {"p50_ms": p50_ms, "qps": qps}

    return rows, speed


def _eval_part2_e2e(
    datasets: Sequence[str],
    split: str,
    images_dir: Path,
    tok,
    e2e_models: Dict[str, Any],
    data_cfg: Dict[str, Any],
    eval_thr: float,
    max_images: Optional[int],
    device,
) -> List[Dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    from hybridris.data.collate import VarlenRISCollator
    from hybridris.data.hf_download import normalize_dataset_name
    from hybridris.data.refcoco import RefCOCODataset, unletterbox_logits
    from hybridris.engine.evaluator import RISMetricMeter, compute_selection_and_mask_decomposition

    rows: List[Dict[str, Any]] = []
    tqdm_fn = get_tqdm()

    for m_name, model in e2e_models.items():
        is_hybrid = hasattr(model, "set_backend")
        collator = VarlenRISCollator(include_padded=False, include_clip77=(not is_hybrid))
        img_dtype = torch.float16 if next(model.parameters()).dtype == torch.float16 else torch.float32

        for ds_raw in datasets:
            canon = normalize_dataset_name(ds_raw)
            ds = RefCOCODataset(
                images_dir=images_dir,
                datasets=[canon],
                split=split,
                tokenizer=tok,
                img_size=int(data_cfg.get("img_size", 416)),
                mask_size=int(data_cfg.get("mask_size", 104)),
                grouped=True,
                max_queries_per_image=None,
                is_train=False,
                return_orig_masks=True,
                max_samples=max_images,
            )
            num_workers = int(data_cfg.get("num_workers", 2))
            loader_kw: Dict[str, Any] = {
                "batch_size": int(data_cfg.get("batch_images", 8)),
                "shuffle": False,
                "num_workers": num_workers,
                "pin_memory": (device.type == "cuda"),
                "collate_fn": collator,
            }
            if num_workers > 0:
                loader_kw["multiprocessing_context"] = "spawn"
                loader_kw["persistent_workers"] = True
            loader = DataLoader(ds, **loader_kw)

            overall_meter = RISMetricMeter()
            all_miou: List[float] = []
            point_hits_tot = 0
            inst_tot = 0
            inst_hits_tot = 0
            inst_short_tot = 0
            inst_short_hits = 0
            inst_long_tot = 0
            inst_long_hits = 0
            hits05_tot = 0
            cond_miou_sum = 0.0
            cond_pr70_sum = 0.0
            cond_pr90_sum = 0.0
            n_queries_tot = 0

            model.eval()
            for batch in tqdm_fn(loader, desc=f"Part2 {m_name} {canon}/{split}", leave=False):
                with torch.no_grad():
                    if is_hybrid:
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
                    else:
                        out = model(
                            images=batch["images"].to(device, dtype=img_dtype),
                            input_ids_clip77=batch["input_ids_clip77"].to(device),
                            query_to_img_idx=batch["query_to_img_idx"].to(device),
                        )

                mask_logits = out["mask_logits"].detach().float().cpu()
                q2i = batch["query_to_img_idx"].tolist()
                lb_list = batch["letterbox_params"]
                orig_masks = batch["orig_masks"]
                ann_ids = batch["ann_ids"].tolist()
                image_ids = batch["image_ids"]
                cu_self = batch["cu_seqlens_self"].tolist()
                tok_lens = [int(cu_self[i + 1]) - int(cu_self[i]) for i in range(len(q2i))]

                # Partition per image_id (1 grouped image item has all its GT candidates together).
                by_img: Dict[int, List[int]] = {}
                for q_idx, i_idx in enumerate(q2i):
                    by_img.setdefault(int(i_idx), []).append(q_idx)

                for i_idx, q_indices in by_img.items():
                    lb_p = lb_list[i_idx]
                    img_probs = []
                    img_gts = []
                    img_aids = []
                    img_tlens = []
                    img_iids = []
                    for q_idx in q_indices:
                        prob = torch.sigmoid(unletterbox_logits(mask_logits[q_idx], lb_p)).numpy()
                        gt = orig_masks[q_idx]
                        overall_meter.update_masks(prob >= eval_thr, gt)
                        img_probs.append(prob)
                        img_gts.append(gt)
                        img_aids.append(ann_ids[q_idx])
                        img_tlens.append(tok_lens[q_idx])
                        img_iids.append(image_ids[i_idx])

                    dec = compute_selection_and_mask_decomposition(
                        prob_maps=img_probs,
                        gt_masks=img_gts,
                        image_ids=img_iids,
                        ann_ids=img_aids,
                        token_lengths=img_tlens,
                        threshold=eval_thr,
                    )
                    n_q = int(dec["num_samples"])
                    n_queries_tot += n_q
                    all_miou.append(dec["mIoU"] * n_q)
                    point_hits_tot += round(dec["PointAcc"] * n_q / 100.0)

                    n_multi = int(dec["num_multi_obj_queries"])
                    if n_multi > 0:
                        inst_tot += n_multi
                        inst_hits_tot += round(dec["InstSel@1"] * n_multi / 100.0)
                        n_s = sum(1 for tl in img_tlens if tl <= 10)
                        n_l = len(img_tlens) - n_s
                        inst_short_tot += n_s
                        inst_short_hits += round(dec["InstSel@1_short"] * n_s / 100.0)
                        inst_long_tot += n_l
                        inst_long_hits += round(dec["InstSel@1_long"] * n_l / 100.0)

                    n_hit = int(dec["num_hits_05"])
                    if n_hit > 0:
                        hits05_tot += n_hit
                        cond_miou_sum += dec["Cond-mIoU@0.5"] * n_hit
                        cond_pr70_sum += dec["Cond-Pr@0.7|hit"] * n_hit
                        cond_pr90_sum += dec["Cond-Pr@0.9|hit"] * n_hit

            ov = overall_meter.compute()
            rows.append(
                {
                    "dataset": f"{canon}/{split}",
                    "model": m_name,
                    "oIoU": ov["oIoU"],
                    "mIoU": ov["mIoU"],
                    "Pr@0.5": ov["Pr@0.5"],
                    "PointAcc": 100.0 * point_hits_tot / float(max(1, n_queries_tot)),
                    "InstSel@1": 100.0 * inst_hits_tot / float(max(1, inst_tot)) if inst_tot else 0.0,
                    "InstSel@1_short": (
                        100.0 * inst_short_hits / float(max(1, inst_short_tot)) if inst_short_tot else 0.0
                    ),
                    "InstSel@1_long": (
                        100.0 * inst_long_hits / float(max(1, inst_long_tot)) if inst_long_tot else 0.0
                    ),
                    "Cond-mIoU@0.5": cond_miou_sum / float(max(1, hits05_tot)) if hits05_tot else 0.0,
                    "Cond-Pr@0.7|hit": cond_pr70_sum / float(max(1, hits05_tot)) if hits05_tot else 0.0,
                    "Cond-Pr@0.9|hit": cond_pr90_sum / float(max(1, hits05_tot)) if hits05_tot else 0.0,
                    "num_queries": n_queries_tot,
                    "num_multi_obj_queries": inst_tot,
                    "num_hits_05": hits05_tot,
                }
            )
    return rows


def plot_grounding_ablation(payload: Dict[str, Any], save_path: Path) -> None:
    """Plot 3-panel language-backbone selection vs conditional mask quality figure."""
    import matplotlib.pyplot as plt
    import numpy as np

    part1 = payload.get("part1_isolated", [])
    part2 = payload.get("part2_e2e", [])
    speed = payload.get("part1_speed", {})

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Isolated Language Backbone Sel@1 (+ E2E InstSel@1 if present)
    ax = axes[0]
    datasets = sorted({r["dataset"] for r in part1} or {r["dataset"] for r in part2})
    if datasets and part1:
        backbones = []
        for r in part1:
            if r["backbone"] not in backbones:
                backbones.append(r["backbone"])
        x = np.arange(len(datasets))
        width = 0.72 / max(1, len(backbones))
        for b_idx, bb in enumerate(backbones):
            vals = [
                next((r["Sel@1"] for r in part1 if r["dataset"] == ds and r["backbone"] == bb), 0.0)
                for ds in datasets
            ]
            ax.bar(x + (b_idx - (len(backbones) - 1) / 2.0) * width, vals, width, label=bb)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("A. Isolated Language Sel@1 (Frozen Visual Crops)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Part 1 data", ha="center", va="center")
        ax.set_title("A. Isolated Language Sel@1")

    # Panel B: E2E Selection vs Conditional Mask Quality (plus Short vs Long queries)
    ax = axes[1]
    if part2:
        metrics_keys = ["PointAcc", "InstSel@1", "Pr@0.5", "Cond-mIoU@0.5", "Cond-Pr@0.7|hit"]
        models = []
        for r in part2:
            if r["model"] not in models:
                models.append(r["model"])
        x = np.arange(len(metrics_keys))
        width = 0.72 / max(1, len(models))
        for m_idx, m_name in enumerate(models):
            sub = [r for r in part2 if r["model"] == m_name]
            vals = [sum(r[k] for r in sub) / float(len(sub)) for k in metrics_keys]
            ax.bar(x + (m_idx - (len(models) - 1) / 2.0) * width, vals, width, label=m_name)
        ax.set_xticks(x)
        ax.set_xticklabels(["Point\nAcc", "Inst\nSel@1", "Pr@0.5", "Cond\nmIoU", "Cond\nPr@0.7"], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Score (%)")
        ax.set_title("B. E2E Selection vs Conditional Mask Quality")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    elif part1:
        # Show Short vs Long Sel@1 breakdown from Part 1 if Stage 2 E2E weights are absent.
        backbones = []
        for r in part1:
            if r["backbone"] not in backbones:
                backbones.append(r["backbone"])
        x = np.arange(len(backbones))
        width = 0.35
        short_v = [sum(r["Sel@1_short"] for r in part1 if r["backbone"] == bb) / max(1, sum(1 for r in part1 if r["backbone"] == bb)) for bb in backbones]
        long_v = [sum(r["Sel@1_long"] for r in part1 if r["backbone"] == bb) / max(1, sum(1 for r in part1 if r["backbone"] == bb)) for bb in backbones]
        ax.bar(x - width / 2, short_v, width, label="Short (<=10 tok)")
        ax.bar(x + width / 2, long_v, width, label="Long (>10 tok)")
        ax.set_xticks(x)
        ax.set_xticklabels(backbones, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title("B. Selection by Query Length")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No Part 2 E2E checkpoint", ha="center", va="center")
        ax.set_title("B. E2E Selection vs Conditional Mask Quality")

    # Panel C: Standalone Text Backbone Throughput (QPS) & CLIP CosSim
    ax = axes[2]
    if speed:
        names = list(speed.keys())
        qps_vals = [speed[n]["qps"] for n in names]
        x = np.arange(len(names))
        bars = ax.bar(x, qps_vals, width=0.55)
        for bar, n in zip(bars, names):
            cos_vals = [r["CosSim_vs_CLIP"] for r in part1 if r["backbone"] == n]
            cos_txt = f"\ncos={sum(cos_vals)/len(cos_vals):.3f}" if cos_vals else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{speed[n]['qps']:.0f}{cos_txt}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("Queries / sec")
        ax.set_title("C. Standalone Text Encoder Throughput & CLIP Parity")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax.text(0.5, 0.5, "No speed data", ha="center", va="center")
        ax.set_title("C. Standalone Text Throughput")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=160)
    plt.close(fig)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    import open_clip
    import torch

    from hybridris.data.hf_download import prepare_all_datasets
    from hybridris.data.refcoco import CLIPVarlenTokenizer
    from hybridris.engine.hf_checkpoint import HFCheckpointManager
    from hybridris.models.baseline_cris import BaselineCRIS
    from hybridris.models.text_encoder import CLIPTeacherTextEncoder

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    hf_cfg = cfg.get("hf", {})
    bench_cfg = cfg.get("benchmark", {})

    hf_repo = args.hf_repo or hf_cfg.get("repo_id", "CBG6682/HybridRIS")
    data_dir = Path(args.data_dir or data_cfg.get("data_dir") or get_default_data_dir())
    images_dir = data_dir / "train2014"
    if not images_dir.is_dir() or not any(images_dir.iterdir()):
        prepare_all_datasets(
            data_dir=data_dir,
            include_captions=False,
            include_images=True,
            hf_repo_id=hf_repo,
            push_to_hf=False,
        )

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backend = "kernel" if dev.type == "cuda" else "pytorch_varlen"
    eval_thr = float(args.threshold if args.threshold is not None else bench_cfg.get("eval_threshold", 0.5))

    clip_name = model_cfg.get("clip_model_name", "RN50")
    clip_pretrained = model_cfg.get("clip_pretrained", "openai")
    clip_model, _, preprocess_val = open_clip.create_model_and_transforms(
        clip_name, pretrained=clip_pretrained
    )
    clip_model = clip_model.to(dev).eval()
    tok = CLIPVarlenTokenizer(model_name=clip_name)

    text_encoders: Dict[str, Any] = {"clip_original": CLIPTeacherTextEncoder(clip_model).to(dev).eval()}
    e2e_models: Dict[str, Any] = {}

    mgr = HFCheckpointManager(repo_id=hf_repo, local_dir=args.checkpoints_dir, enabled=True)

    s1_ckpt = mgr.download_checkpoint(args.stage1_prefix, "best.pt")
    if s1_ckpt is not None and s1_ckpt.is_file():
        s1_enc = _build_hybrid_text_encoder(
            model_cfg,
            vocab_size=int(text_encoders["clip_original"].token_embedding.num_embeddings),
            embed_dim=int(text_encoders["clip_original"].embed_dim),
            backend=backend,
        ).to(dev).eval()
        s1_enc.load_state_dict(_load_state_dict(s1_ckpt), strict=True)
        text_encoders["hybrid_stage1"] = s1_enc
    else:
        logger.info("No %s/best.pt checkpoint found; Part 1 will omit hybrid_stage1.", args.stage1_prefix)

    s2_ckpt = mgr.download_checkpoint(args.stage2_prefix, "best.pt")
    if s2_ckpt is not None and s2_ckpt.is_file():
        s2_model = _build_hybrid_ris(model_cfg, backend=backend).to(dev).eval()
        s2_model.load_state_dict(_load_state_dict(s2_ckpt), strict=True)
        if dev.type == "cuda":
            s2_model = s2_model.half()
        text_encoders["hybrid_stage2"] = s2_model.text_encoder
        e2e_models["hybrid_ris"] = s2_model
    else:
        logger.info("No %s/best.pt checkpoint found; Part 1/2 will omit hybrid_stage2.", args.stage2_prefix)

    base_ckpt = mgr.download_checkpoint(args.baseline_prefix, "best.pt")
    if base_ckpt is not None and base_ckpt.is_file():
        base_model = BaselineCRIS.from_pretrained_clip(
            model_name=clip_name,
            pretrained=clip_pretrained,
            proj_dim=int(model_cfg.get("fpn_dim", 256)),
            con_dim=int(model_cfg.get("con_dim", 256)),
        ).to(dev).eval()
        base_model.load_state_dict(_load_state_dict(base_ckpt), strict=True)
        if dev.type == "cuda":
            base_model = base_model.half()
        e2e_models["baseline_cris"] = base_model

    logger.info("[Grounding 1/2] Running Part 1 Isolated Language Selection Benchmark...")
    part1_rows, part1_speed = _eval_part1_isolated(
        datasets=args.datasets,
        split=args.split,
        images_dir=images_dir,
        clip_model=clip_model,
        preprocess_val=preprocess_val,
        tok=tok,
        text_encoders=text_encoders,
        max_images=args.max_images,
        device=dev,
    )

    logger.info("[Grounding 2/2] Running Part 2 E2E Selection vs Conditional Mask Quality...")
    part2_rows = _eval_part2_e2e(
        datasets=args.datasets,
        split=args.split,
        images_dir=images_dir,
        tok=tok,
        e2e_models=e2e_models,
        data_cfg=data_cfg,
        eval_thr=eval_thr,
        max_images=args.max_images,
        device=dev,
    )

    # Print formatted comparison tables.
    if part1_rows:
        print("\n=== Part 1: Isolated Language Backbone Object Selection (Identical Frozen Visual Crops) ===")
        hdr1 = f"{'Dataset':<14} | {'Backbone':<15} | {'Sel@1':>6} | {'MRR':>5} | {'Short':>6} | {'Long':>6} | {'CosSim':>6} | {'QPS':>7}"
        print(hdr1)
        print("-" * len(hdr1))
        for r in part1_rows:
            qps_v = part1_speed.get(r["backbone"], {}).get("qps", 0.0)
            print(
                f"{r['dataset']:<14} | {r['backbone']:<15} | {r['Sel@1']:>6.2f} | {r['MRR']:>5.3f} | "
                f"{r['Sel@1_short']:>6.2f} | {r['Sel@1_long']:>6.2f} | {r['CosSim_vs_CLIP']:>6.3f} | {qps_v:>7.1f}"
            )

    if part2_rows:
        print("\n=== Part 2: E2E Object Selection vs Conditional Mask Quality ===")
        hdr2 = (
            f"{'Dataset':<14} | {'Model':<14} | {'oIoU':>6} | {'mIoU':>6} | {'PointAcc':>8} | "
            f"{'InstSel@1':>9} | {'CondmIoU':>8} | {'CondPr70':>8} | {'CondPr90':>8}"
        )
        print(hdr2)
        print("-" * len(hdr2))
        for r in part2_rows:
            print(
                f"{r['dataset']:<14} | {r['model']:<14} | {r['oIoU']:>6.2f} | {r['mIoU']:>6.2f} | "
                f"{r['PointAcc']:>8.2f} | {r['InstSel@1']:>9.2f} | {r['Cond-mIoU@0.5']:>8.2f} | "
                f"{r['Cond-Pr@0.7|hit']:>8.2f} | {r['Cond-Pr@0.9|hit']:>8.2f}"
            )

    payload = {
        "split": args.split,
        "part1_isolated": part1_rows,
        "part1_speed": part1_speed,
        "part2_e2e": part2_rows,
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved grounding ablation JSON to %s", out_path)

    if args.save_plot:
        plot_grounding_ablation(payload, Path(args.save_plot))
        logger.info("Saved grounding ablation figure to %s", args.save_plot)

    del clip_model, text_encoders, e2e_models
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
