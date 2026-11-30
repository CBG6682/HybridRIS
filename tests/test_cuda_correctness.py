"""GPU CUDA correctness verification comparing kernels vs PyTorch baselines (Forward & Backward)."""

import copy
from typing import Any, Dict, List

import pytest
import torch
import torch.nn.functional as F

from hybridris.models.blocks import (
    MasterWeightDeltaBlock,
    MasterWeightFlashGQA,
    RotaryPositionalEmbedding,
)
from hybridris.models.hybrid_ris import HybridRIS
from hybridris.models.text_encoder import HybridVarlenTextEncoder
from hybridris.models.vision_backbone import DummyVisionBackbone
from hybridris.utils.packed_ops import (
    build_dual_cu_seqlens,
    build_image_kv_cu_seqlens,
    pack_sequences,
    pad_sequences,
)


def _compare_tensors(a: torch.Tensor, b: torch.Tensor, min_cos: float = 0.995) -> Dict[str, Any]:
    """Compare two tensors in FP32 via max/mean absolute error, cosine similarity, and finiteness."""
    a_f = a.detach().float().flatten()
    b_f = b.detach().float().flatten()
    finite = bool(torch.isfinite(a_f).all().item() and torch.isfinite(b_f).all().item())
    diff = (a_f - b_f).abs()
    max_err = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_err = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    if a_f.norm().item() < 1e-8 and b_f.norm().item() < 1e-8:
        cos_sim = 1.0
    else:
        cos_sim = float(F.cosine_similarity(a_f.unsqueeze(0), b_f.unsqueeze(0)).item())
    return {
        "max_abs_err": max_err,
        "mean_abs_err": mean_err,
        "cos_sim": cos_sim,
        "all_finite": finite,
        "passed": bool(finite and cos_sim >= min_cos),
    }


def verify_deltablock_cuda(device: torch.device, quick: bool = False) -> Dict[str, Any]:
    """Verify MasterWeightDeltaBlock CUDA kernel vs PyTorch reference on Forward & Backward."""
    torch.manual_seed(42)
    lengths = [7, 19, 35] if quick else [7, 19, 35, 65, 13]
    d_model = 512

    block_ref = MasterWeightDeltaBlock(
        d_model=d_model,
        num_q_heads=8,
        num_kv_heads=4,
        d_k=64,
        d_v=64,
        chunk_size=64,
        conv_size=4,
        hidden_dim=1536,
    ).to(device)
    block_kern = copy.deepcopy(block_ref)

    seqs = [torch.randn(l, d_model, device=device) * 0.2 for l in lengths]
    x_pack_r, cu, _ = pack_sequences(seqs)
    x_pack_r = x_pack_r.detach().clone().requires_grad_(True)
    x_pack_k = x_pack_r.detach().clone().requires_grad_(True)

    y_ref = block_ref(x_pack_r, cu_seqlens=cu, backend="pytorch_varlen")
    y_kern = block_kern(x_pack_k, cu_seqlens=cu, backend="kernel")

    fwd_stats = _compare_tensors(y_kern, y_ref, min_cos=0.995)

    w_grad = torch.randn_like(y_ref) * 0.1
    (y_ref * w_grad).sum().backward()
    (y_kern.float() * w_grad.float()).sum().backward()

    dx_stats = _compare_tensors(x_pack_k.grad, x_pack_r.grad, min_cos=0.990)
    dw_stats = _compare_tensors(block_kern.block.W_proj.weight.grad, block_ref.block.W_proj.weight.grad, min_cos=0.990)

    # FP16 Eval parity against pytorch_batched
    x_pad, pad_mask = pad_sequences(seqs, pad_value=0.0)
    with torch.no_grad():
        block_ref.eval().half()
        block_kern.eval().half()
        y_bat = block_ref(x_pad.half(), padding_mask=pad_mask, backend="pytorch_batched")[pad_mask]
        y_k16 = block_kern(x_pack_k.detach().half(), cu_seqlens=cu, backend="kernel")
    eval_stats = _compare_tensors(y_k16, y_bat, min_cos=0.998)

    passed = all(s["passed"] for s in (fwd_stats, dx_stats, dw_stats, eval_stats))
    return {
        "suite": "DeltaBlock",
        "fwd": fwd_stats,
        "bwd_dx": dx_stats,
        "bwd_dw": dw_stats,
        "eval_fp16": eval_stats,
        "passed": passed,
    }


def verify_self_attn_cuda(device: torch.device, quick: bool = False) -> Dict[str, Any]:
    """Verify VarlenFlashGQA Self-Attention (causal + non-causal + RoPE) vs PyTorch."""
    torch.manual_seed(43)
    lengths = [6, 17, 33] if quick else [5, 17, 33, 64, 14]
    d_model = 512
    rope = RotaryPositionalEmbedding(64, max_seq_len=256, device=device)

    all_passed = True
    details: Dict[str, Any] = {}
    for causal in (True, False):
        attn_ref = MasterWeightFlashGQA(
            embed_dim=d_model,
            num_heads_q=8,
            num_heads_kv=4,
            rope=rope,
            is_cross_attention=False,
        ).to(device)
        attn_kern = copy.deepcopy(attn_ref)

        seqs = [torch.randn(l, d_model, device=device) * 0.25 for l in lengths]
        x_r, cu, max_l = pack_sequences(seqs)
        x_r = x_r.detach().clone().requires_grad_(True)
        x_k = x_r.detach().clone().requires_grad_(True)

        y_r = attn_ref(x_r, cu_seqlens_q=cu, max_seqlen_q=max_l, is_causal=causal, backend="pytorch_varlen")
        y_k = attn_kern(x_k, cu_seqlens_q=cu, max_seqlen_q=max_l, is_causal=causal, backend="kernel")
        fwd_s = _compare_tensors(y_k, y_r, min_cos=0.995)

        g = torch.randn_like(y_r) * 0.1
        (y_r * g).sum().backward()
        (y_k.float() * g.float()).sum().backward()
        dx_s = _compare_tensors(x_k.grad, x_r.grad, min_cos=0.990)
        dw_s = _compare_tensors(attn_kern.attn.qkv_proj.weight.grad, attn_ref.attn.qkv_proj.weight.grad, min_cos=0.990)

        tag = f"causal_{causal}"
        details[tag] = {"fwd": fwd_s, "bwd_dx": dx_s, "bwd_dw": dw_s}
        all_passed &= fwd_s["passed"] and dx_s["passed"] and dw_s["passed"]

    details["suite"] = "VarlenSelfAttn"
    details["passed"] = all_passed
    return details


def verify_zero_copy_cross_attn_cuda(device: torch.device, quick: bool = False) -> Dict[str, Any]:
    """Verify Zero-Copy Multi-Query 1-Key Cross-Attention vs duplicated batched SDPA."""
    torch.manual_seed(44)
    d_model = 512
    q_lens = [6, 15, 29, 9, 11, 23, 8]
    queries_per_img = [4, 3]
    dual = build_dual_cu_seqlens(q_lens, queries_per_img, device=device)
    m_tokens_list = [169, 676] if quick else [169, 676, 2704]

    seqs = [torch.randn(l, d_model, device=device) * 0.25 for l in q_lens]
    x_packed_base, _, _ = pack_sequences(seqs)
    x_pad_base, pad_mask = pad_sequences(seqs, pad_value=0.0)
    pad_mask = pad_mask.to(device)

    all_passed = True
    details: Dict[str, Any] = {}

    for m_tok in m_tokens_list:
        cross_bat = MasterWeightFlashGQA(
            embed_dim=d_model,
            num_heads_q=8,
            num_heads_kv=4,
            rope=None,
            is_cross_attention=True,
            context_dim=d_model,
        ).to(device)
        cross_kern = copy.deepcopy(cross_bat)

        ctx_img = torch.randn(2, m_tok, d_model, device=device) * 0.25
        ctx_bat = ctx_img[dual["query_to_img_idx"]].detach().clone().requires_grad_(True)
        ctx_kern = ctx_img.reshape(2 * m_tok, d_model).detach().clone().requires_grad_(True)

        x_bat = x_pad_base.detach().clone().requires_grad_(True)
        x_kern = x_packed_base.detach().clone().requires_grad_(True)

        cu_kv = build_image_kv_cu_seqlens(2, m_tok, device=device)
        y_bat = cross_bat(x_bat, context=ctx_bat, padding_mask=pad_mask, backend="pytorch_batched")
        y_bat_packed = y_bat[pad_mask]

        y_kern = cross_kern(
            x_kern,
            context=ctx_kern,
            cu_seqlens_q=dual["cu_seqlens_q_cross"],
            cu_seqlens_k=cu_kv,
            max_seqlen_q=dual["max_seqlen_q_cross"],
            max_seqlen_k=m_tok,
            backend="kernel",
        )
        fwd_s = _compare_tensors(y_kern, y_bat_packed, min_cos=0.995)

        grad_packed = torch.randn_like(y_bat_packed) * 0.1
        (y_bat_packed * grad_packed).sum().backward()
        (y_kern.float() * grad_packed.float()).sum().backward()

        dx_s = _compare_tensors(x_kern.grad, x_bat.grad[pad_mask], min_cos=0.990)
        dctx_bat_grouped = torch.zeros_like(ctx_img)
        dctx_bat_grouped.index_add_(0, dual["query_to_img_idx"], ctx_bat.grad)
        dctx_s = _compare_tensors(ctx_kern.grad, dctx_bat_grouped.reshape(-1, d_model), min_cos=0.990)
        dw_kv_s = _compare_tensors(cross_kern.attn.kv_proj.weight.grad, cross_bat.attn.kv_proj.weight.grad, min_cos=0.990)

        tag = f"M_{m_tok}"
        details[tag] = {"fwd": fwd_s, "bwd_dx": dx_s, "bwd_dctx": dctx_s, "bwd_dw_kv": dw_kv_s}
        all_passed &= fwd_s["passed"] and dx_s["passed"] and dctx_s["passed"] and dw_kv_s["passed"]

    details["suite"] = "ZeroCopyCrossAttn"
    details["passed"] = all_passed
    return details


def verify_e2e_hybrid_ris_cuda(device: torch.device, quick: bool = False) -> Dict[str, Any]:
    """Verify full HybridRIS E2E Forward & Backward parity (kernel vs pytorch_varlen/batched)."""
    torch.manual_seed(45)
    img_size = 256 if quick else 416
    q_lens = [5, 18, 31, 9, 25, 12]
    queries_per_img = [4, 2]
    dual = build_dual_cu_seqlens(q_lens, queries_per_img, device=device)

    vision = DummyVisionBackbone(out_channels=(256, 512, 1024, 2048), freeze_stages=3, freeze_bn=True)
    text_enc = HybridVarlenTextEncoder(
        vocab_size=256,
        d_model=512,
        embed_dim=1024,
        num_macro_blocks=2,
        delta_per_block=3,
        num_q_heads=8,
        num_kv_heads=4,
        hidden_dim=1536,
        chunk_size=64,
        conv_size=4,
        max_seq_len=128,
        backend="pytorch_varlen",
        freeze_token_embedding=True,
    )
    model_ref = HybridRIS(
        vision_backbone=vision,
        text_encoder=text_enc,
        fpn_dim=256,
        d_model=512,
        num_q_heads=8,
        num_kv_heads=4,
        decoder_hidden_dim=1536,
        con_dim=256,
        max_seq_len=128,
        use_c2_skip=True,
        backend="pytorch_varlen",
    ).to(device)
    model_kern = copy.deepcopy(model_ref)
    model_kern.set_backend("kernel")

    seqs = [torch.randint(1, 250, (l,), dtype=torch.int64, device=device) for l in q_lens]
    ids_packed, _, _ = pack_sequences(seqs)
    images_r = torch.randn(2, 3, img_size, img_size, device=device) * 0.2
    images_k = images_r.detach().clone()

    # 1. Master-Weight training Forward & Backward parity
    model_ref.train()
    model_kern.train()
    out_r = model_ref(
        images=images_r,
        input_ids_packed=ids_packed,
        cu_seqlens_self=dual["cu_seqlens_self"],
        cu_seqlens_q_cross=dual["cu_seqlens_q_cross"],
        query_to_img_idx=dual["query_to_img_idx"],
        max_seqlen_self=dual["max_seqlen_self"],
        max_seqlen_q_cross=dual["max_seqlen_q_cross"],
        queries_per_image=queries_per_img,
    )
    out_k = model_kern(
        images=images_k,
        input_ids_packed=ids_packed,
        cu_seqlens_self=dual["cu_seqlens_self"],
        cu_seqlens_q_cross=dual["cu_seqlens_q_cross"],
        query_to_img_idx=dual["query_to_img_idx"],
        max_seqlen_self=dual["max_seqlen_self"],
        max_seqlen_q_cross=dual["max_seqlen_q_cross"],
        queries_per_image=queries_per_img,
    )

    train_mask_s = _compare_tensors(out_k["mask_logits"], out_r["mask_logits"], min_cos=0.985)
    train_sent_s = _compare_tensors(out_k["t_sent"], out_r["t_sent"], min_cos=0.985)
    train_ground_s = _compare_tensors(out_k["t_grounded"], out_r["t_grounded"], min_cos=0.985)
    train_vis_con_s = _compare_tensors(out_k["vis_con_feat"], out_r["vis_con_feat"], min_cos=0.985)
    train_text_con_s = _compare_tensors(out_k["text_con_feat"], out_r["text_con_feat"], min_cos=0.985)

    w_mask = torch.randn_like(out_r["mask_logits"]) * 0.05
    w_sent = torch.randn_like(out_r["t_sent"]) * 0.05
    w_vcon = torch.randn_like(out_r["vis_con_feat"]) * 0.05
    w_tcon = torch.randn_like(out_r["text_con_feat"]) * 0.05

    loss_r = (
        (out_r["mask_logits"].float() * w_mask.float()).sum()
        + (out_r["t_sent"].float() * w_sent.float()).sum()
        + (out_r["vis_con_feat"].float() * w_vcon.float()).sum()
        + (out_r["text_con_feat"].float() * w_tcon.float()).sum()
    )
    loss_k = (
        (out_k["mask_logits"].float() * w_mask.float()).sum()
        + (out_k["t_sent"].float() * w_sent.float()).sum()
        + (out_k["vis_con_feat"].float() * w_vcon.float()).sum()
        + (out_k["text_con_feat"].float() * w_tcon.float()).sum()
    )
    loss_r.backward()
    loss_k.backward()

    missing_grad_names = [
        name for name, p in model_kern.named_parameters() if p.requires_grad and p.grad is None
    ]
    nonfinite_grad_names = [
        name
        for name, p in model_kern.named_parameters()
        if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all().item()
    ]
    all_grads_finite = len(missing_grad_names) == 0 and len(nonfinite_grad_names) == 0
    grad_head_s = _compare_tensors(
        model_kern.mask_head.mask_mlp[0].weight.grad,
        model_ref.mask_head.mask_mlp[0].weight.grad,
        min_cos=0.980,
    )

    # 2. Eval FP16 parity against pytorch_batched
    ids_pad, pad_mask = pad_sequences(seqs, pad_value=0)
    with torch.no_grad():
        model_ref.eval().half()
        model_kern.eval().half()
        model_ref.set_backend("pytorch_batched")
        out_bat = model_ref(
            images=images_r.half(),
            input_ids_padded=ids_pad,
            padding_mask=pad_mask,
            query_to_img_idx=dual["query_to_img_idx"],
        )
        out_k16 = model_kern(
            images=images_k.half(),
            input_ids_packed=ids_packed,
            cu_seqlens_self=dual["cu_seqlens_self"],
            cu_seqlens_q_cross=dual["cu_seqlens_q_cross"],
            query_to_img_idx=dual["query_to_img_idx"],
            max_seqlen_self=dual["max_seqlen_self"],
            max_seqlen_q_cross=dual["max_seqlen_q_cross"],
            queries_per_image=queries_per_img,
        )
    eval_mask_s = _compare_tensors(out_k16["mask_logits"], out_bat["mask_logits"], min_cos=0.995)

    passed = (
        train_mask_s["passed"]
        and train_sent_s["passed"]
        and train_ground_s["passed"]
        and train_vis_con_s["passed"]
        and train_text_con_s["passed"]
        and grad_head_s["passed"]
        and eval_mask_s["passed"]
        and all_grads_finite
    )
    return {
        "suite": "E2E_HybridRIS",
        "train_mask": train_mask_s,
        "train_t_sent": train_sent_s,
        "train_t_grounded": train_ground_s,
        "train_vis_con": train_vis_con_s,
        "train_text_con": train_text_con_s,
        "bwd_mask_mlp": grad_head_s,
        "eval_fp16_mask": eval_mask_s,
        "all_grads_finite": all_grads_finite,
        "missing_grad_names": missing_grad_names,
        "nonfinite_grad_names": nonfinite_grad_names,
        "passed": passed,
    }


def run_all_cuda_correctness(device: torch.device, quick: bool = False) -> List[Dict[str, Any]]:
    """Run all 4 CUDA kernel correctness verification suites."""
    return [
        verify_deltablock_cuda(device, quick=quick),
        verify_self_attn_cuda(device, quick=quick),
        verify_zero_copy_cross_attn_cuda(device, quick=quick),
        verify_e2e_hybrid_ris_cuda(device, quick=quick),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for kernel correctness tests")
def test_cuda_correctness_suite() -> None:
    """Pytest entry point validating CUDA kernels against PyTorch references on GPU."""
    dev = torch.device("cuda")
    results = run_all_cuda_correctness(dev, quick=True)
    for res in results:
        assert res["passed"], f"CUDA correctness failed for {res['suite']}: {res}"
