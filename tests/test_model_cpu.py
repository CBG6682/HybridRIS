"""CPU unit tests for HybridRIS, Zero-Copy equivalence, isolation, freeze policy, and BaselineCRIS."""

import copy

import pytest
import torch
import torch.nn as nn

from hybridris.models.baseline_cris import BaselineCRIS, _CRISClipTextWrapper
from hybridris.models.hybrid_ris import HybridRIS
from hybridris.models.text_encoder import CLIPTeacherTextEncoder, HybridVarlenTextEncoder
from hybridris.models.vision_backbone import DummyVisionBackbone
from hybridris.utils.packed_ops import build_dual_cu_seqlens, pack_sequences, pad_sequences


def _build_tiny_hybrid_ris(backend: str = "pytorch_varlen") -> HybridRIS:
    """Create a lightweight HybridRIS instance suitable for fast CPU equivalence tests."""
    vision = DummyVisionBackbone(
        out_channels=(32, 64, 128, 256),
        freeze_stages=3,
        freeze_bn=True,
    )
    text_enc = HybridVarlenTextEncoder(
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
        max_seq_len=64,
        backend=backend,
        freeze_token_embedding=False,
    )
    model = HybridRIS(
        vision_backbone=vision,
        text_encoder=text_enc,
        fpn_dim=64,
        d_model=128,
        num_q_heads=2,
        num_kv_heads=1,
        decoder_hidden_dim=256,
        con_dim=64,
        max_seq_len=64,
        use_c2_skip=True,
        backend=backend,
    )
    model.eval()
    return model


def _make_uneven_batch(batch_images: int = 2, img_size: int = 64):
    """Build synthetic uneven multi-query batch (B_img=2, N=5 queries)."""
    torch.manual_seed(7)
    images = torch.randn(batch_images, 3, img_size, img_size)
    seqs = [
        torch.tensor([1, 12, 18, 2], dtype=torch.int64),
        torch.tensor([1, 20, 25, 30, 35, 40, 2], dtype=torch.int64),
        torch.tensor([1, 50, 2], dtype=torch.int64),
        torch.tensor([1, 60, 61, 62, 63, 2], dtype=torch.int64),
        torch.tensor([1, 70, 71, 72, 2], dtype=torch.int64),
    ]
    queries_per_image = [2, 3]
    dual = build_dual_cu_seqlens([len(s) for s in seqs], queries_per_image)
    input_ids_packed, _, _ = pack_sequences(seqs)
    input_ids_padded, padding_mask = pad_sequences(seqs, pad_value=0)
    return {
        "images": images,
        "input_ids_packed": input_ids_packed,
        "cu_seqlens_self": dual["cu_seqlens_self"],
        "cu_seqlens_q_cross": dual["cu_seqlens_q_cross"],
        "query_to_img_idx": dual["query_to_img_idx"],
        "max_seqlen_self": dual["max_seqlen_self"],
        "max_seqlen_q_cross": dual["max_seqlen_q_cross"],
        "input_ids_padded": input_ids_padded,
        "padding_mask": padding_mask,
        "queries_per_image": queries_per_image,
    }


def test_hybrid_varlen_vs_batched_equivalence() -> None:
    """Verify Zero-Copy pytorch_varlen matches Naive pytorch_batched in Forward and Backward."""
    model_varlen = _build_tiny_hybrid_ris(backend="pytorch_varlen")
    model_batched = copy.deepcopy(model_varlen)
    model_batched.set_backend("pytorch_batched")

    batch = _make_uneven_batch(batch_images=2, img_size=64)
    img_v = batch["images"].clone().requires_grad_(True)
    img_b = batch["images"].clone().requires_grad_(True)

    out_v = model_varlen(
        images=img_v,
        input_ids_packed=batch["input_ids_packed"],
        cu_seqlens_self=batch["cu_seqlens_self"],
        cu_seqlens_q_cross=batch["cu_seqlens_q_cross"],
        query_to_img_idx=batch["query_to_img_idx"],
        max_seqlen_self=batch["max_seqlen_self"],
        max_seqlen_q_cross=batch["max_seqlen_q_cross"],
        queries_per_image=batch["queries_per_image"],
    )
    out_b = model_batched(
        images=img_b,
        input_ids_padded=batch["input_ids_padded"],
        padding_mask=batch["padding_mask"],
        query_to_img_idx=batch["query_to_img_idx"],
    )

    assert out_v["mask_logits"].shape == (5, 16, 16)
    for key in ("mask_logits", "t_sent", "t_grounded", "vis_con_feat", "text_con_feat"):
        assert torch.allclose(out_v[key], out_b[key], atol=1e-4, rtol=1e-4), f"Mismatch in {key}"

    loss_v = (
        out_v["mask_logits"].pow(2).mean()
        + out_v["t_sent"].pow(2).mean()
        + out_v["vis_con_feat"].pow(2).mean()
        + out_v["text_con_feat"].pow(2).mean()
    )
    loss_b = (
        out_b["mask_logits"].pow(2).mean()
        + out_b["t_sent"].pow(2).mean()
        + out_b["vis_con_feat"].pow(2).mean()
        + out_b["text_con_feat"].pow(2).mean()
    )
    loss_v.backward()
    loss_b.backward()

    assert torch.allclose(img_v.grad, img_b.grad, atol=1e-4, rtol=1e-4)
    for (name_v, p_v), (name_b, p_b) in zip(
        model_varlen.named_parameters(), model_batched.named_parameters()
    ):
        assert name_v == name_b
        if p_v.requires_grad:
            assert p_v.grad is not None and p_b.grad is not None, f"Missing grad on {name_v}"
            assert torch.allclose(p_v.grad, p_b.grad, atol=1e-4, rtol=1e-4), (
                f"Grad mismatch on {name_v}"
            )


def test_no_cross_query_leakage_same_image() -> None:
    """Perturbing query 1 on the same image must leave query 0 outputs strictly unchanged."""
    model = _build_tiny_hybrid_ris(backend="pytorch_varlen")
    torch.manual_seed(11)
    images = torch.randn(1, 3, 64, 64)

    seqs_a = [
        torch.tensor([1, 10, 15, 20, 2], dtype=torch.int64),
        torch.tensor([1, 30, 35, 2], dtype=torch.int64),
    ]
    seqs_b = [
        seqs_a[0].clone(),
        torch.tensor([1, 90, 91, 92, 93, 94, 95, 2], dtype=torch.int64),
    ]

    def _run(seqs):
        dual = build_dual_cu_seqlens([len(s) for s in seqs], [2])
        packed, _, _ = pack_sequences(seqs)
        return model(
            images=images,
            input_ids_packed=packed,
            cu_seqlens_self=dual["cu_seqlens_self"],
            cu_seqlens_q_cross=dual["cu_seqlens_q_cross"],
            query_to_img_idx=dual["query_to_img_idx"],
            max_seqlen_self=dual["max_seqlen_self"],
            max_seqlen_q_cross=dual["max_seqlen_q_cross"],
            queries_per_image=[2],
        )

    with torch.no_grad():
        out_a = _run(seqs_a)
        out_b = _run(seqs_b)

    for key in ("t_sent", "t_grounded", "mask_logits"):
        assert torch.allclose(out_a[key][0], out_b[key][0], atol=1e-5, rtol=1e-5), (
            f"Cross-query leakage detected in {key}"
        )


def test_backbone_freeze_and_param_groups() -> None:
    """Verify Stage 1-3 freeze, BN eval lock, and differential LR param groups."""
    model = _build_tiny_hybrid_ris(backend="pytorch_varlen")
    model.train()

    bb = model.vision_backbone
    for p in bb.stem.parameters():
        assert not p.requires_grad
    for stage in (bb.layer1, bb.layer2, bb.layer3):
        assert all(not p.requires_grad for p in stage.parameters())
    assert all(p.requires_grad for p in bb.layer4.parameters())

    for m in bb.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert not m.training

    groups = model.get_param_groups(backbone_lr=1e-5, head_lr=1e-4, weight_decay=0.01)
    grouped_params = [id(p) for g in groups for p in g["params"]]
    trainable_params = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_params) == len(trainable_params)
    assert set(grouped_params) == set(trainable_params)
    lrs = {g["lr"] for g in groups}
    assert lrs == {1e-5, 1e-4}


class _TransformerStub(nn.Module):
    """Transformer wrapper exposing open_clip-compatible forward(x, attn_mask=...) API."""

    def __init__(self, d_model: int, nhead: int) -> None:
        super().__init__()
        self.batch_first = True
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=1)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        return self.enc(x, mask=attn_mask)


class _TinyDummyCLIP(nn.Module):
    """Minimal CLIP text tower stub matching CLIPTeacherTextEncoder and _CRISClipTextWrapper."""

    def __init__(self, vocab_size: int = 256, d_model: int = 128, embed_dim: int = 256, n_ctx: int = 77):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_embedding = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        self.transformer = _TransformerStub(d_model=d_model, nhead=4)
        self.ln_final = nn.LayerNorm(d_model)
        self.text_projection = nn.Parameter(torch.randn(d_model, embed_dim) * 0.02)
        causal = torch.triu(torch.full((n_ctx, n_ctx), float("-inf")), diagonal=1)
        self.register_buffer("attn_mask", causal)


def test_teacher_slicing_and_baseline_cris_forward_backward() -> None:
    """Verify Teacher dynamic slicing and BaselineCRIS forward/backward shapes."""
    torch.manual_seed(3)
    clip_stub = _TinyDummyCLIP(vocab_size=256, d_model=128, embed_dim=256, n_ctx=77)
    teacher = CLIPTeacherTextEncoder(clip_stub)
    teacher.train()
    assert not teacher.training

    ids_pad = torch.zeros(2, 10, dtype=torch.int64)
    ids_pad[0, :4] = torch.tensor([1, 10, 20, 255])
    ids_pad[1, :6] = torch.tensor([1, 30, 40, 50, 60, 255])
    mask = ids_pad != 0
    t_out = teacher(ids_pad, padding_mask=mask)
    assert t_out["h_padded"].shape == (2, 10, 128)
    assert t_out["h_packed"].shape == (10, 128)
    assert t_out["t_sent"].shape == (2, 256)

    vision = DummyVisionBackbone(out_channels=(32, 64, 128, 256), freeze_stages=3, freeze_bn=True)
    text_wrap = _CRISClipTextWrapper(clip_stub, freeze=False)
    cris = BaselineCRIS(
        vision_backbone=vision,
        text_encoder=text_wrap,
        d_model=128,
        embed_dim=256,
        nhead=4,
        num_decoder_layers=2,
        proj_dim=64,
        con_dim=64,
    )

    images = torch.randn(2, 3, 64, 64, requires_grad=True)
    clip77 = torch.zeros(3, 77, dtype=torch.int64)
    clip77[0, :4] = torch.tensor([1, 10, 20, 255])
    clip77[1, :5] = torch.tensor([1, 30, 40, 50, 255])
    clip77[2, :3] = torch.tensor([1, 60, 255])
    q2i = torch.tensor([0, 0, 1], dtype=torch.int64)

    out = cris(images=images, input_ids_clip77=clip77, query_to_img_idx=q2i)
    assert out["mask_logits"].shape == (3, 16, 16)
    assert out["vis_con_feat"].shape == (3, 64, 16, 16)
    assert out["text_con_feat"].shape == (3, 64)

    loss = out["mask_logits"].sum() + out["vis_con_feat"].sum() + out["text_con_feat"].sum()
    loss.backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()


def test_clip_transformer_layout_detection() -> None:
    """Verify CLIPTeacherTextEncoder and _CRISClipTextWrapper handle OpenCLIP & OpenAI layouts."""
    import torch.nn.functional as F

    class _OpenCLIPAttnStub(nn.Module):
        def __init__(self, d_model: int, nhead: int) -> None:
            super().__init__()
            self.nhead = nhead
            self.qkv = nn.Linear(d_model, d_model * 3, bias=False)

        def forward(self, q_x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            b, l, d = q_x.shape
            h = self.nhead
            q, k, v = self.qkv(q_x).view(b, l, 3, h, d // h).permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return out.transpose(1, 2).reshape(b, l, d)

    class _OpenCLIPResBlockStub(nn.Module):
        def __init__(self, d_model: int, nhead: int) -> None:
            super().__init__()
            self.attn = _OpenCLIPAttnStub(d_model, nhead)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            return x + self.attn(x, attn_mask=attn_mask)

    class _OpenCLIPTransformerStub(nn.Module):
        # Intentionally omit `batch_first` attribute to mimic modern open_clip.Transformer.
        def __init__(self, d_model: int, nhead: int) -> None:
            super().__init__()
            self.resblocks = nn.ModuleList([_OpenCLIPResBlockStub(d_model, nhead)])

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            for blk in self.resblocks:
                x = blk(x, attn_mask=attn_mask)
            return x

    clip_openclip = _TinyDummyCLIP(vocab_size=256, d_model=64, embed_dim=64, n_ctx=32)
    clip_openclip.transformer = _OpenCLIPTransformerStub(d_model=64, nhead=4)

    teacher = CLIPTeacherTextEncoder(clip_openclip)
    wrapper = _CRISClipTextWrapper(clip_openclip, freeze=True)

    # Batch size != seq_len (4 != 11) catches wrong LND/NLD permute immediately.
    ids = torch.zeros(4, 11, dtype=torch.int64)
    ids[:, 0] = 1
    ids[:, -1] = 255
    mask = ids != 0
    t_out = teacher(ids, padding_mask=mask)
    w_feat, s_feat = wrapper(ids)
    assert t_out["h_padded"].shape == (4, 11, 64)
    assert w_feat.shape == (4, 11, 64)
    assert s_feat.shape == (4, 64)

    # Verify legacy LND nn.TransformerEncoder(batch_first=False) without .batch_first also works.
    lnd_enc = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=False),
        num_layers=1,
    )
    clip_legacy = _TinyDummyCLIP(vocab_size=256, d_model=64, embed_dim=64, n_ctx=32)
    clip_legacy.transformer = lnd_enc
    teacher_legacy = CLIPTeacherTextEncoder(clip_legacy)
    t_leg = teacher_legacy(ids, padding_mask=mask)
    assert t_leg["h_padded"].shape == (4, 11, 64)

    # Verify legacy OpenAI CLIP Transformer (no .batch_first, resblocks[0].attn is nn.MultiheadAttention LND).
    class _OpenAIRecBlockStub(nn.Module):
        def __init__(self, d_model: int, nhead: int) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=False)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            out, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
            return x + out

    class _OpenAITransformerStub(nn.Module):
        def __init__(self, d_model: int, nhead: int) -> None:
            super().__init__()
            self.resblocks = nn.ModuleList([_OpenAIRecBlockStub(d_model, nhead)])

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
            for blk in self.resblocks:
                x = blk(x, attn_mask=attn_mask)
            return x

    clip_openai = _TinyDummyCLIP(vocab_size=256, d_model=64, embed_dim=64, n_ctx=32)
    clip_openai.transformer = _OpenAITransformerStub(d_model=64, nhead=4)
    teacher_openai = CLIPTeacherTextEncoder(clip_openai)
    wrapper_openai = _CRISClipTextWrapper(clip_openai, freeze=True)
    t_oai = teacher_openai(ids, padding_mask=mask)
    w_oai, s_oai = wrapper_openai(ids)
    assert t_oai["h_padded"].shape == (4, 11, 64)
    assert w_oai.shape == (4, 11, 64)
    assert s_oai.shape == (4, 64)


def test_full_unfreeze_bn_locked_and_3tier_param_groups() -> None:
    """Verify freeze_stages=-1 full unfreeze, BN eval lock, grad checkpointing, and 3-tier param groups."""
    vision = DummyVisionBackbone(
        out_channels=(32, 64, 128, 256),
        freeze_stages=-1,
        freeze_bn=True,
        grad_checkpointing=True,
    )
    text_enc = HybridVarlenTextEncoder(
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
        max_seq_len=64,
        backend="pytorch_varlen",
        freeze_token_embedding=False,
    )
    model = HybridRIS(
        vision_backbone=vision,
        text_encoder=text_enc,
        fpn_dim=64,
        d_model=128,
        num_q_heads=2,
        num_kv_heads=1,
        decoder_hidden_dim=256,
        con_dim=64,
        max_seq_len=64,
        use_c2_skip=True,
        backend="pytorch_varlen",
    )
    model.train()

    bb = model.vision_backbone
    assert all(p.requires_grad for p in bb.parameters())
    assert all(p.requires_grad for p in model.text_encoder.parameters())
    for m in bb.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert not m.training

    groups = model.get_param_groups(
        backbone_lr=5e-6,
        head_lr=2e-5,
        weight_decay=0.01,
        vision_early_lr=2e-6,
        text_lr=5e-6,
        token_embed_lr=2e-6,
    )
    grouped_params = [id(p) for g in groups for p in g["params"]]
    trainable_params = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_params) == len(trainable_params)
    assert set(grouped_params) == set(trainable_params)
    lrs = {g["lr"] for g in groups}
    assert lrs == {2e-6, 5e-6, 2e-5}
    assert groups[-1]["lr"] == 2e-5

    # Verify forward + backward works cleanly with grad_checkpointing=True.
    batch = _make_uneven_batch(batch_images=2, img_size=64)
    out = model(
        images=batch["images"],
        input_ids_packed=batch["input_ids_packed"],
        cu_seqlens_self=batch["cu_seqlens_self"],
        cu_seqlens_q_cross=batch["cu_seqlens_q_cross"],
        query_to_img_idx=batch["query_to_img_idx"],
        max_seqlen_self=batch["max_seqlen_self"],
        max_seqlen_q_cross=batch["max_seqlen_q_cross"],
        queries_per_image=batch["queries_per_image"],
    )
    out["mask_logits"].sum().backward()
    assert bb.stem[0].weight.grad is not None and torch.isfinite(bb.stem[0].weight.grad).all()
    assert bb.layer1[0].weight.grad is not None and torch.isfinite(bb.layer1[0].weight.grad).all()
    assert bb.layer4[0].weight.grad is not None and torch.isfinite(bb.layer4[0].weight.grad).all()
    assert model.text_encoder.token_embedding.weight.grad is not None
