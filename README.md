# HybridRIS

**Hardware-Aware Hybrid Referring Image Segmentation (`SM75` / NVIDIA Tesla T4)** combining **CLIP-RN50**, a **3:1 Hybrid Varlen Gated DeltaNet + Causal RoPE FlashAttention Text Encoder**, and a **Zero-Copy Dual-`cu_seqlens` Cross-Modal Decoder**.

---

## Architecture Overview

`HybridRIS` eliminates sequence padding (`<PAD>` compute waste) and $N$-way image feature duplication by representing variable-length referring expressions as **1D packed `THD` tensors** and orchestrating attention with **Dual `cu_seqlens`**:

1. **Vision Backbone (`CLIP-RN50`):** Extracts multi-scale features `C2` (`1/4`), `C3` (`1/8`), `C4` (`1/16`), and `C5` (`1/32`). Stage 1–3 and all `BatchNorm2d` running statistics remain frozen during Stage 2 fine-tuning while `Stage 4 (C5)` adapts at `1e-5` LR.
2. **Hybrid Varlen Text Encoder (`8` layers, `3:1` ratio):** Two macro-blocks of `3 × DeltaBlock (GDN-2)` + `1 × VarlenAttentionBlock (is_causal=True, RoPE)` with `d_model=512`, `H_q=8`, `H_kv=4` (GQA 2:1), `hidden_dim=1536`, `RMSNorm`, and `sent_proj (512 -> 1024)`. Uses `cu_seqlens_self` to isolate every sentence.
3. **Shared Visual FPN Pixel Decoder (Zero-Copy):** Top-down fusion `C5 -> C4 -> C3 -> (H/4, W/4)` with `C2` lateral skip and normalized 2D `CoordConv (x, y)`, producing a single shared `F_vis (B_img, 256, 104, 104)` without query duplication.
4. **3-Stage Zero-Copy Cross-Modal Decoder (`C5 -> C4 -> C3`):**
   - **Multi-Query 1-Key Varlen Cross-Attention:** Groups all queries belonging to the same image via `cu_seqlens_q_cross` against single-copy image KV tokens (`cu_seqlens_kv`) enriched with 2D sinusoidal positional embeddings.
   - **Intra-Sentence Varlen Self-Attention:** Switches back to `cu_seqlens_self` (`is_causal=False, RoPE`) to aggregate visual grounding into `[EOS]` + residual softmax pooling with zero cross-query leakage.
   - **SwiGLU FFN** (`hidden_dim=1536`).
5. **Dynamic Mask Head (Mask2Former-style) & Contrastive Alignment:** Generates per-query dynamic dot-product mask kernels over shared `F_vis` and computes Zero-Copy **Binary Text-Pixel Contrastive Loss** (avoiding paraphrase negative conflicts).
6. **Master-Weight FP16 Kernel Wrapper:** Maintains FP32 master weights during training (`AdamW + GradScaler`) and casts to FP16 at the CUDA kernel boundary (`apply_deltablock(..., output_conv_state=False)`, `varlen_gqa_attention`, `varlen_cross_gqa_attention`), while supporting pure FP16 evaluation.

---

## Project Structure

```text
HybridRIS/
├── third_party/
│   ├── cutlass/                   # Single shared NVIDIA CUTLASS submodule
│   ├── Varlen-Gated-DeltaNet/     # deltanet_v2 CUDA kernels & wheels/
│   └── Varlen-Attention/          # varlen_transformer CUDA kernels & wheels/
├── configs/
│   ├── stage1_distill.yaml
│   ├── stage2_train.yaml
│   ├── smoke_test.yaml
│   └── benchmark.yaml
├── hybridris/
│   ├── models/                    # HybridRIS, BaselineCRIS, encoders, FPN, decoder, mask head
│   ├── data/                      # HF downloaders, RefCOCO/+/g, COCO captions, Dual cu_seqlens collators
│   ├── losses/                    # DistillLoss, BCE + Dice + Binary Text-Pixel Contrastive
│   ├── engine/                    # Stage1DistillTrainer, Stage2SegTrainer, Evaluator, HFCheckpointManager
│   └── utils/                     # packed_ops, config, seed, logging
├── scripts/
│   ├── setup_wheels.py
│   ├── prepare_data.py
│   ├── run_smoke_test.py
│   ├── train_distill.py
│   ├── train_seg.py
│   ├── eval.py
│   ├── bench_correctness.py
│   ├── bench_perf.py
│   ├── bench_grounding.py
│   └── generate_assets.py
├── assets/                        # Publication figures & qualitative results
│   └── README.md
├── tests/
│   ├── test_packed_ops_cpu.py
│   ├── test_metrics_losses_cpu.py
│   ├── test_model_cpu.py
│   └── test_cuda_correctness.py
├── demo.ipynb                     # All-in-one Kaggle / Google Colab notebook
├── setup.py
├── pyproject.toml
├── requirements.txt
└── LICENSE                        # Apache-2.0
```

---

## Installation

### 1. Clone with the Shared CUTLASS Submodule

```bash
git clone --recursive https://github.com/CBG6682/HybridRIS.git
cd HybridRIS
# Or if already cloned without --recursive:
git submodule update --init --depth 1 third_party/cutlass
```

### 2. Install `hybridris` and CUDA Extensions

```bash
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Both vendored CUDA packages (`third_party/Varlen-Gated-DeltaNet` and `third_party/Varlen-Attention`) share the single `third_party/cutlass` checkout via `../cutlass/include` (or `CUTLASS_PATH`):

```bash
export CUTLASS_PATH="$(pwd)/third_party/cutlass"

# Build & install Varlen-Gated-DeltaNet (deltanet_v2)
(cd third_party/Varlen-Gated-DeltaNet && FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w wheels . && pip install --force-reinstall --no-deps wheels/*.whl)

# Build & install Varlen-Attention (varlen_transformer)
(cd third_party/Varlen-Attention && FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w wheels . && pip install --force-reinstall --no-deps wheels/*.whl)
```

---

## Quick Start (Kaggle / Google Colab via `demo.ipynb`)

Upload [`demo.ipynb`](demo.ipynb) to **Kaggle** (with `HF_TOKEN` stored in **Kaggle Secrets**) or **Google Colab** (with `HF_TOKEN` in **Colab Secrets**), enable GPU (`T4`), and run all cells:

1. **Cell 0:** Automatically clones/pulls `CBG6682/HybridRIS`, installs dependencies, and loads `HF_TOKEN` from Secrets.
2. **Section 1 (Wheels):** Checks HuggingFace `CBG6682/HybridRIS` (`wheels/py_torch_cu_sm/`) for matching prebuilt wheels; runs a live GPU smoke test, or recompiles with the single shared `third_party/cutlass` and uploads the fresh wheels.
3. **Section 2 (Datasets):** Downloads `jxu124/refcoco`, `jxu124/refcocoplus`, `jxu124/refcocog`, and selectively extracts only the required COCO `train2014` images + `captions_train2014.json` from `GAIA-URJC/COCO_2014` into `/tmp/hybridris_data` (Kaggle) or `/content/hybridris_data` (Colab), excluding all val/test `image_id`s from training sets.
4. **Section 3 (Correctness):** Runs `pytest` CPU tests and `scripts/bench_correctness.py` (PyTorch Reference vs CUDA kernels on Forward & Backward).
5. **Section 4 (Smoke Train & Auto-Resume Test):** Trains 2 smoke epochs, pushes `best.pt` & `last.pt` to `CBG6682/HybridRIS`, deletes local checkpoints to simulate session interruption, resumes `epoch 3` automatically from HuggingFace, and visualizes predicted masks.
6. **Section 5 (Full Training & Benchmark):** Trains Stage 1 & Stage 2 (`RESUME_FROM_LAST=1` by default for hands-free Kaggle *Save Version*), evaluates `oIoU / mIoU / Pr@0.5 / Pr@0.7 / Pr@0.9`, and benchmarks latency (`P50/P95`), throughput (`Queries/sec`), module breakdown, and `Peak VRAM`.
7. **Section 6 (Language Grounding Ablation & `assets/` Figures):** Separates language-backbone object selection (`Sel@1`, `PointAcc`, `InstSel@1`) from conditional mask quality (`Cond-mIoU@0.5`) and exports figures to `assets/`.

---

## CLI Usage

```bash
# 1. Stage 1: Text Encoder Knowledge Distillation
python scripts/train_distill.py --config configs/stage1_distill.yaml

# 2. Stage 2: End-to-End Unified RIS Training (resumes last.pt from HF by default)
python scripts/train_seg.py --config configs/stage2_train.yaml

# 3. Evaluation (original image resolution after un-letterbox)
python scripts/eval.py --config configs/benchmark.yaml --stage-prefix stage2 --fp16

# 4. CUDA Kernel vs PyTorch Correctness Check
python scripts/bench_correctness.py

# 5. Latency (P50/P95), Throughput & Peak VRAM Benchmark across N in {1,4,8,16,32}
python scripts/bench_perf.py --config configs/benchmark.yaml --run-ncu

# 6. Language-Backbone Object Selection vs Conditional Mask Quality Benchmark
python scripts/bench_grounding.py --config configs/benchmark.yaml

# 7. Generate publication figures into outputs/assets/ & assets/
python scripts/generate_assets.py --config configs/benchmark.yaml --upload-to-hf
```

---

## Visual Results & Evaluation Assets (`assets/`)

After running training and benchmarks via `demo.ipynb` (Section 6) or `scripts/generate_assets.py`, the following figures are written to `assets/`:

- `assets/training_curves.png` — Stage 1 distillation loss / cosine similarity and Stage 2 segmentation loss + validation `oIoU` / `mIoU` curves.
- `assets/t4_benchmark.png` — E2E latency `P50`, throughput `QPS`, `Peak VRAM`, and `hybrid_kernel` per-module latency breakdown across query counts `N in {1, 4, 8, 16, 32}`.
- `assets/grounding_ablation.png` — Isolated language-backbone `Sel@1` (`CLIP Original` vs `Hybrid Stage 1` vs `Hybrid Stage 2` on identical frozen visual crops), E2E `InstSel@1` vs `Cond-mIoU@0.5`, and standalone text encoder throughput.
- `assets/qualitative_demo.png` — Multi-query Zero-Copy predictions on multi-object validation images with ground-truth contours and IoU overlays.
- `assets/correctness_parity.png` — CUDA kernel vs PyTorch numerical parity (`Cosine Similarity` & `Max Abs Error`).

---

## Running Tests

```bash
# CPU unit tests (Dual cu_seqlens, Zero-Copy equivalence, isolation, losses, metrics, resume)
pytest tests/test_packed_ops_cpu.py tests/test_model_cpu.py tests/test_metrics_losses_cpu.py

# GPU CUDA kernel correctness tests (requires CUDA GPU)
pytest tests/test_cuda_correctness.py
```

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.
