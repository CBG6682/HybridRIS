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

# 2b. Stage 3: Light Full-Unfreeze Calibration Fine-Tuning (loads stage2/last.pt)
python scripts/train_seg.py --config configs/stage3_finetune.yaml

# 3. Evaluation (original image resolution after un-letterbox; pass --stage-prefix stage3 for Stage 3)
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

## Experimental Results & Visual Assets (`assets/`)

All benchmarks below were executed on **NVIDIA Tesla T4 (`15360 MiB`)** with `PyTorch 2.11 + CUDA 13.0` (`sm_75`) from [`demo.ipynb`](demo.ipynb) and exported into [`assets/`](assets/README.md).

### 1. Referring Image Segmentation Accuracy (`scripts/eval.py`, FP16)

| Dataset | Split | oIoU | mIoU | Pr@0.5 | Pr@0.7 | Pr@0.9 | N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RefCOCO | `val` | **68.12** | **69.26** | 79.68 | 65.41 | 19.86 | 10,834 |
| RefCOCO | `testA` | **73.47** | **73.59** | 85.68 | 73.15 | 22.91 | 5,657 |
| RefCOCO | `testB` | **60.75** | **62.66** | 70.07 | 53.31 | 17.13 | 5,095 |
| RefCOCO+ | `val` | **58.04** | **60.86** | 68.90 | 55.82 | 16.99 | 10,758 |
| RefCOCO+ | `testA` | **65.31** | **67.83** | 78.52 | 66.17 | 20.10 | 5,726 |
| RefCOCO+ | `testB` | **46.81** | **49.92** | 54.59 | 39.19 | 11.80 | 4,889 |
| RefCOCOg | `val` | **59.34** | **60.20** | 67.38 | 52.10 | 15.97 | 4,896 |
| RefCOCOg | `test` | **60.24** | **60.83** | 68.96 | 53.78 | 16.13 | 9,602 |

### 2. Zero-Copy Multi-Query T4 Latency, Throughput & Memory (`scripts/bench_perf.py`)

| Model | N=1 P50 / QPS / ActVRAM | N=8 P50 / QPS / ActVRAM | N=32 P50 / QPS / ActVRAM | Peak VRAM (N=32) |
| --- | --- | --- | --- | ---: |
| `baseline_cris` | 23.09 ms / 43.3 / 52.72 MB | 64.34 ms / 124.3 / 241.27 MB | 243.35 ms / 131.5 / 925.91 MB | 2,460.62 MB |
| `hybrid_pytorch_batched` | 78.51 ms / 12.7 / 53.76 MB | 80.21 ms / 99.7 / 189.46 MB | 117.11 ms / 273.2 / 700.00 MB | 2,191.59 MB |
| **`hybrid_kernel` (Ours)** | **21.00 ms / 47.6 / 54.31 MB** | **20.40 ms / 392.2 / 54.32 MB** | **21.73 ms / 1472.8 / 54.35 MB** | **1,545.93 MB** |

At `N=32` queries on a single image, `hybrid_kernel` achieves **11.20x speedup** (`1472.8` vs `131.5` QPS) and **17.0x lower activation VRAM** (`54.35 MB` vs `925.91 MB`) compared to `baseline_cris`, with near-constant P50 latency (`21.00 -> 21.73 ms`) and activation memory (`54.31 -> 54.35 MB`). Module breakdown at `N=32`: `vision_backbone` `7.844 ms`, `shared_fpn` `2.634 ms`, `hybrid_text_encoder` `6.336 ms`, `cross_modal_decoder` `4.990 ms`, `dynamic_mask_head` `0.693 ms`.

![NVIDIA T4 Benchmark](assets/t4_benchmark.png)

### 3. Training Dynamics & Language Grounding Analysis (`scripts/bench_grounding.py`)

- **Stage 1 Distillation (10 epochs, 568,908 phrases):** Best validation MSE+Cos loss reached `0.0699` with `0.9836` EOS cosine similarity to CLIP ViT-B/16 while running **3.68x faster** (`9,088.6` vs `2,470.9` QPS standalone).
- **Stage 2 RIS Training (15 epochs, 24,407 RefCOCO/+/g train images):** Training loss dropped `0.8137 -> 0.1880`, reaching best validation `oIoU = 68.12` (`68.1154`) at Epoch 12.

| Dataset | Language Backbone | Sel@1 | MRR | Short | Long | CLIP CosSim | Standalone QPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | `clip_original` | 54.71 | 0.742 | 55.02 | 48.28 | 1.000 | 2,470.9 |
| `refcoco/val` | `hybrid_stage1` | 55.27 | 0.745 | 55.54 | 49.90 | 0.989 | 9,088.6 |
| `refcoco/val` | **`hybrid_stage2`** | **59.19** | **0.770** | **59.48** | **53.33** | 0.748 | **10,240.5** |
| `refcoco+/val` | `clip_original` | 59.38 | 0.771 | 60.03 | 45.47 | 1.000 | 2,470.9 |
| `refcoco+/val` | `hybrid_stage1` | 59.50 | 0.771 | 60.08 | 46.98 | 0.985 | 9,088.6 |
| `refcoco+/val` | **`hybrid_stage2`** | **64.69** | **0.802** | **65.32** | **51.08** | 0.767 | **10,240.5** |
| `refcocog/val` | `clip_original` | 63.36 | 0.798 | 64.50 | 62.35 | 1.000 | 2,470.9 |
| `refcocog/val` | `hybrid_stage1` | 63.97 | 0.801 | 65.47 | 62.63 | 0.980 | 9,088.6 |
| `refcocog/val` | **`hybrid_stage2`** | **67.75** | **0.825** | **67.77** | **67.73** | 0.764 | **10,240.5** |

| Dataset | oIoU | mIoU | PointAcc | InstSel@1 | Cond-mIoU@0.5 | Cond-Pr@0.7\|hit | Cond-Pr@0.9\|hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | 68.12 | 69.26 | 88.29 | 90.54 | 81.15 | 82.09 | 24.93 |
| `refcoco+/val` | 58.04 | 60.86 | 78.00 | 80.84 | 80.79 | 81.02 | 24.66 |
| `refcocog/val` | 59.34 | 60.20 | 79.82 | 81.53 | 79.83 | 77.30 | 23.70 |

![Training Curves](assets/training_curves.png)
![Language Grounding Ablation](assets/grounding_ablation.png)

### 4. Qualitative Predictions, Kernel Parity & Smoke Verification

![Qualitative Multi-Query Predictions](assets/qualitative_demo.png)
![CUDA Kernel vs PyTorch Parity](assets/correctness_parity.png)
![Smoke Test Predictions](assets/smoke_predictions.png)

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
