<h1 align="center">
  <img src="Assets/title.svg" alt="HybridRIS" width="720">
</h1>

<p align="center"><em>Hardware-aware hybrid referring image segmentation with packed varlen Gated DeltaNet, RoPE FlashAttention, and zero-copy dual-cu_seqlens cross-modal decoding.</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/HybridRIS?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/HybridRIS?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/HybridRIS?style=flat&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/HybridRIS?style=flat&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/C%2B%2B-00599C.svg?style=flat&logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E.svg?style=flat&logo=huggingface&logoColor=white" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **68.12** | **11.20x** | **17.0x** | **21.73 ms** |
|:---:|:---:|:---:|:---:|
| RefCOCO val oIoU (FP16) | Throughput speedup at N=32 | Lower activation VRAM (N=32) | P50 latency at N=32 |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Architecture](#architecture)
- [Results](#results)
- [Limitations](#limitations)
- [Future directions](#future-directions)
- [Quick start](#quick-start)
- [License](#license)

</details>

---

## Overview

`HybridRIS` is a hardware-aware Referring Image Segmentation (RIS) model built for `sm_75` (`NVIDIA Tesla T4`, 16 GB VRAM). It removes `<PAD>` sequence compute waste and N-way visual feature duplication by packing variable-length referring expressions into 1D `THD` tensors and routing attention with dual `cu_seqlens` indices. Prebuilt wheels, Stage 1, Stage 2, and Stage 3 checkpoints, and filtered dataset caches are hosted on Hugging Face (`CBG6682/HybridRIS`).

---

## Architecture

```mermaid
flowchart LR
  Img["Image (416x416)"] --> Vis["CLIP-RN50 Backbone"]
  Vis --> FPN["Shared FPN + CoordConv"]
  Txt["Packed Queries (THD)"] --> Enc["3:1 DeltaNet + RoPE Attn"]
  Vis --> Dec["3-Stage Cross-Modal Decoder"]
  Enc --> Dec
  FPN --> Head["Dynamic Mask Head"]
  Dec --> Head
  Head --> Out["Masks (104x104)"]
```

- **Vision backbone (`CLIP-RN50`):** Extracts multi-scale features `C2` (`1/4`), `C3` (`1/8`), `C4` (`1/16`), and `C5` (`1/32`). Stages 1–3 and all `BatchNorm2d` running statistics stay frozen during Stage 2 while Stage 4 adapts at `1e-5` LR.
- **Hybrid varlen text encoder (`8` layers, `3:1`):** Stacks two blocks of `3 x DeltaBlock (GDN-2)` plus `1 x VarlenAttentionBlock` (`is_causal=True`, RoPE) with `d_model=512`, `H_q=8`, `H_kv=4` (GQA 2:1), `hidden_dim=1536`, `RMSNorm`, and `sent_proj (512 -> 1024)` isolated via `cu_seqlens_self`.
- **Shared visual FPN (zero-copy):** Fuses `C5 -> C4 -> C3 -> (H/4, W/4)` with a `C2` lateral skip and 2D `CoordConv (x, y)` into one shared `F_vis (B_img, 256, 104, 104)` without duplicating image tensors per query.
- **Cross-modal decoder (`C5 -> C4 -> C3`):** Alternates multi-query 1-key varlen cross-attention (`cu_seqlens_q_cross` against single-copy `cu_seqlens_kv` image tokens with 2D sinusoidal embeddings), non-causal intra-sentence self-attention (`cu_seqlens_self`, RoPE), and a SwiGLU FFN (`hidden_dim=1536`).
- **Dynamic mask head and FP16 boundary:** Generates per-query dynamic dot-product mask kernels over shared `F_vis` with binary text-pixel contrastive loss, keeping FP32 master weights (`AdamW + GradScaler`) during training and casting to FP16 at the custom CUDA kernel boundary (`deltanet_v2`, `varlen_transformer`).

---

## Results

All reported numbers were measured from Stage 2 and Stage 3 checkpoints on `NVIDIA Tesla T4 (15360 MiB)` with `PyTorch 2.11 + CUDA 13.0` (`sm_75`) via [`demo.ipynb`](demo.ipynb). Figures live in [`Assets/`](Assets/readme.md).

### Segmentation accuracy

Evaluated with `scripts/eval.py --fp16` at original image resolution after un-letterboxing.

**Stage 2 (`stage2/best.pt`):**

| Dataset | Split | oIoU (%) ↑ | mIoU (%) ↑ | Pr@0.5 (%) ↑ | Pr@0.7 (%) ↑ | Pr@0.9 (%) ↑ | N |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| RefCOCO | `val` | 68.12 | 69.26 | 79.68 | 65.41 | 19.86 | 10,834 |
| RefCOCO | `testA` | **73.47** | **73.59** | **85.68** | **73.15** | **22.91** | 5,657 |
| RefCOCO | `testB` | 60.75 | 62.66 | 70.07 | 53.31 | 17.13 | 5,095 |
| RefCOCO+ | `val` | 58.04 | 60.86 | 68.90 | 55.82 | 16.99 | 10,758 |
| RefCOCO+ | `testA` | 65.31 | 67.83 | 78.52 | 66.17 | 20.10 | 5,726 |
| RefCOCO+ | `testB` | 46.81 | 49.92 | 54.59 | 39.19 | 11.80 | 4,889 |
| RefCOCOg | `val` | 59.34 | 60.20 | 67.38 | 52.10 | 15.97 | 4,896 |
| RefCOCOg | `test` | 60.24 | 60.83 | 68.96 | 53.78 | 16.13 | 9,602 |

**Stage 3 calibration (`stage3/best.pt`, with Δ vs Stage 2):**

| Dataset | Split | oIoU (%) ↑ | mIoU (%) ↑ | Pr@0.5 (%) ↑ | Pr@0.7 (%) ↑ | Pr@0.9 (%) ↑ | N |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| RefCOCO | `val` | 68.11 (`-0.01`) | 69.35 (`+0.09`) | 79.88 (`+0.20`) | 65.89 (`+0.48`) | 19.68 (`-0.18`) | 10,834 |
| RefCOCO | `testA` | **73.68** (`+0.21`) | **73.83** (`+0.24`) | **85.86** (`+0.18`) | **73.70** (`+0.55`) | **22.77** (`-0.14`) | 5,657 |
| RefCOCO | `testB` | 60.75 (`0.00`) | 62.65 (`-0.01`) | 70.11 (`+0.04`) | 53.39 (`+0.08`) | 17.33 (`+0.20`) | 5,095 |
| RefCOCO+ | `val` | 58.14 (`+0.10`) | 60.89 (`+0.03`) | 68.93 (`+0.03`) | 56.01 (`+0.19`) | 17.11 (`+0.12`) | 10,758 |
| RefCOCO+ | `testA` | 65.44 (`+0.13`) | 67.93 (`+0.10`) | 78.29 (`-0.23`) | 66.40 (`+0.23`) | 20.47 (`+0.37`) | 5,726 |
| RefCOCO+ | `testB` | 46.90 (`+0.09`) | 49.92 (`0.00`) | 55.02 (`+0.43`) | 39.58 (`+0.39`) | 12.17 (`+0.37`) | 4,889 |
| RefCOCOg | `val` | 59.26 (`-0.08`) | 60.15 (`-0.05`) | 67.65 (`+0.27`) | 52.47 (`+0.37`) | 16.36 (`+0.39`) | 4,896 |
| RefCOCOg | `test` | 60.15 (`-0.09`) | 60.71 (`-0.12`) | 68.78 (`-0.18`) | 53.76 (`-0.02`) | 16.13 (`0.00`) | 9,602 |

### Latency, throughput, and memory

Measured with `scripts/bench_perf.py --query-counts 1 4 8 16 32` comparing `hybrid_kernel` (ours) against the `baseline_cris` and `hybrid_pytorch_batched` baselines across query counts `N` per image.

| Model | N | P50 (ms) ↓ | P95 (ms) ↓ | QPS ↑ | Peak VRAM (MB) ↓ | ActVRAM (MB) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_cris` | 1 | 23.087 | 24.456 | 43.3 | 1,587.43 | 52.72 |
| `baseline_cris` | 4 | 38.119 | 39.634 | 104.9 | 1,677.27 | 142.56 |
| `baseline_cris` | 8 | 64.335 | 65.357 | 124.3 | 1,775.98 | 241.27 |
| `baseline_cris` | 16 | 125.520 | 129.029 | 127.5 | 2,010.13 | 475.42 |
| `baseline_cris` | 32 | 243.346 | 248.192 | 131.5 | 2,460.62 | 925.91 |
| `hybrid_pytorch_batched` | 1 | 78.512 | 81.214 | 12.7 | **1,545.34** | 53.76 |
| `hybrid_pytorch_batched` | 4 | 77.524 | 79.565 | 51.6 | 1,595.29 | 103.71 |
| `hybrid_pytorch_batched` | 8 | 80.208 | 82.850 | 99.7 | 1,681.04 | 189.46 |
| `hybrid_pytorch_batched` | 16 | 85.768 | 88.333 | 186.5 | 1,849.88 | 358.30 |
| `hybrid_pytorch_batched` | 32 | 117.112 | 119.529 | 273.2 | 2,191.59 | 700.00 |
| `hybrid_kernel` (ours) | 1 | **21.000** | **22.978** | **47.6** | 1,545.90 | 54.31 |
| `hybrid_kernel` (ours) | 4 | **20.328** | **21.314** | **196.8** | **1,545.90** | **54.32** |
| `hybrid_kernel` (ours) | 8 | **20.397** | **21.352** | **392.2** | **1,545.90** | **54.32** |
| `hybrid_kernel` (ours) | 16 | **20.478** | **22.737** | **781.3** | **1,545.91** | **54.33** |
| `hybrid_kernel` (ours) | 32 | **21.727** | **22.527** | **1,472.8** | **1,545.93** | **54.35** |

Relative speedup and activation VRAM savings of `hybrid_kernel` (ours) versus the two baselines:

| N | QPS speedup vs `baseline_cris` | QPS speedup vs `hybrid_pytorch_batched` | ActVRAM reduction vs `baseline_cris` | ActVRAM reduction vs `hybrid_pytorch_batched` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.10x | 3.75x | 0.97x (54.31 vs 52.72 MB) | 0.99x (54.31 vs 53.76 MB) |
| 4 | 1.88x | 3.81x | 2.6x | 1.9x |
| 8 | 3.16x | 3.93x | 4.4x | 3.5x |
| 16 | 6.13x | 4.19x | 8.8x | 6.6x |
| 32 | **11.20x** | **5.39x** | **17.0x** | **12.9x** |

At `N=32`, `hybrid_kernel` delivers **11.20x** higher throughput (`1,472.8` vs `131.5` QPS), **17.0x** lower activation VRAM (`54.35` vs `925.91` MB), and **914.69 MB** lower peak VRAM (`1,545.93` vs `2,460.62` MB) than `baseline_cris`, while keeping P50 latency nearly flat from `N=1` (`21.000 ms`) to `N=32` (`21.727 ms`). Per-module latency at `N=32`: `vision_backbone` `7.844 ms`, `shared_fpn` `2.634 ms`, `hybrid_text_encoder` `6.336 ms`, `cross_modal_decoder` `4.990 ms`, `dynamic_mask_head` `0.693 ms`.

<p align="center">
  <img src="Assets/t4_benchmark.png" alt="NVIDIA T4 latency, throughput, VRAM, and module breakdown across query counts" width="85%">
</p>

### Training dynamics and grounding analysis

- **Stage 1 distillation (`10` epochs, `568,908` phrases):** Best validation MSE+Cos loss reached `0.0699` with `0.9836` EOS cosine similarity to CLIP-RN50, running `3.68x` faster standalone (`9,088.6` vs `2,470.9` QPS).
- **Stage 2 RIS training (`15` epochs, `24,407` train images):** Training loss fell from `0.8137` to `0.1880`, achieving best validation `oIoU = 68.12` (`68.1154`) at epoch 12.
- **Stage 3 calibration (`5` epochs, full-unfreeze + same-class distractor suppression + boundary loss + EMA):** Evaluation of `stage3/best.pt` improves `InstSel@1` on all three validation splits (`+0.06` to `+0.55`), `Cond-Pr@0.7|hit` (`+0.24` to `+0.40`), `RefCOCO testA` (`+0.21` oIoU, `+0.55` Pr@0.7), and all `RefCOCO+` splits (`+0.09` to `+0.13` oIoU).

Isolated language-backbone object selection on identical visual crops (`scripts/bench_grounding.py`):

| Dataset | Language backbone | Sel@1 (%) ↑ | MRR ↑ | Short (%) ↑ | Long (%) ↑ | CLIP CosSim | Standalone QPS ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | `clip_original` | 54.71 | 0.742 | 55.02 | 48.28 | 1.000 | 2,470.9 |
| `refcoco/val` | `hybrid_stage1` | 55.27 | 0.745 | 55.54 | 49.90 | 0.989 | 9,088.6 |
| `refcoco/val` | `hybrid_stage2` | **59.19** | **0.770** | **59.48** | **53.33** | 0.748 | **10,240.5** |
| `refcoco+/val` | `clip_original` | 59.38 | 0.771 | 60.03 | 45.47 | 1.000 | 2,470.9 |
| `refcoco+/val` | `hybrid_stage1` | 59.50 | 0.771 | 60.08 | 46.98 | 0.985 | 9,088.6 |
| `refcoco+/val` | `hybrid_stage2` | **64.69** | **0.802** | **65.32** | **51.08** | 0.767 | **10,240.5** |
| `refcocog/val` | `clip_original` | 63.36 | 0.798 | 64.50 | 62.35 | 1.000 | 2,470.9 |
| `refcocog/val` | `hybrid_stage1` | 63.97 | 0.801 | 65.47 | 62.63 | 0.980 | 9,088.6 |
| `refcocog/val` | `hybrid_stage2` | **67.75** | **0.825** | **67.77** | **67.73** | 0.764 | **10,240.5** |

Compared to the `clip_original` baseline, `hybrid_stage1` improves `Sel@1` by `+0.12` to `+0.61` points while preserving `0.980–0.989` cosine similarity at `3.68x` higher throughput (`9,088.6` vs `2,470.9` QPS). After Stage 2 adaptation, `hybrid_stage2` improves `Sel@1` by **`+4.48`** (`refcoco/val`), **`+5.31`** (`refcoco+/val`), and **`+4.39`** (`refcocog/val`) points, with **`+0.027` to `+0.031`** higher `MRR` at **`4.14x`** higher throughput (`10,240.5` vs `2,470.9` QPS).

End-to-end object selection vs conditional mask quality (`scripts/bench_grounding.py`):

| Dataset | Stage | oIoU (%) ↑ | mIoU (%) ↑ | PointAcc (%) ↑ | InstSel@1 (%) ↑ | Cond-mIoU@0.5 (%) ↑ | Cond-Pr@0.7\|hit (%) ↑ | Cond-Pr@0.9\|hit (%) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | Stage 2 | **68.12** | 69.26 | **88.29** | 90.54 | 81.15 | 82.09 | **24.93** |
| `refcoco/val` | Stage 3 | 68.11 | **69.35** | 88.13 | **90.60** | **81.21** | **82.49** | 24.62 |
| `refcoco+/val` | Stage 2 | 58.04 | 60.86 | 78.00 | 80.84 | 80.79 | 81.02 | 24.66 |
| `refcoco+/val` | Stage 3 | **58.14** | **60.89** | **78.35** | **81.22** | **80.89** | **81.26** | **24.81** |
| `refcocog/val` | Stage 2 | **59.34** | **60.20** | 79.82 | 81.53 | 79.83 | 77.30 | 23.70 |
| `refcocog/val` | Stage 3 | 59.26 | 60.15 | **79.88** | **82.08** | **79.87** | **77.57** | **24.18** |

For isolated language-backbone selection (`bench_grounding.py --stage2-prefix stage3`), `stage3/best.pt` closely tracks Stage 2: `Sel@1 = 59.11` (`refcoco/val`), `64.72` (`refcoco+/val`), `67.73` (`refcocog/val`), `MRR = 0.769 / 0.802 / 0.824`, and `CosSim = 0.749 / 0.766 / 0.764` (`10,914.5` QPS vs `2,365.4` QPS for `clip_original` in the same run).

<p align="center">
  <img src="Assets/training_curves.png" alt="Stage 1 distillation and Stage 2 segmentation training curves" width="85%">
</p>

<p align="center">
  <img src="Assets/grounding_ablation.png" alt="Language backbone object selection and conditional mask quality ablation" width="85%">
</p>

### Qualitative outputs and kernel parity

All 29 CUDA-vs-PyTorch parity checks in `scripts/bench_correctness.py` passed with `1.00000` cosine similarity across forward, backward, and FP16 evaluation (`DeltaBlock`, `VarlenSelfAttn`, `ZeroCopyCrossAttn`, and end-to-end `HybridRIS`).

<p align="center">
  <img src="Assets/qualitative_demo.png" alt="Multi-query zero-copy qualitative predictions across RefCOCO, RefCOCO+, and RefCOCOg" width="85%">
</p>

<p align="center">
  <img src="Assets/correctness_parity.png" alt="CUDA kernel vs PyTorch reference numerical parity across 29 checks" width="85%">
</p>

<p align="center">
  <img src="Assets/smoke_predictions.png" alt="Mini-subset smoke test verification and auto-resume mask predictions" width="85%">
</p>

---

## Limitations

- **Tight mask boundary precision:** While `Pr@0.5` reaches `67.38%–85.68%` across standard splits, `Pr@0.9` drops to `11.80%–22.91%`. Even conditioned on a correct instance hit, `Cond-Pr@0.9|hit` plateaus at `23.70%–24.93%` (`refcoco/val` `24.93%`, `refcoco+/val` `24.66%`, `refcocog/val` `23.70%`).
- **Hard appearance-only and multi-object splits:** Accuracy degrades on `RefCOCO+ testB` (`46.81%` oIoU, `49.92%` mIoU, `11.80%` Pr@0.9) and `RefCOCOg val` (`59.34%` oIoU), where object disambiguation relies heavily on fine-grained attributes rather than location cues.
- **CLIP embedding drift after Stage 2:** EOS cosine similarity to CLIP-RN50 falls from `0.980–0.989` after Stage 1 distillation to `0.748–0.767` after Stage 2 training, reducing alignment with the frozen CLIP space in favor of in-domain segmentation.
- **Vision backbone dominance at high query count:** At `N=32`, `vision_backbone` (`7.844 ms`) and `shared_fpn` (`2.634 ms`) consume `46.6%` of summed module time (`10.478` of `22.497 ms`), capping end-to-end speedups from text and decoder optimization alone.
- **Hardware and profiling scope:** Custom CUDA wheels target `sm_75` (`Tesla T4`, `PyTorch 2.11 + CUDA 13.0`) at fixed `416x416` input / `104x104` mask resolution. Hardware counter profiling (`ncu`) was unavailable inside the cloud container (`ERR_NVGPUCTRPERM`), so performance relies on `torch.cuda.Event` timing and `max_memory_allocated`.
- **Marginal Stage 3 calibration gains:** Full-unfreeze calibration (`configs/stage3_finetune.yaml`) improves `InstSel@1` (`+0.06` to `+0.55`), `Cond-Pr@0.7|hit` (`+0.24` to `+0.40`), `RefCOCO testA` (`+0.21` oIoU), and all `RefCOCO+` splits (`+0.09` to `+0.13` oIoU), while `RefCOCOg` `oIoU` dips slightly (`-0.08` val, `-0.09` test) despite higher `Pr@0.9` (`+0.39` val).

---

## Future directions

- **Tune Stage 3 calibration for `RefCOCOg`:** Rebalance distractor suppression, boundary loss, and EMA decay so gains in `InstSel@1` and `Pr@0.7/0.9` translate into higher `oIoU` on longer, descriptive referring expressions (`RefCOCOg val/test`).
- **Improve high-IoU mask boundaries:** Investigate higher mask head spatial resolution beyond `104x104` and stronger boundary supervision to raise `Pr@0.9` and `Cond-Pr@0.9|hit`.
- **Constrain Stage 2 CLIP drift:** Regularize the text encoder toward the Stage 1 representation (`0.980–0.989` cosine similarity) to preserve open-vocabulary grounding alongside RIS accuracy.
- **Broaden kernel profiling and GPU targets:** Capture `ncu` hardware counters outside restricted containers and build/verify CUDA wheels across newer compute capabilities beyond `sm_75`.

---

## Quick start

### Installation

Clone with the single shared `third_party/cutlass` submodule, install Python dependencies, and build the two vendored CUDA extensions:

```bash
git clone --recursive https://github.com/CBG6682/HybridRIS.git
cd HybridRIS

pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

export CUTLASS_PATH="$(pwd)/third_party/cutlass"
(cd third_party/Varlen-Gated-DeltaNet && FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w wheels . && pip install --force-reinstall --no-deps wheels/*.whl)
(cd third_party/Varlen-Attention && FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w wheels . && pip install --force-reinstall --no-deps wheels/*.whl)
```

### Cloud notebook runner

Upload [`demo.ipynb`](demo.ipynb) to Kaggle or Google Colab with a `T4` GPU and `HF_TOKEN` configured in Secrets. Running all cells fetches prebuilt wheels (or rebuilds them), downloads filtered RefCOCO/+/g splits, verifies CUDA parity, runs smoke/full training with Hugging Face auto-resume, evaluates splits, and generates benchmark plots.

### Core commands

```bash
# Run CPU unit tests and GPU kernel parity tests
pytest tests/test_packed_ops_cpu.py tests/test_model_cpu.py tests/test_metrics_losses_cpu.py
pytest tests/test_cuda_correctness.py

# Evaluate Stage 2 checkpoint (FP16) and run T4 latency/VRAM + grounding benchmarks
python scripts/eval.py --config configs/benchmark.yaml --stage-prefix stage2 --fp16
python scripts/bench_perf.py --config configs/benchmark.yaml
python scripts/bench_grounding.py --config configs/benchmark.yaml

# Regenerate figures directly into Assets/
python scripts/generate_assets.py --config configs/benchmark.yaml --assets-dir Assets
```

> [!NOTE]
> Training entrypoints (`scripts/train_distill.py`, `scripts/train_seg.py`) support `--config` with `configs/stage1_distill.yaml`, `configs/stage2_train.yaml`, and `configs/stage3_finetune.yaml`. Pass `--assets-dir Assets` when running `scripts/generate_assets.py` locally so outputs match the capitalized `Assets/` directory.

---

## License

Licensed under the Apache License 2.0. See [`LICENSE`](LICENSE) for details.
