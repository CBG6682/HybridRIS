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

| **68.85** | **11.85x** | **17.1x** | **22.23 ms** |
|:---:|:---:|:---:|:---:|
| RefCOCO val oIoU (S3, FP16) | Throughput speedup at N=32 | Lower activation VRAM (N=32) | P50 latency at N=32 |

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

Evaluated with `scripts/eval.py --fp16` at original image resolution after un-letterboxing. The table below compares `stage2/best.pt` (`epoch 34/50`) and `stage3/best.pt` (`epoch 4/10`, EMA `0.997`) side by side across all eight splits, with `Δ = Stage 3 − Stage 2`.

| Dataset | Split | S2 oIoU (%) ↑ | S3 oIoU (%) ↑ | Δ oIoU | S2 mIoU (%) ↑ | S3 mIoU (%) ↑ | S2 Pr@0.5 (%) ↑ | S3 Pr@0.5 (%) ↑ | S2 Pr@0.7 (%) ↑ | S3 Pr@0.7 (%) ↑ | S2 Pr@0.9 (%) ↑ | S3 Pr@0.9 (%) ↑ | N |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RefCOCO | `val` | 68.82 | **68.85** | `+0.03` | 69.98 | **70.14** | **80.75** | 80.58 | 67.70 | **67.81** | 22.06 | **22.37** | 10,834 |
| RefCOCO | `testA` | **74.09** | 74.08 | `-0.01` | 74.39 | **74.51** | **86.62** | 86.48 | 75.27 | **75.82** | 24.04 | **24.16** | 5,657 |
| RefCOCO | `testB` | 61.65 | **61.91** | `+0.26` | 62.95 | **63.46** | 70.56 | **71.23** | 55.13 | **55.21** | 19.21 | **19.67** | 5,095 |
| RefCOCO+ | `val` | 58.57 | **58.78** | `+0.21` | 61.36 | **61.65** | 69.67 | **70.25** | 58.14 | **58.66** | 19.09 | **19.26** | 10,758 |
| RefCOCO+ | `testA` | **66.39** | 66.22 | `-0.17` | 68.55 | **68.70** | **79.60** | 79.24 | 67.95 | **68.46** | 21.88 | **22.27** | 5,726 |
| RefCOCO+ | `testB` | 47.29 | **47.68** | `+0.39` | 50.15 | **50.76** | 54.84 | **55.80** | 40.83 | **41.91** | 13.46 | **14.11** | 4,889 |
| RefCOCOg | `val` | 59.15 | **59.54** | `+0.39` | 60.53 | **60.84** | 68.50 | **68.97** | **54.43** | **54.43** | 17.22 | **17.83** | 4,896 |
| RefCOCOg | `test` | 59.93 | **60.18** | `+0.25` | 60.50 | **60.80** | 68.83 | **68.95** | 54.69 | **54.94** | 17.10 | **17.41** | 9,602 |

Compared with the previous shorter schedule (`Stage 1=10`, `Stage 2=15`, `Stage 3=5` epochs), the updated `stage3/best.pt` improves `oIoU` on all eight splits (`+0.03` to `+1.16` vs previous Stage 3) and raises `Pr@0.9` by `+1.28` to `+2.69` points. Within the new run, Stage 3 calibration improves `oIoU` on 6 of 8 splits (including `RefCOCOg val +0.39` and `RefCOCO+ testB +0.39`), with minor regressions on `RefCOCO testA` (`-0.01`) and `RefCOCO+ testA` (`-0.17`).

### Latency, throughput, and memory

Measured with `scripts/bench_perf.py --query-counts 1 4 8 16 32` comparing `hybrid_kernel` (ours) side by side against `baseline_cris` and `hybrid_pytorch_batched` across query counts `N` per image.

| N | `hybrid_kernel` P50 (ms) ↓ | `baseline_cris` P50 (ms) ↓ | `hybrid_pytorch` P50 (ms) ↓ | `hybrid_kernel` QPS ↑ | `baseline_cris` QPS ↑ | `hybrid_pytorch` QPS ↑ | QPS vs `baseline_cris` | QPS vs `hybrid_pytorch` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **19.881** | 22.956 | 77.178 | **50.3** | 43.6 | 13.0 | **1.15x** | **3.87x** |
| 4 | **19.910** | 38.402 | 77.271 | **200.9** | 104.2 | 51.8 | **1.93x** | **3.88x** |
| 8 | **19.989** | 65.479 | 79.025 | **400.2** | 122.2 | 101.2 | **3.27x** | **3.95x** |
| 16 | **20.296** | 128.350 | 85.642 | **788.4** | 124.7 | 186.8 | **6.32x** | **4.22x** |
| 32 | **22.228** | 263.392 | 121.102 | **1,439.6** | 121.5 | 264.2 | **11.85x** | **5.45x** |

Side-by-side memory footprint and P95 tail latency (`hybrid_kernel` vs baselines):

| N | `hybrid_kernel` P95 (ms) ↓ | `baseline_cris` P95 (ms) ↓ | `hybrid_pytorch` P95 (ms) ↓ | `hybrid_kernel` PeakVRAM (MB) ↓ | `baseline_cris` PeakVRAM (MB) ↓ | `hybrid_pytorch` PeakVRAM (MB) ↓ | `hybrid_kernel` ActVRAM (MB) ↓ | `baseline_cris` ActVRAM (MB) ↓ | `hybrid_pytorch` ActVRAM (MB) ↓ | ActVRAM vs `baseline_cris` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **20.624** | 24.055 | 80.259 | **258.38** | 303.75 | 259.01 | 53.99 | **51.52** | 54.62 | 0.95x (`+2.47 MB`) |
| 4 | **20.702** | 39.246 | 79.660 | **258.38** | 394.48 | 308.99 | **53.99** | 142.25 | 104.61 | **2.63x** |
| 8 | **20.551** | 67.394 | 81.759 | **258.38** | 493.32 | 393.87 | **53.99** | 241.10 | 189.48 | **4.47x** |
| 16 | **21.720** | 133.404 | 89.705 | **258.39** | 726.45 | 563.58 | **54.00** | 474.22 | 359.19 | **8.78x** |
| 32 | **26.684** | 265.841 | 123.582 | **258.41** | 1,178.22 | 905.15 | **54.02** | 925.99 | 700.76 | **17.14x** |

At `N=32`, `hybrid_kernel` delivers **11.85x** higher throughput (`1,439.6` vs `121.5` QPS), **17.14x** lower activation VRAM (`54.02` vs `925.99` MB), and **919.81 MB** lower peak VRAM (`258.41` vs `1,178.22` MB) than `baseline_cris`, while keeping P50 latency nearly flat from `N=1` (`19.881 ms`) to `N=32` (`22.228 ms`). At `N=1`, `hybrid_kernel` still uses `+2.47 MB` more `ActVRAM` than `baseline_cris` (`53.99` vs `51.52` MB) due to fixed kernel/workspace buffers. Per-module latency at `N=32`: `vision_backbone` `7.872 ms`, `shared_fpn` `2.838 ms`, `hybrid_text_encoder` `6.536 ms`, `cross_modal_decoder` `4.766 ms`, `dynamic_mask_head` `0.668 ms`.

<p align="center">
  <img src="Assets/t4_benchmark.png" alt="NVIDIA T4 latency, throughput, VRAM, and module breakdown across query counts" width="85%">
</p>

### Training dynamics and grounding analysis

- **Stage 1 distillation (`20` epochs, `568,908` phrases):** Best validation MSE+Cos loss reached `0.0644` at epoch 20 with `0.9870` EOS cosine similarity to CLIP-RN50 (up from `0.0699` / `0.9836` at 10 epochs).
- **Stage 2 RIS training (`50` epochs, `24,407` train images):** Training loss fell from `0.8742` to `0.0705`, peaking on `refcoco/val` at epoch 34 with `oIoU = 68.82` (`68.8206`, up `+0.70` from the 15-epoch run). Validation drifted gently downward after epoch 34 (`68.29` at epoch 50) as training loss continued falling.
- **Stage 3 calibration (`10` epochs, full-unfreeze from `stage2/best.pt` + distractor suppression + boundary loss + EMA `0.997`):** Best mean validation `oIoU` across the three splits reached `62.39` (`62.3907`) at epoch 4 (vs `62.18` pre-calibration baseline), improving `RefCOCO val` (`68.82 → 68.85`), `RefCOCO+ val` (`58.57 → 58.78`), and `RefCOCOg val` (`59.14 → 59.54`). Raw weights dipped briefly at epoch 1 (`61.68`) before recovering to `62.33` at epoch 10, while EMA stabilized convergence.

Isolated language-backbone object selection on identical visual crops (`scripts/bench_grounding.py`, with `Δ` vs `clip_original` baseline):

| Dataset | Language backbone | Sel@1 (%) ↑ | Δ Sel@1 | MRR ↑ | Short (%) ↑ | Long (%) ↑ | CLIP CosSim | Standalone QPS ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | `clip_original` | 54.71 | `0.00` | 0.742 | 55.02 | 48.28 | **1.000** | 2,198.6 |
| `refcoco/val` | `hybrid_stage1` | 55.00 | `+0.29` | 0.744 | 55.27 | 49.49 | 0.990 | 9,413.5 |
| `refcoco/val` | `hybrid_stage2` | 59.33 | `+4.62` | 0.770 | 59.67 | **52.53** | 0.733 | 10,791.1 |
| `refcoco/val` | `hybrid_stage3` | **59.39** | **`+4.68`** | **0.771** | **59.72** | **52.53** | 0.730 | **11,026.6** |
| `refcoco+/val` | `clip_original` | 59.38 | `0.00` | 0.771 | 60.03 | 45.47 | **1.000** | 2,198.6 |
| `refcoco+/val` | `hybrid_stage1` | 59.50 | `+0.12` | 0.772 | 60.08 | 46.98 | 0.986 | 9,413.5 |
| `refcoco+/val` | `hybrid_stage2` | **64.60** | **`+5.22`** | **0.801** | **65.26** | **50.43** | 0.749 | 10,791.1 |
| `refcoco+/val` | `hybrid_stage3` | 64.46 | `+5.08` | **0.801** | 65.14 | 49.78 | 0.749 | **11,026.6** |
| `refcocog/val` | `clip_original` | 63.36 | `0.00` | 0.798 | 64.50 | 62.35 | **1.000** | 2,198.6 |
| `refcocog/val` | `hybrid_stage1` | 63.61 | `+0.25` | 0.800 | 65.15 | 62.25 | 0.982 | 9,413.5 |
| `refcocog/val` | `hybrid_stage2` | 68.16 | `+4.80` | **0.826** | 68.69 | 67.68 | 0.732 | 10,791.1 |
| `refcocog/val` | `hybrid_stage3` | **68.23** | **`+4.87`** | **0.826** | **68.79** | **67.73** | 0.731 | **11,026.6** |

Compared to `clip_original`, `hybrid_stage1` preserves `0.982–0.990` cosine similarity while improving `Sel@1` on all three splits (`+0.12` to `+0.29`, with a minor `-0.10` dip on `refcocog/val` long phrases) at `4.28x` throughput (`9,413.5` vs `2,198.6` QPS). After Stage 2/3 adaptation, `Sel@1` exceeds `clip_original` by **`+4.62` to `+5.22`** points at `4.69x–4.91x` throughput (`11,026.6` vs `2,350.7` QPS in the Stage 3 run), trading off alignment with the frozen CLIP space (`CosSim 0.730–0.749`).

End-to-end object selection vs conditional mask quality (`scripts/bench_grounding.py`, Stage 2 vs Stage 3 side by side):

| Dataset | Stage | oIoU (%) ↑ | mIoU (%) ↑ | PointAcc (%) ↑ | InstSel@1 (%) ↑ | Cond-mIoU@0.5 (%) ↑ | Cond-Pr@0.7\|hit (%) ↑ | Cond-Pr@0.9\|hit (%) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco/val` | Stage 2 | 68.82 | 69.98 | 88.57 | 90.54 | 81.87 | 83.85 | 27.31 |
| `refcoco/val` | Stage 3 | **68.85** | **70.14** | **88.74** | **90.95** | **82.03** | **84.16** | **27.78** |
| `refcoco+/val` | Stage 2 | 58.57 | 61.36 | 78.43 | 80.81 | **81.79** | 83.47 | 27.39 |
| `refcoco+/val` | Stage 3 | **58.78** | **61.65** | **78.62** | **81.30** | 81.76 | **83.50** | **27.40** |
| `refcocog/val` | Stage 2 | 59.15 | 60.53 | 79.23 | 81.58 | 80.51 | **79.46** | 25.13 |
| `refcocog/val` | Stage 3 | **59.54** | **60.84** | **79.96** | **81.81** | **80.56** | 78.92 | **25.85** |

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

- **Tight mask boundary precision:** While Stage 3 `Pr@0.5` reaches `55.80%–86.48%` across standard splits, `Pr@0.9` remains at `14.11%–24.16%`. Even conditioned on a correct instance hit, `Cond-Pr@0.9|hit` reaches `25.85%–27.78%` (`refcoco/val` `27.78%`, `refcoco+/val` `27.40%`, `refcocog/val` `25.85%`).
- **Hard appearance-only and multi-object splits:** Accuracy remains lowest on `RefCOCO+ testB` (`47.68%` oIoU, `50.76%` mIoU, `14.11%` Pr@0.9) and `RefCOCOg val` (`59.54%` oIoU), where object disambiguation relies heavily on fine-grained attributes rather than location cues.
- **CLIP embedding drift after Stage 2/3:** EOS cosine similarity to CLIP-RN50 drops from `0.982–0.990` after Stage 1 distillation to `0.730–0.749` after Stage 2/3 training, trading open-vocabulary alignment for in-domain segmentation.
- **Vision backbone dominance at high query count:** At `N=32`, `vision_backbone` (`7.872 ms`) and `shared_fpn` (`2.838 ms`) consume `47.2%` of summed module time (`10.710` of `22.680 ms`), capping end-to-end speedups from text and decoder optimization alone.
- **Single-query activation overhead:** At `N=1`, `hybrid_kernel` uses `+2.47 MB` more `ActVRAM` than `baseline_cris` (`53.99` vs `51.52` MB) due to fixed kernel buffers before zero-copy sharing pays off at `N>=4`.
- **Stage 2 overfitting and Stage 3 initial dip:** Stage 2 validation peaks at epoch 34/50 (`68.82` → `68.29` at epoch 50). In Stage 3, raw weights dip briefly at epoch 1 (`61.68` vs `62.18` baseline) under the initial boundary loss before EMA stabilizes the best checkpoint at epoch 4 (`62.39`).
- **Hardware and profiling scope:** Custom CUDA wheels target `sm_75` (`Tesla T4`, `PyTorch 2.11 + CUDA 13.0`) at fixed `416x416` input / `104x104` mask resolution. Hardware counter profiling (`ncu`) was unavailable inside the cloud container (`ERR_NVGPUCTRPERM`), so performance relies on `torch.cuda.Event` timing and `max_memory_allocated`.

---

## Future directions

- **Improve high-IoU mask boundaries:** Investigate higher mask head spatial resolution beyond `104x104` and tuned boundary loss weighting to push `Pr@0.9` and `Cond-Pr@0.9|hit` past `30%`.
- **Constrain Stage 2/3 CLIP drift:** Regularize the text encoder toward the Stage 1 representation (`0.982–0.990` cosine similarity) to preserve open-vocabulary grounding alongside RIS accuracy.
- **Streamline training schedule:** Cap Stage 2 around `35–40` epochs and shorten Stage 3 to `6` epochs with lower initial `lambda_boundary` to avoid late overfitting and the epoch-1 raw dip.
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
