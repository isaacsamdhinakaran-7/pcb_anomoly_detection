# PatchCore Streaming Optimization Report (Option A)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS (`12` logical CPUs, `torch_num_threads=6`), NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **VERIFIED & APPROVED FOR EXECUTION (`sqnorm_gemm`) — ZERO FROZEN FILES MODIFIED**

---

## 1. Purpose & Design

The unmodified PatchCore implementation (`src/models/patchcore.py`) triggered two hard resource blockers at `train_200` (`409,600` patches) and `train_full` (`1,646,592` patches):
1. **`torch.cat(all_patches, dim=0)` doubling:** temporarily holds both the Python list and concatenated FP32 bank in CPU RAM (`~15.07 / 15.23 GB` on Exp 3; `~19.63 GiB` on Exp 4 — exceeding physical RAM).
2. **CPU greedy k-center fallback (`full_count > 300,000`):** measured `147.24 ms/iter` → **`100.5 min`** (Exp 3) and **`27.08 hrs`** (Exp 4).

**Option A** implements a **separate** two-pass streaming GPU-projected greedy k-center builder without touching `src/models/patchcore.py`, `src/training/run_patchcore.py`, `configs/patchcore.yaml`, or any frozen DRAEM/PatchCore artifact:
1. **Pass 1 (Streaming Extraction + Immediate GPU Projection):** Streams normal training images (`shuffle=False`, `augment_180=True`, identical view order), extracts `[B·H·W, 1536]` embeddings on CUDA, immediately projects to `[B·H·W, 128]` using the exact same RNG sequence (`np.random.default_rng(seed)` → `standard_normal((1536, 128)) / sqrt(128.0)` → `integers(0, N)`), and writes directly into a pre-allocated `[N, 128]` FP32 CUDA tensor (`200.0 MiB` for 200 images; `804.0 MiB` for 804 images). Full raw `[N, 1536]` embeddings are **never** materialized or duplicated in RAM.
2. **GPU Greedy k-Center Coreset (`sqnorm_gemm`):** Computes exact squared Euclidean distance via $\|x\|^2 + \|c\|^2 - 2 x \cdot c$ (clamped `min=0.0`) on CUDA over `[N, 128]`. Preserves exact initial center, iteration count (`target_count - 1`), and `torch.argmax` tie-breaking. Allocates only `[N]` distance buffers (`1.56 MiB` for Exp 3; `6.28 MiB` for Exp 4) — **zero** $N \times N$ matrix.
3. **Pass 2 (Deterministic Original-Feature Recovery):** Re-runs the exact deterministic extraction stream and gathers only the `target_count` selected `1,536`-dim FP32 embeddings into a pre-allocated CPU tensor in exact `selected_idx` order (`240.0 MiB` for 200 images; `964.8 MiB` for 804 images), verifying projection reproducibility on up to 16 sampled selected vectors.

### New Unfrozen Files & SHA-256 Hashes

| File | SHA-256 | Role |
| --- | --- | --- |
| [`src/models/patchcore_streaming.py`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/models/patchcore_streaming.py) | `f7dc832213286781d2b32067617d06fff73bf9a77376145cb850bc100c4c776d` | Two-pass streaming GPU-projected greedy coreset helper (`cdist`, `sub_norm`, `sqnorm_gemm`) |
| [`src/training/run_patchcore_streaming.py`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/training/run_patchcore_streaming.py) | `0453d4ea8d65baf7355162fe9fab7205691b42862bd0eb3caeee1830eb1c97bb` | Official streaming PatchCore runner (fit, reload check, calibration, synthetic val, heatmaps) |

### Frozen-File Integrity
- **DRAEM V2 Frozen Hashes:** `13 / 13` verified intact (Phase 0 preflight).
- **Original PatchCore Frozen Hashes:** `11 / 11` verified intact (Phase 0 preflight; `src/models/patchcore.py`, `src/training/run_patchcore.py`, and `configs/patchcore.yaml` untouched).

---

## 2. Preserved Methodology Checklist

All experimental parameters remain strictly identical to PatchCore Experiments 1 & 2:
- Backbone: `wide_resnet50_2` (`IMAGENET1K_V1`, cached `131.82 MB`), frozen in `eval()` mode
- Layers: `layer2` + `layer3`, `3×3` avg pool, `32×32` feature grid, **`1,536`-dim** final bank
- Resolution & normalization: `256 × 256`, ImageNet mean/std
- View augmentation: `augment_bank_with_180 = true`
- Projection & coreset: `proj_dim = 128`, `coreset_sampling_ratio = 0.10`, greedy k-center, `seed = 42`
- Inference & scoring: exact `1`-NN L2 (`topk_d[:, 0]`), bilinear upsample, `gaussian_filter(sigma=4.0)`, max anomaly-map image score, FP32 precision
- Validation/test isolation: clean `manifests/val.csv` (`q=0.95`, `q=0.995`) only; `manifests/test.csv` **UNTOUCHED**

---

## 3. Strict Equivalence Verification (Phase 2)

Evidence files: [`equivalence_verification.json`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/patchcore_streaming/equivalence_verification.json) and [`phase3_resource_benchmarks.json`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/patchcore_streaming/phase3_resource_benchmarks.json).

### 3.1 Near-Tie Stress Test (`n=5,000, k=200`)
- `sub_norm` exact index match vs `cdist`: **`True`** (`first_div_step = -1`)
- `sqnorm_gemm` exact index match vs `cdist`: **`True`** (`first_div_step = -1`, `set_overlap = 1.0`)

### 3.2 Parity Against Official Saved Experiments (`train_50` and `train_100`)

| Dataset | Distance Mode | Coreset Time (`ms/iter`) | Total Fit Time | `initial_idx` | Pass-2 Repro Max Proj Diff | `val_score` Max Diff | `val_map` Max Diff | `img_thr` Diff | `px_thr` Diff | `selected_idx` Set Overlap vs `cdist` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_50` (`102,400 → 10,240`) | `cdist` | `44.77 s` (`4.373`) | `49.56 s` | `46984` | `1.07e-6` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | `1.000000` (exact order) |
| `train_50` (`102,400 → 10,240`) | `sub_norm` | `15.45 s` (`1.509`) | `20.13 s` | `46984` | `1.07e-6` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | `1.000000` |
| `train_50` (`102,400 → 10,240`) | **`sqnorm_gemm`** | **`6.91 s` (`0.675`)** | **`11.38 s`** | `46984` | `1.07e-6` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | `1.000000` |
| `train_100` (`204,800 → 20,480`) | `cdist` | `168.62 s` (`8.234`) | `177.27 s` | `93968` | `1.55e-6` | `0.000114` | `0.1104` | `0.0` | `6e-6` | `1.000000` (exact order) |
| `train_100` (`204,800 → 20,480`) | `sub_norm` | `59.25 s` (`2.893`) | `68.03 s` | `93968` | `1.55e-6` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | `0.999805` |
| `train_100` (`204,800 → 20,480`) | **`sqnorm_gemm`** | **`23.44 s` (`1.145`)** | **`31.72 s`** | `93968` | `1.55e-6` | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | `0.999805` |

*(Reference original fit times: `train_50 = 49.18 s`, `train_100 = 177.48 s`. `sqnorm_gemm` is **`6.48×` faster** than GPU `cdist` on `train_50` and **`7.19×` faster** on `train_100`.)*

### 3.3 Exact Byte-Level `blake2b` Row-Set Proof (`sqnorm_gemm` vs Original Saved Banks)

| Experiment | Total Coreset Rows | Exact Byte-Matching Rows | Exact Byte-Set Fraction | `only_in_ref` | `only_in_new` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train_50` | `10,240` | **`10,240`** | **`1.000000` (`100.00%`)** | **`0`** | **`0`** |
| `train_100` | `20,480` | **`20,480`** | **`1.000000` (`100.00%`)** | **`0`** | **`0`** |

**Why row ordering differed (`bank_exact_torch_equal = False`) while the row set and ALL downstream outputs were `100.00%` identical:**
- Streaming chunked `emb @ proj` vs full-bank `bank @ proj` produces FP32 rounding differences of `~1e-6`, which can swap equidistant tied patches in greedy order (`first_div_step` = `826` on `train_50`, `504` on `train_100`).
- Because PatchCore inference is permutation-invariant over the memory bank (`min` L2 distance), selecting the **exact same byte-identical set of vectors** produces **exact `0.0`** difference in every validation score, heatmap pixel, and calibration threshold.
- **Note on `torch.cdist` self-distance artifact:** Checking `torch.cdist(ref50[:512], ref50[:512]).diag()` gave `max = 0.004784`, `mean = 0.001082` on vectors of mean norm `5.1192`, whereas `(x - x).norm(dim=1).max() == 0.0`. This explains why the earlier `cdist`-based nearest-neighbor check showed small non-zero residuals on identical vectors and why `cdist` on `train_100` had a `0.000114` validation-score drift compared to `0.0` for `sqnorm_gemm` and `sub_norm`.

---

## 4. Resource & Runtime Benchmarks (Phase 3)

Measured on HP Victus (RTX 3050 6GB, `15.23 GB` usable RAM) with `[N, 128]` CUDA buffer + `[K, 1536]` CPU output buffer allocated simultaneously (`bench_streaming_phase3.py`, `10` warm-up iterations, `120–300` timed iterations).

| Workload | `N` (Views) | `K` (Coreset) | Projected VRAM | Final CPU Bank | System RAM (`used / total`) | Process RSS | `nvidia-smi` Used / Free | Temp | Est. Pass 1+2 Extract |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Exp 3 (`200` imgs)** | `409,600` (`400`) | `40,960` | `200.0 MiB` | `240.0 MiB` | `10.30 → 10.31 / 15.23 GB` (`67%`) | `1,647.6 MiB` | `1,311 / 4,691 MiB` (`89%` util) | `58 °C` | `0.26 min` |
| **Exp 4 (`804` imgs)** | `1,646,592` (`1,608`) | `164,659` | `804.0 MiB` | `964.8 MiB` | `10.30 → 10.30 / 15.23 GB` (`67%`) | `1,651.8 MiB` | `3,133 / 2,869 MiB` (`97%` util) | `60 °C` | `1.06 min` |

*(Note: `peak_vram_alloc_mb` reported in `phase3_resource_benchmarks.json` was `1,166.9 MiB` for Exp 3 and `3,005.6 MiB` for Exp 4 because `sub_norm` was benchmarked in the same loop and allocates a temporary `[N, 128]` subtraction tensor (`804 MiB` at Exp 4). Production runs using `sqnorm_gemm` allocate only `[N]` (`6.28 MiB`) scratch vectors, so actual VRAM is even lower.)*

### Projected Coreset & Total Fit Duration Comparison

| Workload | Original CPU Fallback | GPU `cdist` | GPU `sub_norm` | **GPU `sqnorm_gemm` *(Selected)*** | Speedup vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Exp 3 (`200` imgs, `40,960` iters)** | `100.5 min` *(+ `15.07 GB` RAM hazard)* | `11.07 min` (`16.22 ms/iter`) | `3.65 min` (`5.35 ms/iter`) | **`1.45 min` (`2.12 ms/iter`)** + `0.26 min` extract = **`~1.71 min`** | **`~69×`** |
| **Exp 4 (`804` imgs, `164,659` iters)** | `27.08 hrs` *(OOM: `19.63 GiB` RAM)* | `178.81 min` (`65.16 ms/iter`) | `57.49 min` (`20.95 ms/iter`) | **`21.23 min` (`7.74 ms/iter`)** + `1.06 min` extract = **`~22.3 min`** | **`~76×`** |

---

## 5. Numerical Limitations & Scientific Fairness Assessment

- **Floating-point limitation (`sqnorm_gemm`):** The algebraic identity $\|x\|^2 + \|c\|^2 - 2 x \cdot c$ can suffer catastrophic cancellation when two distinct vectors are nearly identical (clamped at `min=0.0`). On real VisA `pcb1` embeddings (`mean norm ~5.12`, high separation), this did not affect any selection: both `train_50` and `train_100` matched the official saved banks **`100.00%` byte-for-byte** (`blake2b`), and the near-tie stress test matched `cdist` with zero divergence.
- **Note on `src/models/patchcore.py`:** Actual inference uses exact `1`-NN L2 (`topk_d[:, 0]`) rather than reweighted k-NN; `run_patchcore.py` and `run_patchcore_streaming.py` both use `num_workers=0`. Left unchanged to preserve comparability with Experiments 1 & 2.
- **Scientific fairness:** `sqnorm_gemm` preserves identical backbone, features, resolution, augmentation, coreset ratio (`0.10`), seed (`42`), algorithm (exact greedy k-center), memory-bank precision (FP32), and scoring. Both `exp3_200` and `exp4_804` are completely safe on `16 GB` RAM / `6 GB` VRAM with zero paging risk.

**Selection:** Proceed with **`--distance-mode sqnorm_gemm`** via `src/training/run_patchcore_streaming.py` for Official PatchCore Experiment 3 (`manifests/train_200.csv`).
