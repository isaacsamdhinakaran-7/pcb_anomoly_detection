# Module 3 — Experiment 2 Report: PatchCore Baseline (100 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (Memory-Bank Fit, Disk Reload, Clean Calibration & Shared Synthetic Val Passed)** — All 8 official DRAEM V2 models, V1 models, PatchCore Exp 1 (`50`), and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID MEMORY-BANK CONSTRUCTION, CALIBRATION, AND INFERENCE VERIFICATION**

*(PASS indicates successful memory-bank construction, zero NaN/Inf embeddings, valid clean-only calibration, disk reload verification, and inference on the shared synthetic validation benchmark — **not** superiority over DRAEM.)*

PatchCore (`wide_resnet50_2`, `layer2+layer3`, `10%` greedy coreset, `100` normal images / `200` views w/ 180° flip) built a **`120.00 MB`** memory bank (`20,480 × 1,536` FP32 embeddings, **`90.0%` reduction**) in **`177.48 s` (`2m57s`)** (`7.55 s` extraction + `169.93 s` CUDA coreset) with **`0` NaN/Inf**, **`0` threshold ties**, and **`48.97 ms/image`** validation latency (`48.08 ms/image` on the benchmark).

---

## 1. Frozen Methodology Integrity & Dataset Verification

- **DRAEM V2 Frozen Hashes:** **`13 / 13` verified intact** (`0` mismatches).
- **PatchCore Frozen Hashes:** **`11 / 11` verified intact** (`results/models/patchcore_frozen_metadata/patchcore_frozen_hashes.json`, `0` mismatches).
- **Cached Backbone Verified:** `wide_resnet50_2-95faca4d.pth` (`131.82 MB`).
- **Dataset Verification:** `dataset/Visa_20220922` — `manifests/train_100.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `train_50 ⊂ train_100 = True`, `train_100 ∩ val = 0`, identical to Module 1 Exp 2 and Module 2 Exp 2. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/patchcore_train_100/` (new & isolated; `patchcore_train_50` untouched).

---

## 2. Frozen PatchCore Configuration & Memory-Bank Statistics

Exact frozen methodology from Experiment 1 (`configs/patchcore.yaml`, `src/models/patchcore.py`, `run_official_patchcore_exp.py`): `wide_resnet50_2` (`IMAGENET1K_V1`, frozen `.eval()`), `layer2+layer3`, `3×3` avg pool (`32×32`, `1,536`-dim), `256×256` ImageNet-normalized, `augment_bank_with_180=true`, greedy k-center (`128`-dim random projection, `ratio=0.10`, `seed=42`, CUDA), exact `1`-NN L2 distance (`topk_d[:, 0]`), bilinear upsample, `gaussian_filter(sigma=4.0)`, `max` image score, `batch_size=8`, `num_workers=0`, zero synthetic training defects.

| Metric | Measured Value |
| --- | --- |
| Training Images / Effective Views (`×2` w/ 180° flip) | **`100` / `200`** |
| Feature Map Size / Embedding Dim | **`32 × 32`** (`1,024` patches/view) / **`1,536`** |
| Full Extracted Memory Bank | **`204,800`** patch embeddings (`torch.float32`, `1,200.0 MiB`) |
| Selected Coreset Bank (`ratio=0.10`) | **`20,480`** patch embeddings (**`90.0%` reduction**) |
| Coreset Device | `cuda:0` (`204,800 ≤ 300,000` threshold) |
| Saved `memory_bank.pt` File Size | **`120.00 MB`** |
| NaN / Inf Embeddings | **`0`** |
| Feature Extraction Duration | **`7.55 s`** |
| Greedy Coreset Duration | **`169.93 s`** |
| Total Fit Duration | **`177.48 s` (`2m57s`)** *(total wall w/ reload, val cal, syn eval, heatmaps: **`3m46s`**)* |
| Peak PyTorch VRAM (Fit: Alloc / Reserved) | **`1,847.1 MiB` / `2,344.0 MiB`** (`38.2%` of `6,143.5 MiB`) |
| Peak PyTorch VRAM (Val Inference: Alloc / Reserved) | **`952.3 MiB` / `1,208.0 MiB`** |
| `nvidia-smi` Snapshot (post-fit) / Max Temp / Peak RAM | `647.0 MiB` / **`62.0 °C`** / **`11.25 / 15.23 GB`** |

---

## 3. Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` Normal)

- Disk reload check (`PatchCore.load_bank("memory_bank.pt")`): **PASS** (`train_manifest` metadata matched; `0` NaN/Inf).
- Scale note: unbounded 1-NN L2 distances (`[0, ∞)`), quantile-matched to DRAEM (`q=0.95` image, `q=0.995` pixel).

| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** *(L2 dist)* | **`1.738531`** |
| **`pixel_threshold`** *(L2 dist)* | **`1.494314`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `1.333368 / 1.537327 ± 0.103256 / 1.526955 / 1.738531 / 1.832306 / 2.004238` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Anomaly Map Shape | `[256, 256]` |
| Mean Inference Latency (`CUDA`, `val.csv`) | **`48.97 ms / image`** *(benchmark pass: **`48.08 ms / image`**)* |

*(Benign JPEG→PNG serialization note: `clean_check_score_mean` on saved benchmark PNGs was `1.548810` vs `1.537327` on direct JPGs, `Δ = +0.0115`.)*

---

## 4. Shared Synthetic Validation Benchmark (`visa_pcb1_synthetic_val_v1`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr | Syn Score Mean / Med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (`100` syn vs `100` clean) | `0.9367` | `0.9763` | `0.5392` | `0.8700` | `0.8912` | `2.6201 / 2.7249` |
| `structure_guided` (`100` syn vs `100` clean) | `0.8608` | `0.9962` | `0.7841` | `0.6000` | `0.9438` | `2.1141 / 1.8980` |
| **Macro Average (50 / 50)** | **`0.8987`** | **`0.9862`** | **`0.6617`** | **`0.7350`** | **`0.9175`** | — |

---

## 5. Objective Three-Model Comparison (`100` Images) & PatchCore Scaling (`50 → 100`)

| Metric | SG DRAEM V2 (`100`) | Random DRAEM V2 (`100`) | PatchCore (`100`) | PatchCore (`50`) | `PC 100 − 50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Macro Image AUROC** | **`0.9247`** | `0.8910` | `0.8987` | `0.8779` | **`+0.0208`** |
| **Macro Pixel AUROC** | `0.9526` | **`0.9863`** | `0.9862` | `0.9836` | **`+0.0026`** |
| **Macro Pixel AP** | **`0.8417`** | `0.8238` | `0.6617` | `0.6594` | **`+0.0023`** |
| **Macro Image Recall** (`q=0.95`) | **`0.8550`** | `0.6600` | `0.7350` | `0.7300` | **`+0.0050`** |
| **Macro Pixel Recall** (`q=0.995`) | `0.8982` | `0.8959` | **`0.9175`** | `0.9051` | **`+0.0124`** |
| `random_v2` ImgAUC / PxAP / ImgRec | `0.8798 / 0.7300 / 0.770` | **`0.9422 / 0.8241`** `/ 0.830` | `0.9367 / 0.5392 /` **`0.870`** | `0.9333 / 0.5387 / 0.870` | `+0.0034 / +0.0005 / 0.0` |
| `structure_guided` ImgAUC / PxAP / ImgRec | **`0.9696 / 0.9535 / 0.940`** | `0.8397 / 0.8235 / 0.490` | `0.8608 / 0.7841 / 0.600` | `0.8225 / 0.7802 / 0.590` | `+0.0383 / +0.0039 / +0.010` |
| Clean Score Mean / `img_thr` *(L2)* | *(prob)* | *(prob)* | `1.5373 / 1.7385` | `1.6072 / 1.7813` | `-0.0699 / -0.0427` |
| Fit / Train Time | `15m25s` | `15m48s` | **`2m57s` (`177.48 s`)** | `49.18 s` | **`+128.30 s` (`3.61×`)** |
| Latency (`val.csv`, `CUDA`) | `40.48 ms/img` | **`40.08 ms/img`** | `48.97 ms/img` | `31.34 ms/img` | **`+17.63 ms` (`+56.3%`)** |
| Saved Model / Bank Size | `324.69 MB` | `324.69 MB` | **`120.00 MB`** | `60.00 MB` | **`+60.00 MB` (`2.0×`)** |
| Peak PyTorch VRAM (Reserved) | `3,898.0 MiB` | `3,898.0 MiB` | **`2,344.0 MiB`** *(fit)* | `1,432.0 MiB` | `+912.0 MiB` |

### Objective Interpretation
- **Every PatchCore accuracy & recall metric improved monotonically (`50 → 100`),** with largest gain on `structure_guided` image AUROC (`+0.0383`) and tighter normal distances (`clean_score_mean: 1.6072 → 1.5373`).
- **Clear compute-scaling regression (expected for exact PatchCore):** Fit time jumped **`3.61×`** (`49.18 s → 177.48 s`, near-quadratic $O(N \cdot K)$ greedy coreset) and inference latency jumped **`+56.3%`** (`31.34 → 48.97 ms/img`, now slower than both DRAEM models at `~40 ms`).
- **Three-model picture at `100` images (synthetic val only):**
  - **SG DRAEM V2 (`100`)** led on **`macro_image_auroc` (`0.9247`), `macro_pixel_ap` (`0.8417`), `macro_image_recall` (`0.8550`), and `structure_guided` component defects (`0.9696 / 0.9535 / 0.940`)**.
  - **Random DRAEM V2 (`100`)** led on **`macro_pixel_auroc` (`0.9863`, edging PatchCore `0.9862`) and `random_v2` `pxAP`/`imgAUC` (`0.8241 / 0.9422`)**.
  - **PatchCore (`100`)** led on **`macro_pixel_recall` (`0.9175`), `random_v2` `imgRec` (`0.870`), fit speed (`2m57s`), and disk size (`120 MB`)**.

---

## 6. Visual Inspection, Limitations & Artifacts

- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/validation_heatmaps.png) (`vmin=1.01, vmax=2.51`) — visibly quieter clean normals (`clean_0000` `1.4302` vs `1.5108`, `clean_0078` `1.5318` vs `1.7128`); `transducer_damage` (`2.6309`), `irregular_poly` (`3.0399`), and `pin_bend` (`2.1236`) all detected cleanly above `img_thr=1.7385`; thin off-board scratch `random_v2_0000` (`1.4302`) still missed.
- **Limitations:** Synthetic validation only (`manifests/test.csv` untouched); ImageNet-1K pretraining advantage vs from-scratch DRAEM; `1`-NN (`topk_d[:, 0]`) per frozen `src/models/patchcore.py`; note for Exp 3 (`200` images, `409,600` patches > `300,000`): frozen `PatchCore.fit()` will switch automatically to CPU greedy coreset fallback.
- **Saved Artifacts (`results/models/patchcore_train_100/`):**
  - [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/memory_bank.pt) (`120.00 MB`)
  - [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/resolved_config.yaml) | [fit_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/fit_summary.json)
  - [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/validation_scores.csv)
  - [synthetic_val_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/synthetic_val_results.json) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/validation_heatmaps.png)

---

**Stopped after Module 3 Experiment 2 as instructed.** No PatchCore Experiment 3 (`200`), held-out test evaluation, or frontend/backend work has been started.
