# Module 1 — V2 Completion Report: Structure-Guided DRAEM (50 / 100 / 200 / 804 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **MODULE 1 COMPLETE — 4 / 4 OFFICIAL EXPERIMENTS PASSED (64 / 64 Eligible Checkpoints, 0 NaN/Inf)**  
**Held-Out Test Dataset (`manifests/test.csv`):** **COMPLETELY UNTOUCHED**

---

## Executive Summary

All four official **Module 1 (Structure-Guided DRAEM V2, pure FP32)** experiments completed under the exact frozen methodology documented in [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (`13 / 13` SHA-256 hashes verified intact, `0` mismatches):

- **Total eligible candidates across Module 1:** **`64 / 64` (`100%`)** (`16 / 16` per run; `0` collapsed, `0` exact-zero, `0` NaN/Inf).
- **Total official training time (all 4 runs combined):** **`8,694.17 s` (`2h24m54s`)** *(pure training loops, excluding selection/calibration)*.
- **Clean monotonic scaling on primary & ranking metrics** (`50 → 100 → 200 → 804`):
  - **`macro_pixel_ap`:** **`0.7844 → 0.8417 → 0.8476 → 0.8967`** (`+0.1123`)
  - **`macro_image_auroc`:** **`0.9046 → 0.9247 → 0.9451 → 0.9717`** (`+0.0671`)
  - **`macro_pixel_recall`:** **`0.8644 → 0.8982 → 0.9019 → 0.9329`** (`+0.0685`)
  - **`clean_recon_ssim`:** **`0.36470 → 0.34720 → 0.32887 → 0.30305`** (`-0.06165`)
  - **`clean_recon_l2`:** **`0.00505 → 0.00413 → 0.00348 → 0.00244`** (`-51.7%`)
  - **`clean_score_mean`:** **`0.3304 → 0.2854 → 0.2678 → 0.1817`** (`-45.0%`)

> **Important Scientific Disclaimer:** Every metric in this report is measured on the frozen **synthetic validation benchmark** (`visa_pcb1_synthetic_val_v1`) and clean normal validation split (`manifests/val.csv`). These results **do NOT establish real VisA `pcb1` defect-detection accuracy**. True real-defect comparisons require completing **Module 2 (Random DRAEM V2)** and **Module 3 (PatchCore)** before unfreezing `manifests/test.csv` for one final, unbiased evaluation.

---

## 1. Comparative Scaling Graph

![Module 1 V2 Scaling Comparison](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module1_v2_scaling_comparison.png)

*(Source file: [module1_v2_scaling_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module1_v2_scaling_comparison.png))*

---

## 2. Complete Cross-Experiment Comparison Tables

### 2.1 Primary Synthetic Validation Metrics (Macro 50 / 50 & Per-Strategy)

| Exp | Train Size | Eligible | Selected Ckpt | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Macro Img Rec (`q=0.95`) | Macro Px Rec (`q=0.995`) | `random_v2` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) | `structure_guided` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) |
| --- | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1** | `50` | `16/16` | Ep `40` `bn_recal` | `0.7844` | `0.9046` | `0.9539` | `0.7500` | `0.8644` | `0.6536 / 0.8522 / 0.9098 / 0.620 / 0.7574` | `0.9152 / 0.9570 / 0.9980 / 0.880 / 0.9715` |
| **2** | `100` | `16/16` | Ep `40` `bn_recal` | `0.8417` | `0.9247` | `0.9526` | `0.8550` | `0.8982` | `0.7300 / 0.8798 / 0.9058 / 0.770 / 0.8058` | `0.9535 / 0.9696 / 0.9994 / 0.940 / 0.9907` |
| **3** | `200` | `16/16` | Ep `35` `bn_recal` | `0.8476` | `0.9451` | `0.9584` | `0.8200` | `0.9019` | `0.7253 / 0.8990 / 0.9170 / 0.700 / 0.8069` | `0.9698 / 0.9912 / 0.9998 / 0.940 / 0.9969` |
| **4** | **`804`** | **`16/16`** | **Ep `35` `raw`** | **`0.8967`** | **`0.9717`** | **`0.9690`** | **`0.9400`** | **`0.9329`** | **`0.8065 / 0.9438 / 0.9382 / 0.880 / 0.8658`** | **`0.9869 / 0.9995 / 0.9999 / 1.000 / 1.0000`** |

### 2.2 Reconstruction Quality, Clean Calibration & Numerical Diagnostics

| Exp | Train Size | Clean Recon `L2` | Clean Recon `SSIM` | Clean Score Mean ± Std | `image_thr` (`q=0.95`) | `pixel_thr` (`q=0.995`) | Img Ties | Exact Zero | Max BN Var | Border Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `50` | `0.00505` | `0.36470` | `0.3304 ± 0.0757` | `0.461971` | `0.253989` | `0` | `0.0` | `5.91` | `0.58` |
| **2** | `100` | `0.00413` | `0.34720` | `0.2854 ± 0.0893` | `0.418477` | `0.208187` | `0` | `0.0` | `4.89` | `0.55` |
| **3** | `200` | `0.00348` | `0.32887` | `0.2678 ± 0.0996` | `0.497516` | `0.171789` | `0` | `0.0` | `6.15` | `0.57` |
| **4** | **`804`** | **`0.00244`** | **`0.30305`** | **`0.1817 ± 0.0942`** | **`0.381464`** | **`0.091470`** | **`0`** | **`0.0`** | **`51.86`** | **`0.55`** |

### 2.3 Compute, Runtime, Memory & Stability

| Exp | Train Size | Train Duration | Mean s/Epoch | Infer Latency (ms/img) | Peak Alloc / Resv VRAM (MiB) | Peak `nvidia-smi` (MiB) | Max Temp (°C) | Peak RAM (GB) | NaN / Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `50` | `13m49s` (`829.36 s`) | `20.73` | `43.59` | `3,112.5` / `3,902.0` | `3,993.0` | `63.0` | `11.82` | **`0`** |
| **2** | `100` | `15m25s` (`924.67 s`) | `23.12` | `40.48` | `3,114.5` / `3,898.0` | `3,989.0` | `64.0` | `11.62` | **`0`** |
| **3** | `200` | `25m45s` (`1,544.60 s`) | `38.61` | `40.18` | `3,114.5` / `3,898.0` | `3,989.0` | `65.0` | `11.55` | **`0`** |
| **4** | `804` | `1h29m56s` (`5,395.54 s`) | `134.89` | `39.95` | `3,110.8` / `3,898.0` | `3,989.0` | `65.0` | `13.42` | **`0`** |
| **Total** | — | **`2h24m54s` (`8,694.17 s`)** | — | `39.95–43.59` | flat `~3.81 GiB` | flat `~3.90 GiB` | `≤ 65.0 °C` | `≤ 13.42 / 15.23` | **`0`** |

---

## 3. Low-Data Scaling Behavior & Non-Monotonic Trends

### Key Scaling Takeaways
1. **Strongest jump occurs at low-data doubling (`50 → 100`):** Doubling from `50` to `100` normal images produced **`+0.0573` macro pixel AP** (`0.7844 → 0.8417`) — over half of the entire `50 → 804` gain (`+0.1123`) — demonstrating that structure-guided DRAEM extracts strong synthetic-defect performance even in severe low-data regimes.
2. **Diminishing returns in ranking between `100 → 200`, renewed surge at `804`:** From `100 → 200`, `macro_pixel_ap` rose modestly (`+0.0059`), while `macro_image_auroc` rose steadily (`+0.0204`) and reconstruction quality sharpened (`SSIM -0.01833`). Scaling `4×` to `804` drove a large further jump in both OOD `random_v2` (`pxAP +0.0812`, `imgRec +0.180`) and `structure_guided` (`pxAP 0.9869`, `imgRec 1.000`, `pxRec 1.000`).
3. **Checkpoint-selection maturity:** Both `50` and `100` peaked at the final epoch (`Ep 40 bn_recal`), while `200` and `804` peaked slightly earlier (`Ep 35 bn_recal` and `Ep 35 raw`, respectively), confirming that `40` epochs captures full convergence without overfitting collapse.
4. **Hardware efficiency:** Dedicated VRAM stayed completely flat at **`3,898–3,902 MiB`** (`63.5%` of `6,143.5 MiB`) regardless of dataset size, and CUDA inference latency stayed virtually constant at **`39.95–43.59 ms / image`** (`~23–25 FPS`).

### Explicitly Documented Non-Monotonic Trends & Anomalies
1. **`macro_pixel_auroc` (`50 → 100`):** Slight dip `0.9539 → 0.9526` (`Δ = -0.0013`), driven by `random_v2` pixel AUROC (`0.9098 → 0.9058`), before climbing to `0.9584` (`200`) and `0.9690` (`804`).
2. **`random_v2` `pixel_ap` (`100 → 200`):** Slight dip `0.7300 → 0.7253` (`Δ = -0.0047`), offset by `structure_guided` (`0.9535 → 0.9698`) so `macro_pixel_ap` stayed strictly monotonic.
3. **`macro_image_recall` @ clean `q=0.95` threshold (`100 → 200`):** Dip `0.8550 → 0.8200` (`Δ = -0.0350`), driven by `random_v2` image recall (`0.770 → 0.700`). This was caused by slightly wider clean-score tail variance in Exp 3 (`std=0.09964` vs `0.08927`), pushing `image_threshold` up to `0.497516` even as ranking AUROC improved (`0.9247 → 0.9451`). Exp 4 resolved this (`img_thr = 0.381464`, `macro_image_recall = 0.9400`).
4. **BatchNorm variance behavior:**
   - In Exp 3 (`200`), a transient Ep 15 BN-variance jump (`7.47`) dropped raw Ep 15 `pxAP` to `0.3521`; training-only `bn_recal` rescued it to `0.7734`.
   - In Exp 4 (`804`), `disc_max_bn_var` jumped at Ep 26 (`9.71 → 51.51`, peaking `53.78` at Ep 28) yet caused **no** collapse or underflow under pure FP32 (`exact_zero = 0.0`, `raw Ep 35 = 0.8967`). Thus, elevated `running_var` alone does not imply FP32 collapse — AMP rounding/underflow was the decisive amplifier in V1.
5. **Isolated off-board scratch blind spot:** Across all four experiments, `random_v2_0000` (a thin white scratch on the dark foam outside the PCB) scored near `clean_0000` (`0.0823` vs `0.0821` in Exp 4). Comparing Module 1 vs **Module 2 (Random DRAEM V2)** on held-out real PCB defects will directly test whether structure-guided focus helps or hurts real defect recall.

---

## 4. Official Artifact & Report Verification Checklist

| Exp | `best_validated.pt` | Calibration JSON | Selection JSON | Summary JSON | Individual Report |
| --- | --- | --- | --- | --- | --- |
| **1 (`50`)** | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_calibration.json) | [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/selection_results.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/train_summary.json) | [MODULE_1_V2_EXPERIMENT_1_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_1_REPORT.md) |
| **2 (`100`)** | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_calibration.json) | [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/selection_results.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/train_summary.json) | [MODULE_1_V2_EXPERIMENT_2_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_2_REPORT.md) |
| **3 (`200`)** | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_calibration.json) | [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/selection_results.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/train_summary.json) | [MODULE_1_V2_EXPERIMENT_3_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_3_REPORT.md) |
| **4 (`804`)** | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_calibration.json) | [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/selection_results.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/train_summary.json) | [MODULE_1_V2_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_4_REPORT.md) |

*(All original V1 AMP runs, stability ablations, V2 confirmation runs, frozen benchmark, and `manifests/test.csv` remain preserved untouched.)*

---

## 5. Readiness for Module 2 — Random DRAEM V2

Module 1 is complete and **ready to proceed to Module 2 (Random DRAEM V2)** using the exact same frozen pipeline for a strictly fair controlled comparison (`synthetic_mode: random_v2` as the sole intended experimental difference):

- **Config ready & SHA-256 verified:** [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml) (`f4c0cc6c...`).
- **Runner ready:** `run_official_v2_exp.py` with identical 16-candidate frozen selection (`8 raw + 8 bn_recal`), clean-only calibration (`q=0.95`, `q=0.995`), and `--stream-accum` (required for `train_full` RAM safety on 16 GB RAM, also safe for `50/100/200`).
- **Sequential runs planned for Module 2:**
  1. `draem_random_v2_fp32_train_50` (`~14–16 min` + selection)
  2. `draem_random_v2_fp32_train_100` (`~15–17 min` + selection)
  3. `draem_random_v2_fp32_train_200` (`~25–27 min` + selection)
  4. `draem_random_v2_fp32_train_full` (`~1h 30m` + `~21 min` selection)
  - *Estimated total Module 2 wall time (incl. selection): `~3h 05m – 3h 25m`.*
- **Disk check:** `>319 GB` free (4 Random runs need `~13.5 GB` total).
- **Strict isolation preserved:** `manifests/test.csv` remains untouched until **all** Module 1, Module 2, and Module 3 (PatchCore) models are trained, selected, and frozen.

---

**STOPPED as instructed after generating both [MODULE_1_V2_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_4_REPORT.md) and [MODULE_1_V2_COMPLETION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_COMPLETION_REPORT.md).** No Random DRAEM, PatchCore, or held-out test evaluation has been started.
