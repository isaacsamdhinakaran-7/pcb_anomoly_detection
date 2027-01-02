# Module 3 — Completion Report: PatchCore Baseline (50 / 100 / 200 / 804 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **MODULE 3 COMPLETE — 4 / 4 OFFICIAL EXPERIMENTS PASSED (`0` NaN/Inf, `0` Threshold Ties, Exact Disk Reload)**  
**Held-Out Test Dataset (`manifests/test.csv`):** **COMPLETELY UNTOUCHED**

---

## Executive Summary

All four official **Module 3 (PatchCore Baseline)** experiments (`50`, `100`, `200`, `804` normal VisA `pcb1` training images) are complete under identical frozen feature/coreset/scoring settings (`wide_resnet50_2` `IMAGENET1K_V1`, `layer2+layer3`, `256×256` ImageNet norm, `3×3` avg pool, `32×32` grid, `1,536`-dim bank, `augment_bank_with_180=true`, `proj_dim=128`, `coreset_sampling_ratio=0.10`, greedy k-center, `seed=42`, exact `1`-NN L2, bilinear upsample, `gaussian_filter(sigma=4.0)`, max image score, FP32):

- **Total Module 3 fit duration (all 4 runs combined):** **`1,669.22 s` (`27m49s`)** *(vs `~28.8 hrs` projected under the original CPU fallback for Exps 3+4)*.
- **Strict monotonic scaling on every macro metric, recall, and clean tightness metric (`50 → 100 → 200 → 804`):**
  - **`macro_image_auroc`:** **`0.8779 → 0.8987 → 0.9151 → 0.9369`** (`+0.0590`)
  - **`macro_pixel_auroc`:** **`0.9836 → 0.9862 → 0.9878 → 0.9903`** (`+0.0067`)
  - **`macro_pixel_ap`:** **`0.6594 → 0.6617 → 0.6632 → 0.6683`** (`+0.0089`)
  - **`macro_image_recall`:** **`0.7300 → 0.7350 → 0.7700 → 0.8250`** (`+0.0950`)
  - **`macro_pixel_recall`:** **`0.9051 → 0.9175 → 0.9251 → 0.9451`** (`+0.0400`)
  - **`clean_score_mean`:** **`1.6072 → 1.5373 → 1.4667 → 1.3480`** (`-16.1%`)
- **Scaling cost (`50 → 804`):** Inference latency scaled nearly linearly with coreset bank size (`31.34 → 48.97 → 93.61 → 370.93 ms/img`, **`11.8×`** increase), and total deployed footprint scaled from **`191.82 MB` → `1,096.62 MB`** (`+131.82 MB` cached `wide_resnet50_2` backbone).

> **Scientific Disclaimer:** Metrics below are measured on the frozen synthetic validation benchmark (`visa_pcb1_synthetic_val_v1`) and clean normal validation split (`manifests/val.csv`). True real-defect accuracy requires one final frozen evaluation on `manifests/test.csv`.

---

## 1. PatchCore Scaling Graph

![Module 3 PatchCore Scaling](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module3_patchcore_scaling_comparison.png)

*(Source: [module3_patchcore_scaling_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module3_patchcore_scaling_comparison.png))*

---

## 2. Complete Cross-Experiment Tables (`50 / 100 / 200 / 804`)

### 2.1 Synthetic Validation Metrics (`visa_pcb1_synthetic_val_v1`)

| Exp | Train | Coreset (`K × 1,536`) | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Img Rec | Px Rec | `random_v2` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) | `structure_guided` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1** | `50` | `10,240 × 1,536` | `0.6594` | `0.8779` | `0.9836` | `0.7300` | `0.9051` | `0.5387 / 0.9333 / 0.9713 / 0.870 / 0.8873` | `0.7802 / 0.8225 / 0.9959 / 0.590 / 0.9229` |
| **2** | `100` | `20,480 × 1,536` | `0.6617` | `0.8987` | `0.9862` | `0.7350` | `0.9175` | `0.5392 / 0.9367 / 0.9763 / 0.870 / 0.8912` | `0.7841 / 0.8608 / 0.9962 / 0.600 / 0.9438` |
| **3** | `200` | `40,960 × 1,536` | `0.6632` | `0.9151` | `0.9878` | `0.7700` | `0.9251` | `0.5381 / 0.9371 / 0.9790 / 0.890 / 0.8975` | `0.7883 / 0.8930 / 0.9965 / 0.650 / 0.9528` |
| **4** | **`804`** | **`164,659 × 1,536`** | **`0.6683`** | **`0.9369`** | **`0.9903`** | **`0.8250`** | **`0.9451`** | **`0.5439 / 0.9464 / 0.9835 / 0.900 / 0.9197`** | **`0.7928 / 0.9275 / 0.9971 / 0.750 / 0.9706`** |

### 2.2 Clean Calibration, Compute, Memory & Engineering Provenance

| Exp | Train | Impl (`cuda:0`) | Fit Time | Bank / Deployed | `img_thr` / `px_thr` | Clean Mean ± Std | Ties | Latency (`val.csv`) | Fit Peak `nvidia-smi` / Temp / RAM | NaN |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: |
| **1** | `50` | `orig` (`cdist`) | `49.18 s` | `60.00 / 191.82 MB` | `1.7813 / 1.5691` | `1.6072 ± 0.1074` | `0` | **`31.34 ms`** | `519 MiB / 56 °C / 12.72 G` | `0` |
| **2** | `100` | `orig` (`cdist`) | `177.48 s` | `120.00 / 251.82 MB` | `1.7385 / 1.4943` | `1.5373 ± 0.1033` | `0` | `48.97 ms` | `647 MiB / 62 °C / 11.25 G` | `0` |
| **3** | `200` | Option A (`sqnorm_gemm`) | `106.89 s` | `240.00 / 371.82 MB` | `1.6710 / 1.4336` | `1.4667 ± 0.0926` | `0` | `93.61 ms` | `1,201 MiB / 64 °C / 10.34 G` | `0` |
| **4** | `804` | Option A (`sqnorm_gemm`) | `1,335.67 s` | `964.80 / 1,096.62 MB` | `1.4860 / 1.3260` | `1.3480 ± 0.0864` | `0` | `370.93 ms` | `2,409 MiB / 65 °C / 12.03 G` | `0` |

---

## 3. Key Scientific & Engineering Findings

1. **Streaming Option A resolved both memory and runtime blockers with zero methodological compromise:** Verified **`100.00%` exact `blake2b` row-set match** on `train_50` (`10,240/10,240`) and `train_100` (`20,480/20,480`) with `0.0` validation score/map/threshold diff ([PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md)). Delivered **`56.4×` faster fit** on Exp 3 (`106.89 s` vs `100.5 min`) and **`73.0×` faster fit** on Exp 4 (`22.26 min` vs `27.08 hrs` / `19.63 GiB` OOM).
2. **Main accuracy gain came from `structure_guided` component defects (`+0.1050` `sg.imgAUC`, `+16.0 pp` `sg.imgRec`)** while `random_v2` `pxAP` plateaued flat (`0.5387 → 0.5439`, tiny `-0.0011` non-monotonic blip at `200`).
3. **Why PatchCore's `macro_pixel_ap` (`0.6683`) trailed its `macro_pixel_auroc` (`0.9903`):**
   - `3×3` avg-pooled `32×32` patch descriptors + `sigma=4.0` Gaussian smoothing produce soft, widened localization halos around defects (high ranking against background, lower tight-mask precision) and miss thin off-board mat scratches (`random_v2_0000`).
4. **Severe inference-cost scaling on real-time hardware:** Unlike DRAEM V2 (constant `~40 ms/img`, `324.69 MB`), PatchCore's exact `1`-NN L2 inference scales linearly with memory bank size — **`370.93 ms/img` (`~2.7 FPS`)** and **`1,096.62 MB`** at `804` images, which will be noticeably slower on the CPU-only / iGPU Dell Latitude 7430 laptop unless approximated or run at smaller bank sizes.

---

## 4. Artifact Verification Checklist

| Exp | `memory_bank.pt` | Calibration JSON | Individual Report |
| --- | --- | --- | --- |
| **1 (`50`)** | [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/memory_bank.pt) (`60.00 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/validation_calibration.json) | [MODULE_3_EXPERIMENT_1_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_3_EXPERIMENT_1_REPORT.md) |
| **2 (`100`)** | [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/memory_bank.pt) (`120.00 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_100/validation_calibration.json) | [MODULE_3_EXPERIMENT_2_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_3_EXPERIMENT_2_REPORT.md) |
| **3 (`200`)** | [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_200/memory_bank.pt) (`240.00 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_200/validation_calibration.json) | [MODULE_3_EXPERIMENT_3_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_3_EXPERIMENT_3_REPORT.md) |
| **4 (`804`)** | [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_full/memory_bank.pt) (`964.80 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_full/validation_calibration.json) | [MODULE_3_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_3_EXPERIMENT_4_REPORT.md) |

*(Note: All `13/13` DRAEM V2 frozen hashes, `11/11` original PatchCore frozen hashes, and `2/2` Option A streaming hashes verified intact; `manifests/test.csv` untouched.)*
