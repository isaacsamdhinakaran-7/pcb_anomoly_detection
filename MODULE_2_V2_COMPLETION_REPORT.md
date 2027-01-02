# Module 2 — V2 Completion Report: Random DRAEM V2 & Complete 8-Model DRAEM V2 Comparison

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **MODULE 2 COMPLETE — 4 / 4 RANDOM V2 EXPERIMENTS PASSED | ALL 8 / 8 OFFICIAL DRAEM V2 RUNS PASSED (`128 / 128` Eligible Checkpoints, `0` NaN/Inf)**  
**Held-Out Test Dataset (`manifests/test.csv`):** **COMPLETELY UNTOUCHED**

---

## Executive Summary

All four official **Module 2 (Random DRAEM V2, pure FP32)** experiments completed under the exact frozen methodology in [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (`13 / 13` SHA-256 hashes verified intact, `0` mismatches). Together with **Module 1 (Structure-Guided DRAEM V2)**, the full controlled **8-model DRAEM V2 matrix** is complete:

- **Total eligible candidates (Module 1 + Module 2):** **`128 / 128` (`100%`)** (`0` collapsed, `0` NaN/Inf, `0` exact-zero probabilities, `0` calibration threshold ties).
- **Total pure training time:** Module 2 = **`8,915.25 s` (`2h28m35s`)**; Modules 1 + 2 combined = **`17,609.42 s` (`4h53m29s`)**.
- **Controlled fairness:** YAML diff (`28` keys) confirmed **only `3` intended differences** (`experiment_name`, `synthetic_mode`, `output_dir`). Identical `train_50/100/200/full.csv`, `val.csv`, `seed=42`, architecture, FP32, `BS=4×2=8`, Adam/MultiStepLR, Focal/L2/SSIM losses, 16-candidate frozen selection, and clean-only threshold calibration (`q=0.95`, `q=0.995`).
- **Central Synthetic-Validation Finding (Objective & Nuanced):**
  - **Random DRAEM V2** achieved higher **`macro_pixel_auroc`** at **all `4` sizes** (`0.9657, 0.9863, 0.9896, 0.9990` vs SG `0.9539, 0.9526, 0.9584, 0.9690`) and higher **`macro_pixel_ap`** at `50, 200, 804` (`0.7898, 0.8692, 0.9391` vs SG `0.7844, 0.8476, 0.8967`).
  - **Structure-Guided DRAEM V2** achieved higher **`macro_image_auroc`** at **all `4` sizes** (`0.9046, 0.9247, 0.9451, 0.9717` vs Random `0.8488, 0.8910, 0.9189, 0.9615`) and higher **`macro_image_recall`** at **all `4` sizes** (`0.750, 0.855, 0.820, 0.940` vs Random `0.615, 0.660, 0.720, 0.840`), with its **largest advantage in low-data regimes** (`50` images: `+0.0558` `imgAUC`, `+13.5 pp` macro `imgRec`, **`+42.0 pp`** `sg` `imgRec`) narrowing smoothly by `804` images (`+0.0102` `imgAUC`).

> **Critical Scientific Disclaimer:** All metrics below are measured strictly on the **synthetic validation benchmark** (`visa_pcb1_synthetic_val_v1`) and clean normal validation split (`manifests/val.csv`). They **do NOT establish real VisA `pcb1` defect-detection accuracy**. True real-defect comparisons require completing **Module 3 (PatchCore)** and then running **one** frozen, unbiased evaluation on `manifests/test.csv`.

---

## 1. Comparative Scaling Graph (`Structure-Guided V2` vs `Random V2`)

![Modules 1 and 2 Comparison](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module2_v2_sg_vs_random_comparison.png)

*(Source: [module2_v2_sg_vs_random_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/module2_v2_sg_vs_random_comparison.png))*

---

## 2. Complete 8-Model Comparison Tables (`visa_pcb1_synthetic_val_v1` & `manifests/val.csv`)

### 2.1 Macro Synthetic Validation Metrics (50 / 50 Balanced Average)

| Mode | Train Size | Elig | Selected Ckpt | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Macro Img Rec (`q=0.95`) | Macro Px Rec (`q=0.995`) |
| --- | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Structure-Guided V2** | `50` | `16/16` | Ep `40` `bn_recal` | `0.7844` | **`0.9046`** | `0.9539` | **`0.7500`** | **`0.8644`** |
| **Random V2** | `50` | `16/16` | Ep `40` `bn_recal` | **`0.7898`** | `0.8488` | **`0.9657`** | `0.6150` | `0.8556` |
| **Structure-Guided V2** | `100` | `16/16` | Ep `40` `bn_recal` | **`0.8417`** | **`0.9247`** | `0.9526` | **`0.8550`** | **`0.8982`** |
| **Random V2** | `100` | `16/16` | Ep `35` `bn_recal` | `0.8238` | `0.8910` | **`0.9863`** | `0.6600` | `0.8959` |
| **Structure-Guided V2** | `200` | `16/16` | Ep `35` `bn_recal` | `0.8476` | **`0.9451`** | `0.9584` | **`0.8200`** | `0.9019` |
| **Random V2** | `200` | `16/16` | Ep `35` `bn_recal` | **`0.8692`** | `0.9189` | **`0.9896`** | `0.7200` | **`0.9301`** |
| **Structure-Guided V2** | `804` | `16/16` | Ep `35` `raw` | `0.8967` | **`0.9717`** | `0.9690` | **`0.9400`** | `0.9329` |
| **Random V2** | `804` | `16/16` | Ep `40` `raw` | **`0.9391`** | `0.9615` | **`0.9990`** | `0.8400` | **`0.9818`** |

### 2.2 Per-Strategy Breakdown (`random_v2` vs `structure_guided` Synthetic Defects)

| Mode | Train Size | `random_v2` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) | `structure_guided` (PxAP / ImgAUC / PxAUC / ImgRec / PxRec) |
| --- | ---: | --- | --- |
| **SG V2** | `50` | `0.6536 / 0.8522 / 0.9098 / 0.620 / 0.7574` | `0.9152 / 0.9570 / 0.9980 / 0.880 / 0.9715` |
| **Random V2** | `50` | `0.7854 / 0.9186 / 0.9488 / 0.770 / 0.8469` | `0.7942 / 0.7790 / 0.9825 / 0.460 / 0.8643` |
| **SG V2** | `100` | `0.7300 / 0.8798 / 0.9058 / 0.770 / 0.8058` | `0.9535 / 0.9696 / 0.9994 / 0.940 / 0.9907` |
| **Random V2** | `100` | `0.8241 / 0.9422 / 0.9832 / 0.830 / 0.8844` | `0.8235 / 0.8397 / 0.9894 / 0.490 / 0.9074` |
| **SG V2** | `200` | `0.7253 / 0.8990 / 0.9170 / 0.700 / 0.8069` | `0.9698 / 0.9912 / 0.9998 / 0.940 / 0.9969` |
| **Random V2** | `200` | `0.8751 / 0.9548 / 0.9944 / 0.850 / 0.9431` | `0.8634 / 0.8830 / 0.9848 / 0.590 / 0.9171` |
| **SG V2** | `804` | `0.8065 / 0.9438 / 0.9382 / 0.880 / 0.8658` | `0.9869 / 0.9995 / 0.9999 / 1.000 / 1.0000` |
| **Random V2** | `804` | `0.9559 / 0.9733 / 0.9992 / 0.910 / 0.9860` | `0.9224 / 0.9496 / 0.9989 / 0.770 / 0.9776` |

### 2.3 Reconstruction, Clean Calibration, Compute & Hardware Resources

| Mode | Size | Clean `L2` / `SSIM` | Score Mean ± Std | `img_thr` / `px_thr` | Ties | BN Var | Train Time | Latency | Resv / SMI VRAM | Temp / Peak RAM | NaN |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| **SG V2** | `50` | `0.00505 / 0.36470` | `0.3304 ± 0.0757` | `0.4620 / 0.2540` | `0` | `5.91` | `13m49s` | `43.59 ms` | `3,902 / 3,993` | `63 °C / 11.82 G` | `0` |
| **Random V2** | `50` | `0.00516 / 0.36893` | `0.3050 ± 0.0817` | `0.4860 / 0.2403` | `0` | `5.03` | `10m15s` | `40.51 ms` | `3,902 / 3,993` | `64 °C / 11.82 G` | `0` |
| **SG V2** | `100` | `0.00413 / 0.34720` | `0.2854 ± 0.0893` | `0.4185 / 0.2082` | `0` | `4.89` | `15m25s` | `40.48 ms` | `3,898 / 3,989` | `64 °C / 11.62 G` | `0` |
| **Random V2** | `100` | `0.00429 / 0.35094` | `0.2907 ± 0.0929` | `0.5093 / 0.2100` | `0` | `11.34` | `15m48s` | `40.08 ms` | `3,898 / 3,989` | `66 °C / 13.24 G` | `0` |
| **SG V2** | `200` | `0.00348 / 0.32887` | `0.2678 ± 0.0996` | `0.4975 / 0.1718` | `0` | `6.15` | `25m45s` | `40.18 ms` | `3,898 / 3,989` | `65 °C / 11.55 G` | `0` |
| **Random V2** | `200` | `0.00327 / 0.32527` | `0.2766 ± 0.1227` | `0.5295 / 0.1994` | `0` | `8.85` | `26m09s` | `43.82 ms` | `3,898 / 3,989` | `65 °C / 12.47 G` | `0` |
| **SG V2** | `804` | `0.00244 / 0.30305` | `0.1817 ± 0.0942` | `0.3815 / 0.0915` | `0` | `51.86` | `1h29m56s` | `39.95 ms` | `3,898 / 3,989` | `65 °C / 13.42 G` | `0` |
| **Random V2** | `804` | `0.00235 / 0.30213` | `0.2426 ± 0.1298` | `0.4896 / 0.1596` | `0` | `15.80` | `1h36m24s` | `40.51 ms` | `3,898 / 3,989` | `64 °C / 13.05 G` | `0` |

---

## 3. Objective Analysis of Low-Data Scaling & Differences

1. **Random V2 scaling (`50 → 100 → 200 → 804`) is strictly monotonic on every primary metric, recall, and reconstruction loss:**
   - `macro_pixel_ap`: **`0.7898 → 0.8238 → 0.8692 → 0.9391`** (`+0.1493`)
   - `macro_image_auroc`: **`0.8488 → 0.8910 → 0.9189 → 0.9615`** (`+0.1127`)
   - `macro_pixel_auroc`: **`0.9657 → 0.9863 → 0.9896 → 0.9990`** (`+0.0333`)
   - `macro_image_recall`: **`0.6150 → 0.6600 → 0.7200 → 0.8400`** (`+0.2250`)
   - `macro_pixel_recall`: **`0.8556 → 0.8959 → 0.9301 → 0.9818`** (`+0.1262`)
   - `clean_recon_ssim`: **`0.36893 → 0.35094 → 0.32527 → 0.30213`** (`-0.06680`)
   - `clean_recon_l2`: **`0.00516 → 0.00429 → 0.00327 → 0.00235`** (`-54.5%`)
2. **Why Random V2 led on pixel metrics while Structure-Guided V2 led on image metrics:**
   - On `random_v2` synthetic defects (unconstrained, covering both PCB and foam background), `SG` never places defects off-board, giving `Random` a `+0.094` to `+0.149` `r.pixel_ap` edge across all `4` sizes. At `804` images, `Random` also closed much of the gap on `structure_guided` pixels (`sg.pxAP = 0.9224`, `sg.pxAUC = 0.9989`), lifting `macro_pixel_ap` to **`0.9391`** vs `SG` `0.8967`.
   - Conversely, **`Structure-Guided` produced cleaner normal-score calibration at EVERY size** (lower `clean_score_std` and lower `image_threshold`, e.g., `0.3815` vs `0.4896` at `804`) and dramatically higher **image-level recall on PCB component defects** (`sg.imgRec`: **`+42 pp`** at `50`, **`+45 pp`** at `100`, **`+35 pp`** at `200`, **`+23 pp`** at `804`), led by `pin_bend` where Random scored `0.4007 / 0.4067 / 0.4375 / 0.6282` vs SG `0.5959 / 0.7145 / 0.7662 / 0.8503`.
3. **Minor non-monotonic trends documented across Module 2:**
   - `structure_guided` pixel AUROC dipped slightly `100 → 200` (`0.9894 → 0.9848`, before hitting `0.9989` at `804`).
   - `disc_max_bn_var` was non-monotonic (`5.03 → 11.34 → 8.85 → 15.80`).
   - `image_threshold` rose `50 → 100 → 200` (`0.4860 → 0.5093 → 0.5295`) before dropping at `804` (`0.4896`), while `clean_score_std` widened monotonically (`0.0817 → 0.0929 → 0.1227 → 0.1298`).
4. **Why both variants matter:** Real VisA `pcb1` defects occur on the PCB components themselves (`bent` pins, `melt` solder, `missing` components, surface `scratch`). Synthetic validation cannot tell us which model generalizes best to **real** defects — only the frozen held-out test evaluation on `manifests/test.csv` can!

---

## 4. Verification Checklist — All 8 Official DRAEM V2 Models

| # | Model | `best_validated.pt` | Calibration JSON | Individual Report |
| ---: | --- | --- | --- | --- |
| 1 | `SG 50` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_calibration.json) | [MODULE_1_V2_EXPERIMENT_1_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_1_REPORT.md) |
| 2 | `SG 100` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_calibration.json) | [MODULE_1_V2_EXPERIMENT_2_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_2_REPORT.md) |
| 3 | `SG 200` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_calibration.json) | [MODULE_1_V2_EXPERIMENT_3_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_3_REPORT.md) |
| 4 | `SG 804` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_calibration.json) | [MODULE_1_V2_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_EXPERIMENT_4_REPORT.md) |
| 5 | `Random 50` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/validation_calibration.json) | [MODULE_2_V2_EXPERIMENT_1_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_EXPERIMENT_1_REPORT.md) |
| 6 | `Random 100` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/validation_calibration.json) | [MODULE_2_V2_EXPERIMENT_2_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_EXPERIMENT_2_REPORT.md) |
| 7 | `Random 200` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/validation_calibration.json) | [MODULE_2_V2_EXPERIMENT_3_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_EXPERIMENT_3_REPORT.md) |
| 8 | `Random 804` | [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/best_validated.pt) (`324.69 MB`) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/validation_calibration.json) | [MODULE_2_V2_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_EXPERIMENT_4_REPORT.md) |

*(All 8 models verified present on disk, `324.69 MB` each, zero NaN/Inf, zero exact-zero, zero threshold ties, `13 / 13` frozen SHA-256 hashes intact.)*

---

## 5. Readiness for Module 3 — PatchCore Baseline

Both DRAEM V2 modules are frozen and ready for **Module 3 — PatchCore (`WideResNet50-2` pretrained baseline)** across the exact same four nested training splits (`train_50`, `train_100`, `train_200`, `train_full`):

- **Config ready:** [configs/patchcore.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/patchcore.yaml) (`wide_resnet50_2-95faca4d.pth` already cached locally, `132 MB`, verified in `LOCAL_GPU_READINESS_REPORT.md`).
- **Expected runtime:** Much faster than DRAEM (memory-bank extraction + coreset subsampling — minutes total for all `4` splits, zero backprop!).
- **Disk check:** `>300 GB` free.
- **Strict isolation preserved:** `manifests/test.csv` remains **completely untouched** until **all 12 models** (`4` Structure-Guided DRAEM V2 + `4` Random DRAEM V2 + `4` PatchCore) are frozen for **one** final, unbiased real-defect evaluation.

---

**STOPPED as instructed after generating [MODULE_2_V2_EXPERIMENT_4_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_EXPERIMENT_4_REPORT.md) and [MODULE_2_V2_COMPLETION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_COMPLETION_REPORT.md).** No PatchCore or held-out test evaluation has been started.
