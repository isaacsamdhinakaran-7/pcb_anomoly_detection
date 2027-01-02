# Model Convergence, Overfitting, Underfitting & Generalization Analysis Report

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Diagnostic Output Directory:** `results/diagnostics/generalization_analysis/`  
**Raw Data File:** [generalization_analysis_data.json](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/generalization_analysis_data.json)  
**Held-Out Test Dataset (`manifests/test.csv`):** **COMPLETELY UNTOUCHED** *(zero access, zero evaluation)*  
**Handover Package (`C:\DeepLearning\PCB_PROJECT_HANDOVER`):** **UNMODIFIED** *(zero changes)*  
**Models / Thresholds / Frozen Methodology:** **UNMODIFIED** *(zero retraining, zero weight updates, zero threshold tuning)*

---

## Executive Summary

All **12 official trained models** (8 DRAEM V2 + 4 PatchCore) were audited using existing training logs (`history.json`, `selection_results.json`, `validation_scores.csv`), bounded **inference-only** train-vs-validation synthetic diagnostics (`seed=20270101`), and read-only PatchCore memory-bank geometry/coverage analysis.

### Key Scientific Findings
1. **Zero Overfitting or Memorization Detected Across All 8 DRAEM V2 Models:**
   - Apples-to-apples **clean normal** train-vs-validation reconstruction gaps are tiny across every split (`ΔL2 = -0.00012` to `-0.00034`, `ΔSSIM = -0.0008` to `-0.0042`).
   - Independent synthetic-defect train-minus-val detection gaps stay near zero (`macro_pixel_ap` gap: **`-0.0034` to `+0.0167`**; `macro_image_auroc` gap: **`-0.0056` to `+0.0274`**).
2. **Zero Model Collapse & Zero Numerical Instability:**
   - **`0` NaN/Inf events** across all `320` DRAEM V2 epochs (`8 × 40`) and all `4` PatchCore memory banks.
   - **`128 / 128`** DRAEM V2 candidates (`16` per run) passed every frozen eligibility gate.
   - `bottom_to_interior_ratio` stays balanced (`0.55–0.60`), showing no spurious `180°` orientation collapse.
3. **Mild Data-Limited Underfitting at `n=50` (NOT Memorization):**
   - Both `SG DRAEM V2 (50)` and `Random DRAEM V2 (50)` reached their lowest `val_recon_l2` and `val_recon_ssim` right at **Epoch 40** (`0.0053–0.0055` MSE, `~2.1×` higher than `n=804` `0.0026`), and both selected **Epoch 40 `bn_recal`**. Their limitation is primarily **data scarcity** (`50` normal images, `7` optimizer steps/epoch) under the frozen `40`-epoch budget.
4. **Benign Late-Epoch BN Variance Spike Noted on `SG DRAEM V2 (804)`:**
   - `disc_max_bn_var` stepped sharply from `~8 → 53.78` at Epoch 26–28 and relaxed slightly to `51.89` at Epoch 40. No validation degradation occurred (`val_recon_l2`, `val_recon_ssim`, `val_normal_fp_prob` all kept improving; `Ep 35 raw` won cleanly over `bn_recal`). Worth monitoring during the real held-out test evaluation.
5. **BN Recalibration Rescued Mid-Training Instability:**
   - On `SG DRAEM V2 (200)`, training-only BN recalibration produced up to **`+0.4213` `macro_pixel_ap`** recovery on a raw mid-training dip (Epoch 15), confirming the soundness of the frozen 16-candidate selection protocol.
6. **PatchCore Memory Banks Are Healthy & Scale Smoothly:**
   - All 4 banks have `0` NaN/Inf, `0` zero-norm rows, stable effective rank (`49.59–51.09`), and monotonically tightening clean validation score distributions (`mean 1.6072 → 1.3480`, `std 0.1074 → 0.0864`).
   - Synthetic-val `macro_pixel_ap` stays flat (`0.6594 → 0.6683`) due to coarse `32×32` patch resolution + `sigma=4.0` Gaussian smoothing on tiny/low-contrast `random_v2` blobs (`r_pxAP ≈ 0.54` vs `sg_pxAP ≈ 0.79`) — an architectural localization characteristic, **not** training failure.
7. **Is Retraining Justified Right Now? `NO.`**
   - Do **not** retrain before executing the single frozen held-out evaluation on `manifests/test.csv`. Keep the verified handover package unchanged and use real VisA `pcb1` defect metrics to decide whether any future research ablation is warranted.

> **Crucial Scientific Caveat:** The frozen synthetic validation benchmark (`visa_pcb1_synthetic_val_v1`) was used for DRAEM V2 checkpoint selection and threshold calibration. It is **not** an independent final test set, and **none of the metrics in this report measure real VisA `pcb1` defect-detection accuracy**.

---

## 1. Per-Model Verdicts (All 12 Official Configurations)

| # | Official Model | Selected / Coreset | Key Measured Evidence (Syn Val / Clean Val / Train-Val Gap) | Verdict |
| ---: | --- | --- | --- | --- |
| 1 | **SG DRAEM V2 (`50`)** | Ep `40` `bn_recal` | `vL2 0.0053` (min Ep40), `vSSIM 0.3859` (min Ep40), `pxAP 0.7844`, `imgAUC 0.9046`, `gap pxAP -0.0017`, `cleanL2 0.00479/0.00505` | **Possible underfitting** *(data-limited; zero overfitting)* |
| 2 | **SG DRAEM V2 (`100`)** | Ep `40` `bn_recal` | `vL2 0.0044` (min Ep38), `vSSIM 0.3681` (min Ep40), `pxAP 0.8417`, `imgAUC 0.9247`, `gap pxAP -0.0034`, `cleanFP 0.10/0.05` | **Evidence of good convergence** |
| 3 | **SG DRAEM V2 (`200`)** | Ep `35` `bn_recal` | `vL2 0.0035` (min Ep38), `vSSIM 0.3457` (min Ep40), `pxAP 0.8476`, `imgAUC 0.9451`, `gap pxAP +0.0092`, `+0.0219` over Ep40 raw | **Evidence of good convergence** |
| 4 | **SG DRAEM V2 (`804`)** | Ep `35` `raw` | `vL2 0.0026` (min Ep40), `vSSIM 0.3225` (min Ep39), `pxAP 0.8967`, `imgAUC 0.9717`, `gap pxAP +0.0016`, `maxBN=51.89` *(benign)* | **Evidence of good convergence** *(monitor BN var on real test)* |
| 5 | **Random DRAEM V2 (`50`)** | Ep `40` `bn_recal` | `vL2 0.0055` (min Ep40), `vSSIM 0.3903` (min Ep40), `pxAP 0.7898`, `imgAUC 0.8488`, `imgRec 0.6150`, `gap pxAP +0.0167` | **Possible underfitting** *(data-limited; zero overfitting)* |
| 6 | **Random DRAEM V2 (`100`)** | Ep `35` `bn_recal` | `vL2 0.0045` (min Ep40), `vSSIM 0.3701` (min Ep38), `pxAP 0.8238`, `imgAUC 0.8910`, `gap pxAP -0.0010`, Ep35 ≈ Ep40 | **Evidence of good convergence** |
| 7 | **Random DRAEM V2 (`200`)** | Ep `35` `bn_recal` | `vL2 0.0034` (min Ep39), `vSSIM 0.3436` (min Ep40), `pxAP 0.8692`, `imgAUC 0.9189`, `gap pxAP +0.0094`, `+0.0007` over Ep40 raw | **Evidence of good convergence** |
| 8 | **Random DRAEM V2 (`804`)** | Ep `40` `raw` | `vL2 0.0026` (min Ep38), `vSSIM 0.3224` (min Ep40), `pxAP 0.9391`, `imgAUC 0.9615`, `pxAUC 0.9990`, `gap pxAP +0.0111` | **Evidence of good convergence** |
| 9 | **PatchCore (`50`)** | `10,240 × 1,536` | `0` NaN/Inf, `eff_rank 50.63`, `val 1.607±0.107`, `imgAUC 0.8779`, `pxAUC 0.9836`, `pxAP 0.6594` *(sparse normal support)* | **Evidence of good convergence** *(memory bank valid)* |
| 10 | **PatchCore (`100`)** | `20,480 × 1,536` | `0` NaN/Inf, `eff_rank 51.09`, `val 1.537±0.103`, `imgAUC 0.8987`, `pxAUC 0.9862`, `pxAP 0.6617` | **Evidence of good convergence** *(memory bank valid)* |
| 11 | **PatchCore (`200`)** | `40,960 × 1,536` | `0` NaN/Inf, `eff_rank 50.19`, `val 1.467±0.093`, `imgAUC 0.9151`, `pxAUC 0.9878`, `pxAP 0.6632` *(Option A streaming)* | **Evidence of good convergence** *(memory bank valid)* |
| 12 | **PatchCore (`804`)** | `164,659 × 1,536` | `0` NaN/Inf, `eff_rank 49.59`, `val 1.348±0.086`, `imgAUC 0.9369`, `pxAUC 0.9903`, `pxAP 0.6683` *(Option A streaming)* | **Evidence of good convergence** *(memory bank valid)* |

*(Note: Epoch-based overfitting/underfitting criteria do **not** apply to PatchCore because its `wide_resnet50_2` backbone is frozen and it constructs a coreset memory bank rather than optimizing weights across epochs.)*

---

## 2. Phase 1 — Existing Training History & Checkpoint Selection Analysis (8 DRAEM V2 Models)

> **Metric Comparability Warning:** `train_total`, `train_l2`, `train_ssim`, and `train_focal` are evaluated on **synthetic anomalous training inputs** (`syn → clean` denoising + defect segmentation), whereas `val_recon_l2`, `val_recon_ssim`, and `val_normal_fp_prob` are evaluated on **clean normal validation inputs** (`manifests/val.csv`). They are **NOT** directly comparable as identical metrics and are plotted separately (Graphs 1 & 2).

### Graph 1 — Synthetic Training Losses vs Epoch
![Training Loss vs Epoch](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/01_training_loss_vs_epoch.png)

### Graph 2 — Normal Validation SSIM, L2, FP Prob & BN Variance vs Epoch
![Validation Metrics vs Epoch](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/02_val_normal_ssim_loss_vs_epoch.png)

### Epoch Milestones & Learning-Rate Decay Effects (`MultiStepLR`: Ep 28 `→ 2e-5`, Ep 36 `→ 4e-6`)

| Model | `train_total` (Ep1 → 28 → 29 → 36 → 40) | `val_recon_l2` (Ep1 → 28 → 40; min) | `val_recon_ssim` (Ep1 → 28 → 40; min) | `val_normal_fp_prob` (Ep1 → 40; min) | `disc_max_bn_var` (peak → Ep40) | NaN/Inf |
| --- | --- | --- | --- | --- | --- | ---: |
| **SG `50`** | `0.6547 → 0.3985 → 0.3957 → 0.3744 → 0.3708` | `0.0290 → 0.0092 → 0.0053` (Ep40 `0.0053`) | `0.5761 → 0.4299 → 0.3859` (Ep40 `0.3859`) | `0.4423 → 0.1714` (Ep36 `0.1705`) | Ep18 `7.07` → `6.12` | `0` |
| **SG `100`** | `0.6247 → 0.3729 → 0.3672 → 0.3557 → 0.3537` | `0.0297 → 0.0052 → 0.0044` (Ep38 `0.0044`) | `0.5758 → 0.3842 → 0.3681` (Ep40 `0.3681`) | `0.3781 → 0.1384` (Ep35 `0.1363`) | Ep8 `5.83` → `4.88` | `0` |
| **SG `200`** | `0.5819 → 0.3529 → 0.3419 → 0.3303 → 0.3275` | `0.0315 → 0.0046 → 0.0035` (Ep38 `0.0035`) | `0.5760 → 0.3679 → 0.3457` (Ep40 `0.3457`) | `0.3896 → 0.1036` (Ep37 `0.1024`) | Ep22 `7.75` → `5.84` | `0` |
| **SG `804`** | `0.4983 → 0.3158 → 0.3089 → 0.3061 → 0.3050` | `0.0132 → 0.0030 → 0.0026` (Ep40 `0.0026`) | `0.4858 → 0.3306 → 0.3225` (Ep39 `0.3225`) | `0.2175 → 0.0435` (Ep40 `0.0435`) | **Ep28 `53.78` → `51.89`** | `0` |
| **Rnd `50`** | `0.6568 → 0.4046 → 0.4001 → 0.3810 → 0.3764` | `0.0290 → 0.0076 → 0.0055` (Ep40 `0.0055`) | `0.5762 → 0.4187 → 0.3903` (Ep40 `0.3903`) | `0.4441 → 0.1720` (Ep40 `0.1720`) | Ep32 `5.18` → `4.98` | `0` |
| **Rnd `100`** | `0.6208 → 0.3768 → 0.3710 → 0.3602 → 0.3570` | `0.0298 → 0.0058 → 0.0045` (Ep40 `0.0045`) | `0.5757 → 0.3928 → 0.3701` (Ep38 `0.3701`) | `0.3812 → 0.1380` (Ep40 `0.1380`) | Ep30 `12.23` → `11.20` | `0` |
| **Rnd `200`** | `0.5830 → 0.3573 → 0.3450 → 0.3321 → 0.3283` | `0.0320 → 0.0045 → 0.0034` (Ep39 `0.0034`) | `0.5760 → 0.3662 → 0.3436` (Ep40 `0.3436`) | `0.4331 → 0.1051` (Ep40 `0.1051`) | Ep23 `11.75` → `8.50` | `0` |
| **Rnd `804`** | `0.4884 → 0.3152 → 0.3096 → 0.3069 → 0.3056` | `0.0083 → 0.0030 → 0.0026` (Ep38 `0.0026`) | `0.4340 → 0.3312 → 0.3224` (Ep40 `0.3224`) | `0.2187 → 0.0508` (Ep31 `0.0502`) | Ep28 `24.60` → `15.80` | `0` |

**Observations:**
- **No sustained validation deterioration** occurred in any of the 8 runs: across all 8 models, `val_recon_l2` and `val_recon_ssim` achieved their global minima at **Epochs 38–40** (essentially matching Epoch 40 to 4 decimal places).
- **LR decay at Epoch 28** produced a clean stabilization knee across every run (visible reduction in epoch-to-epoch jitter for both `train_total` and `val_normal_fp_prob`, plus `disc_max_bn_var` cooling after Ep 28 on `Random 804`: `24.60 → 15.80`).
- **LR decay at Epoch 36** (`4e-6`) flattened final convergence smoothly (changes of `≤ 0.003` total loss over Ep 36–40).
- **Late-epoch BN running variance observation:** `SG 804` jumped at Ep 26–28 (`~8 → 53.78`, ending at `51.89`). Because its `val_recon_l2` (`0.0026`), `val_normal_fp_prob` (`0.0435`), `bottom_to_interior_ratio` (`0.55`), and `syn_val` (`pxAP 0.8967`, `imgAUC 0.9717`) all remained top-tier — and `raw` slightly outperformed `bn_recal` — this reflects benign channel variance scaling rather than collapse.

### Graph 4 — Synthetic Validation AUROC & Pixel AP vs Checkpoint Epoch
![Syn Val Metrics vs Epoch](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/04_syn_val_auroc_ap_vs_epoch.png)

### Graph 7 — Selected `best_validated.pt` vs Final Epoch (`epoch_040.pt`)
![Best Validated vs Final Epoch](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/07_best_validated_vs_final_epoch.png)

| Model | `best_validated.pt` | `macro_pixel_ap` (Win / Ep40 bn / Ep40 raw) | `macro_image_auroc` (Win / Ep40 bn / Ep40 raw) | Gain vs Ep40 raw | `bn_recal − raw` Px AP range (Ep 5..40) | `bottom_to_interior` |
| --- | --- | --- | --- | ---: | --- | ---: |
| **SG `50`** | Ep `40` `bn_recal` | `0.7844 / 0.7844 / 0.7827` | `0.9046 / 0.9046 / 0.9033` | `+0.0017` | `[-0.0168, +0.1017]` | `0.58` |
| **SG `100`** | Ep `40` `bn_recal` | `0.8417 / 0.8417 / 0.8352` | `0.9247 / 0.9247 / 0.9221` | `+0.0065` | `[+0.0022, +0.1230]` | `0.55` |
| **SG `200`** | Ep `35` `bn_recal` | `0.8476 / 0.8340 / 0.8257` | `0.9451 / 0.9408 / 0.9381` | **`+0.0219`** | `[+0.0002, +0.4213]` | `0.57` |
| **SG `804`** | Ep `35` `raw` | `0.8967 / 0.8914 / 0.8921` | `0.9717 / 0.9716 / 0.9724` | `+0.0046` | `[-0.0010, +0.0203]` | `0.55` |
| **Rnd `50`** | Ep `40` `bn_recal` | `0.7898 / 0.7898 / 0.7897` | `0.8488 / 0.8488 / 0.8509` | `+0.0001` | `[-0.0121, +0.1505]` | `0.56` |
| **Rnd `100`** | Ep `35` `bn_recal` | `0.8238 / 0.8235 / 0.8237` | `0.8910 / 0.8902 / 0.8974` | `+0.0001` | `[-0.0049, +0.0662]` | `0.57` |
| **Rnd `200`** | Ep `35` `bn_recal` | `0.8692 / 0.8666 / 0.8685` | `0.9189 / 0.9102 / 0.9120` | `+0.0007` | `[-0.0042, +0.0939]` | `0.60` |
| **Rnd `804`** | Ep `40` `raw` | `0.9391 / 0.9383 / 0.9391` | `0.9615 / 0.9593 / 0.9615` | `+0.0000` | `[-0.0130, +0.0173]` | `0.55` |

---

## 3. Phase 2 — Bounded Inference-Only Train vs Validation Generalization (8 DRAEM V2 Models)

### Diagnostic Protocol & Limitations
- **Training sample subsets (`seed=20270101`, deterministic, zero overlap with `val.csv` or `test.csv`):**
  - `train_50`: **`50 / 50`** (`100%` of split → `50` clean + `50` `random_v2` + `50` `structure_guided` = `150` images)
  - `train_100`: **`100 / 100`** (`100%` of split → `300` images)
  - `train_200`: **`100 / 200`** (`50%` deterministic subsample → `300` images)
  - `train_full`: **`100 / 804`** (`12.4%` deterministic subsample → `300` images)
- **Validation set:** Frozen `visa_pcb1_synthetic_val_v1` (`100` clean + `100` `random_v2` + `100` `structure_guided` = `300` images from `manifests/val.csv`).
- **Defect generation parity:** Exact same `generate_random_defect` / `generate_structure_guided_defect` generators at `(512, 384)` resized to `(256, 256)` (`0` empty masks across all splits), using an **independent seed** (`20270101`) so training synthetic defects are fresh draws rather than memorized epoch artifacts.
- **Frozen inference:** Loaded each official `best_validated.pt` in `eval()` mode (FP32, no BN recal, no weight change) and applied its frozen `validation_calibration.json` thresholds (`img_thr`, `px_thr`).
- **Limitations:** Synthetic validation is **not** real defect data, and `visa_pcb1_synthetic_val_v1` was previously used to pick `best_validated.pt`.

### Graph 3 — Directly Comparable Clean Normal Train vs Validation Reconstruction Metrics
![Clean Normal Train vs Val Reconstruction](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/03_train_vs_val_clean_recon_metrics.png)

### Graph 5 — Generalization Gap Comparison (Train Diag − Syn Val)
![Generalization Gap Comparison](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/05_generalization_gap_comparison.png)

| Model | Clean L2 (Tr / Val) | Clean SSIM (Tr / Val) | Clean Img FP (Tr / Val) | Macro Px AP (Tr / Val / **Gap**) | Macro Img AUROC (Tr / Val / **Gap**) | Macro Px AUROC (Tr / Val / **Gap**) | Macro Img Rec (Tr / Val) | Macro Px Rec (Tr / Val) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **SG `50`** | `0.00479 / 0.00505` | `0.3621 / 0.3652` | `0.06 / 0.05` | `0.7827 / 0.7844` (**`-0.0017`**) | `0.9320 / 0.9046` (**`+0.0274`**) | `0.9542 / 0.9539` (**`+0.0003`**) | `0.8000 / 0.7500` | `0.8579 / 0.8644` |
| **SG `100`** | `0.00391 / 0.00413` | `0.3469 / 0.3477` | `0.10 / 0.05` | `0.8383 / 0.8417` (**`-0.0034`**) | `0.9315 / 0.9247` (**`+0.0068`**) | `0.9588 / 0.9526` (**`+0.0062`**) | `0.8350 / 0.8550` | `0.8823 / 0.8982` |
| **SG `200`** | `0.00328 / 0.00349` | `0.3268 / 0.3294` | `0.03 / 0.05` | `0.8568 / 0.8476` (**`+0.0092`**) | `0.9445 / 0.9451` (**`-0.0006`**) | `0.9636 / 0.9584` (**`+0.0052`**) | `0.8250 / 0.8200` | `0.8987 / 0.9019` |
| **SG `804`** | `0.00231 / 0.00244` | `0.3024 / 0.3035` | `0.02 / 0.05` | `0.8983 / 0.8967` (**`+0.0016`**) | `0.9661 / 0.9717` (**`-0.0056`**) | `0.9738 / 0.9690` (**`+0.0048`**) | `0.9200 / 0.9400` | `0.9247 / 0.9329` |
| **Rnd `50`** | `0.00483 / 0.00517` | `0.3653 / 0.3695` | `0.04 / 0.05` | `0.8065 / 0.7898` (**`+0.0167`**) | `0.8452 / 0.8488` (**`-0.0036`**) | `0.9749 / 0.9657` (**`+0.0092`**) | `0.6200 / 0.6150` | `0.8882 / 0.8556` |
| **Rnd `100`** | `0.00403 / 0.00430` | `0.3503 / 0.3515` | `0.02 / 0.05` | `0.8228 / 0.8238` (**`-0.0010`**) | `0.9049 / 0.8910` (**`+0.0139`**) | `0.9857 / 0.9863` (**`-0.0006`**) | `0.6450 / 0.6600` | `0.9042 / 0.8959` |
| **Rnd `200`** | `0.00305 / 0.00328` | `0.3233 / 0.3259` | `0.04 / 0.05` | `0.8786 / 0.8692` (**`+0.0094`**) | `0.9269 / 0.9188` (**`+0.0081`**) | `0.9912 / 0.9896` (**`+0.0016`**) | `0.6900 / 0.7200` | `0.9323 / 0.9301` |
| **Rnd `804`** | `0.00224 / 0.00236` | `0.3016 / 0.3026` | `0.01 / 0.05` | `0.9502 / 0.9391` (**`+0.0111`**) | `0.9668 / 0.9614` (**`+0.0054`**) | `0.9974 / 0.9990` (**`-0.0016`**) | `0.8400 / 0.8400` | `0.9843 / 0.9818` |

*(Note: All exact pixel AUROC, image recall, pixel recall, and clean pixel FP rates are plotted verbatim in Graph 5 and stored in [generalization_analysis_data.json](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/generalization_analysis_data.json). Clean val image FP rate is exactly `0.05` on every model by `q=0.95` quantile calibration!)*

**Interpretation:**
- Every single `cleanL2` train-to-val gap is **`≤ 0.00034`** MSE (`5–7%` relative), and every `cleanSSIM` gap is **`≤ 0.0042`**. That is textbook **generalized normal-manifold reconstruction** — zero memorization!
- On `SG 100`, `clean_img_fp_rate` is actually *higher* on training images (`0.10`) than on unseen validation images (`0.05`), and on `SG 50` it is `0.06` vs `0.05`.
- On `n=804`, `clean_img_fp_rate` drops slightly on train (`0.01–0.02` vs `0.05` val), which is mild, completely healthy variance given `n=100` binomial sampling (`±0.02` SE) and zero degradation in detection gap (`pxAP` gap `+0.0016` / `+0.0111`).

---

## 4. Phase 3 — PatchCore Memory-Bank & Scaling Analysis (4 Official Models)

> **Methodology Note:** PatchCore uses a **frozen pretrained `wide_resnet50_2` backbone** (`layer2+layer3`, `1,536`-dim) and constructs a greedy k-center coreset memory bank (`ratio=0.10`, `augment_bank_with_180=true`). Conventional epoch-based overfitting criteria do **not** apply, and **training-image nearest-neighbor self-matches were deliberately NOT computed or used** as generalization evidence.

### Graph 8 — PatchCore Memory-Bank Coverage, Score Tightening & Localization Separation
![PatchCore Bank and Score Distributions](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/08_patchcore_bank_and_score_distributions.png)

### Memory-Bank Validity & Feature-Coverage Summary (`2,048`-row deterministic subsample)

| Model | Bank Shape | NaN/Inf | Zero Rows | L2 Norm (`mean ± std [min, max]`) | Eff. Rank | Top-10 / Top-100 Var | Intra-Coreset NN Cos (`mean / p95`, `>0.95`) | Rand-Pair Cos | Intra-Coreset NN L2 (`med`) |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- | ---: |
| **PC `50`** | `10,240 × 1,536` | `0` | `0` | `5.119 ± 0.611 [1.872, 6.170]` | `50.63` | `0.610 / 0.911` | `0.9515 / 0.9679` (`65.3%`) | `0.6706 ± 0.0813` | `1.556` |
| **PC `100`** | `20,480 × 1,536` | `0` | `0` | `5.104 ± 0.618 [1.872, 6.220]` | `51.09` | `0.611 / 0.908` | `0.9519 / 0.9689` (`63.9%`) | `0.6746 ± 0.0813` | `1.542` |
| **PC `200`** | `40,960 × 1,536` | `0` | `0` | `5.088 ± 0.633 [1.908, 6.380]` | `50.19` | `0.614 / 0.909` | `0.9524 / 0.9699` (`65.7%`) | `0.6718 ± 0.0832` | `1.538` |
| **PC `804`** | `164,659 × 1,536` | `0` | `0` | `5.046 ± 0.662 [1.886, 6.380]` | `49.59` | `0.616 / 0.908` | `0.9517 / 0.9704` (`63.3%`) | `0.6721 ± 0.0844` | `1.551` |

### Clean Validation Score Distributions & Synthetic Validation Localization (`visa_pcb1_synthetic_val_v1`)

| Model | Val Score (`mean ± std`) | Skewness | Tail Ratio `(p95−p50)/IQR` | Val `img_thr` / `px_thr` | Val FP (`n=100`) | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP / Mean Sc | `sg` Px AP / Mean Sc |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| **PC `50`** | `1.6072 ± 0.1074` | `1.167` | `1.364` | `1.7813 / 1.5691` | `5 / 100` | `0.6594` | `0.8779` | `0.9836` | `0.5387 / 2.649` | `0.7802 / 2.146` |
| **PC `100`** | `1.5373 ± 0.1033` | `1.269` | `1.873` | `1.7385 / 1.4943` | `5 / 100` | `0.6617` | `0.8987` | `0.9862` | `0.5392 / 2.620` | `0.7841 / 2.114` |
| **PC `200`** | `1.4667 ± 0.0925` | `0.827` | `2.315` | `1.6710 / 1.4336` | `5 / 100` | `0.6632` | `0.9151` | `0.9878` | `0.5381 / 2.591` | `0.7883 / 2.080` |
| **PC `804`** | `1.3480 ± 0.0864` | `1.080` | `1.557` | `1.4860 / 1.3260` | `5 / 100` | `0.6683` | `0.9369` | `0.9903` | `0.5439 / 2.526` | `0.7928 / 2.018` |

**Interpretation:**
- **Healthy normal-manifold density scaling:** As training count increases `16×` (`50 → 804`), clean normal 1-NN L2 distance drops monotonically (`1.607 → 1.348`, `-16.1%`), variance shrinks (`0.107 → 0.086`, `-19.6%`), and synthetic `img_auroc` climbs smoothly (`0.8779 → 0.9369`, `+0.0590`).
- **Consistent representation diversity:** Effective rank stays locked at `49.6–51.1` (top 100 singular values explain `~90.8–91.1%` of variance), proving greedy k-center covers the HC-SR04 PCB manifold consistently across all 4 scales — no degenerate collapse or outlier memorization.
- **High localization gap on `random_v2` vs `structure_guided`:** PatchCore scores high on `structure_guided` defects (`pxAP 0.780–0.793`) and high on pixel AUROC (`0.984–0.990`), but much lower on `random_v2` `pxAP` (`0.538–0.544`) because `32×32` downsampled features + `sigma=4.0` Gaussian blur create broad halos around tiny/thin defects. This must be checked against **real** VisA `pcb1` defect masks (`median area 0.1982%`) on the Dell laptop.

---

## 5. Cross-Family Scaling Comparison (All 12 Official Models)

### Graph 6 — Model Performance vs Training Dataset Size
![Performance vs Training Size](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/06_performance_vs_training_size.png)

- **All three families improve monotonically** with training data size (`50 → 100 → 200 → 804`).
- **Structure-Guided vs Random DRAEM V2 on Synthetic Validation:**
  - `SG DRAEM V2` leads **`macro_image_auroc`** at **every single split** (`+0.0558` at `50`, `+0.0337` at `100`, `+0.0262` at `200`, `+0.0102` at `804`) and **`macro_image_recall`** at every split (`+0.1350` at `50`, `+0.1950` at `100`, `+0.1000` at `200`, `+0.1000` at `804`).
  - `Random DRAEM V2` achieves higher `macro_pixel_auroc` and (at `200/804`) higher `macro_pixel_ap` (`0.9391` vs `0.8967` at `804`) because `SG` sees fewer unconstrained/background defects during training (`r_pxAP` lags `sg_pxAP` inside `SG`, as shown in Graph 6 panel 6).
  - **Crucial reminder:** Neither synthetic-val winner can be declared the *real-world* winner until the single frozen evaluation on `manifests/test.csv` runs on the Dell Latitude 7430!

---

## 6. Is Further Training Scientifically Justified?

| Group | Further Training Justified Now? | Scientific Rationale |
| --- | :---: | --- |
| **DRAEM V2 (`100`, `200`, `804`) — SG & Random** | **NO** | Clean convergence, stable post-LR-decay plateaus, tiny train-vs-val gaps, `0` NaN/Inf, `0` overfitting. |
| **DRAEM V2 (`50`) — SG & Random** | **NO (for official benchmark)** | Mild data-limited under-convergence (`val_recon_l2` still dipping slightly at Ep 40), **but** extending epochs for `n=50` alone breaks the frozen `40`-epoch fair-comparison methodology. Evaluate the current frozen models on `manifests/test.csv` first. |
| **PatchCore (`50`, `100`, `200`, `804`)** | **NO** | Non-iterative memory-bank construction; all 4 banks passed integrity, exact disk reload, and coverage checks. |

---

## 7. Artifacts Generated (Diagnostic Directory Only)

All diagnostic outputs are stored strictly in `results/diagnostics/generalization_analysis/`:
- [generalization_analysis_data.json](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/generalization_analysis_data.json)
- [01_training_loss_vs_epoch.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/01_training_loss_vs_epoch.png)
- [02_val_normal_ssim_loss_vs_epoch.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/02_val_normal_ssim_loss_vs_epoch.png)
- [03_train_vs_val_clean_recon_metrics.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/03_train_vs_val_clean_recon_metrics.png)
- [04_syn_val_auroc_ap_vs_epoch.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/04_syn_val_auroc_ap_vs_epoch.png)
- [05_generalization_gap_comparison.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/05_generalization_gap_comparison.png)
- [06_performance_vs_training_size.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/06_performance_vs_training_size.png)
- [07_best_validated_vs_final_epoch.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/07_best_validated_vs_final_epoch.png)
- [08_patchcore_bank_and_score_distributions.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/diagnostics/generalization_analysis/08_patchcore_bank_and_score_distributions.png)

*(Report file: [MODEL_GENERALIZATION_ANALYSIS_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/MODEL_GENERALIZATION_ANALYSIS_REPORT.md). Zero checkpoints, thresholds, frozen files, held-out test images, or handover package files were modified.)*
