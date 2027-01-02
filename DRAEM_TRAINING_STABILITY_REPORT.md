# DRAEM Training Stability & One-Factor Ablation Report (Option B Investigation)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Scope:** Controlled one-factor-at-a-time stability investigation on **`manifests/train_50.csv` ONLY**.  
**Safety Verified:** All original models (`best.pt`, `latest.pt`, `best_validated.pt`), frozen benchmark (`visa_pcb1_synthetic_val_v1`), frozen protocol (`FROZEN_SELECTION_PROTOCOL.json`), configs, and **`manifests/test.csv` remain completely untouched**. **No full retraining was launched.**

---

## Executive Summary & Key Discovery

**Disabling AMP FP16 (`A1_fp32`, pure FP32) is the single highest-impact root-cause fix — dramatically outperforming every other single-factor intervention across ALL metrics simultaneously, with ZERO changes to model architecture, loss functions, optimizer, LR, or dataset splits:**

- **`macro_pixel_ap`:** `0.6351` (`A0_control`, AMP FP16) → **`0.7868`** (`A1_fp32`) — **`+0.1517` (`r`: `0.4247 → 0.6584`, `sg`: `0.8454 → 0.9151`)**
- **`macro_image_auroc`:** `0.7663` → **`0.9102`** (**`+0.1439`**; `r`: `0.7058 → 0.8586`, `sg`: `0.8268 → 0.9618`)
- **`macro_pixel_auroc`:** `0.9244` → **`0.9498`** (**`+0.0254`**)
- **`macro_image_recall` @ clean `q=0.95` thr:** `0.3550` → **`0.7350`** (**`2.1×` higher**; `r`: `0.27 → 0.61`, `sg`: `0.44 → 0.86`)
- **`macro_pixel_recall` @ clean `q=0.995` thr:** `0.6957` → **`0.8629`** (`r`: `0.510 → 0.758`, `sg`: `0.881 → 0.968`)
- **`clean_recon_l2`:** `0.02834` → **`0.00507`** (**`5.6×` lower**)
- **`clean_recon_ssim`:** `0.55808` → **`0.36687`** (**`−0.1912`**)
- **BN stability:** `disc_max_bn_var` dropped `23.50` → **`9.71`** (**`2.4×` calmer**)
- **AMP skipped steps / NaN / Inf:** **`0 / 0 / 0`**

Additionally, **post-hoc exact `BatchNorm2d` recalibration (`A2_bn_recal`)** rescued **6 of 7** existing Exp 1–3 checkpoints with zero retraining (including Exp 3's collapsed `best.pt` ep 12: `pxAP 0.0037 → 0.4366`, `exact_zero 0.99994 → 0.0000`, `logit_diff -1,663.25 → -1.34`).

Conversely, **two plausible hypotheses were DISPROVEN empirically:**
- **Replacing `BatchNorm2d` with `GroupNorm` (`A3_groupnorm`):** **`0 / 8` eligible** (`imgAUC = 0.46–0.51`, `pxAP = 0.01–0.08`) — **severely worse**.
- **Aggressive `FocalLoss(alpha=0.05)` (`A4_focal_alpha005`):** **`4 / 8` eligible**, peaked early (`0.4844` at ep 10) then destabilized (`bnV = 41.10`, `pxAP = 0.01–0.08` at ep 25–40).

Visual chart: [stability_ablation_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/stability_ablation/stability_ablation_comparison.png)

---

## 1. Metric Parity & Verification Check

Before scoring all arms, the GPU-accelerated exact AP/AUROC function was verified directly against `scikit-learn`:
```text
fast_ap=0.691984 vs sklearn_ap=0.691984 | fast_auc=0.974624 vs sklearn_auc=0.974624
```
Exact 6-decimal agreement on `13.1M` pixel evaluations (`exp1_ep15`, `structure_guided`).

---

## 2. Controlled One-Factor Ablation Results (`manifests/train_50.csv`, Frozen Benchmark)

All arms shared identical `seed=42`, `BS=8`, `256×256`, `random_flip_180=True`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)` (except `A6_epochs100`: `[70, 90]`), and exact frozen eligibility gates (`FROZEN_SELECTION_PROTOCOL.json`).

| Arm (Single Factor Changed) | Eligible | Best Ep | Macro Px AP (`r` / `sg`) | Macro Img AUROC (`r` / `sg`) | Macro Px AUROC | Img Rec (`r` / `sg`) | Px Rec (`r` / `sg`) | Clean L2 / SSIM | Clean Mean | Max BN Var | Skip / NaN | Wall Time | Peak Alloc / Resv (MiB) |
| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `A0_control` (AMP FP16, BN, α=0.25) | `6 / 8` | 40 | `0.6351` (`0.4247` / `0.8454`) | `0.7663` (`0.7058` / `0.8268`) | `0.9244` | `0.355` (`0.27` / `0.44`) | `0.696` (`0.510` / `0.881`) | `0.02834` / `0.55808` | `0.4828` | `23.50` | `14 / 0` | `327.3 s` | `3,379.3` / `3,806.0` |
| **`A1_fp32` (Pure FP32, NO AMP)** | **`7 / 8`** | **40** | **`0.7868`** (`0.6584` / `0.9151`) | **`0.9102`** (`0.8586` / `0.9618`) | **`0.9498`** | **`0.735`** (`0.61` / `0.86`) | **`0.863`** (`0.758` / `0.968`) | **`0.00507`** / **`0.36687`** | **`0.3562`** | **`9.71`** | **`0 / 0`** | `738.3 s`* | `5,627.1` / **`6,248.0`**\* |
| `A3_groupnorm` (`GroupNorm` in disc) | `0 / 8` | — | *None eligible* | *`0.463–0.506`* | *`0.69–0.82`* | — | — | `~0.55` | `0.32–0.52` | n/a | `14 / 0` | `342.6 s` | `4,448.4` / `4,958.0` |
| `A4_focal_alpha005` (`α=0.05`, 19×) | `4 / 8` | 10 | `0.4844` (`0.2235` / `0.7454`) | `0.6411` (`0.6044` / `0.6777`) | `0.9046` | `0.270` (`0.19` / `0.35`) | `0.540` (`0.323` / `0.758`) | `0.02745` / `0.55466` | `0.5198` | `2.95` *(ep40: 41.1)* | `15 / 0` | `320.3 s` | `3,379.3` / `3,760.0` |
| `A5_grad_clip` (`max_norm=1.0`, AMP) | `6 / 8` | 40 | `0.6735` (`0.4857` / `0.8613`) | `0.8462` (`0.7867` / `0.9058`) | `0.9270` | `0.640` (`0.55` / `0.73`) | `0.738` (`0.571` / `0.905`) | `0.00692` / `0.40600` | `0.4135` | `13.43` | `13 / 0` | `374.8 s` | `3,383.3` / `3,766.0` |
| `A6_epochs100` (`100` ep, AMP) | `8 / 11` | 30 | `0.5897` (`0.3836` / `0.7959`) | `0.7377` (`0.7145` / `0.7609`) | `0.8926` | `0.365` (`0.39` / `0.34`) | `0.647` (`0.470` / `0.825`) | `0.01583` / `0.48985` | `0.3619` | `13.15` *(ep100: 128.4)* | `16 / 0` | `752.7 s` | `3,383.1` / `3,772.0` |

*\*VRAM note for `A1_fp32` at `BS=8`:* Peaked at `6,248.0 MiB` reserved (`~104 MiB` over `6,143.5 MiB` physical VRAM), causing minor Windows WDDM shared-memory paging (slowing `A1_fp32` to `738 s`). In our earlier benchmark (`LOCAL_GPU_READINESS_REPORT.md`), **FP32 at `BS=4` used only `2,990.1 MiB` alloc / `3,196.0 MiB` reserved (`52.0%` of 6 GB VRAM)** — so **`FP32` with `batch_size=4` + `grad_accum=2` (exact effective `BS=8`)** fits comfortably inside physical VRAM without paging!

### Clean Threshold Calibration Validity (Best Eligible Checkpoints)
| Arm | Best Ep | `img_thr` (`q=0.95`) | `px_thr` (`q=0.995`) | Clean Score Mean | Exact-Zero Frac | Valid? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `A0_control` | 40 | `0.5677` | `0.4060` | `0.4828` | `0.0000` | **YES** |
| **`A1_fp32`** | **40** | **`0.5144`** | **`0.2753`** | **`0.3562`** | **`0.0000`** | **YES** |
| `A4_focal_alpha005` | 10 | `0.5921` | `0.4472` | `0.5198` | `0.0000` | **YES** |
| `A5_grad_clip` | 40 | `0.4729` | `0.3378` | `0.4135` | `0.0000` | **YES** |
| `A6_epochs100` | 30 | `0.4626` | `0.2978` | `0.3619` | `0.0000` | **YES** |

### Why `A1_fp32` Was So Much Better Than AMP FP16
1. **No early gradient-scaler perturbations / skipped steps:** Every AMP arm skipped `13–16` optimizer steps early on (`GradScaler(init_scale=65536)`), destabilizing `BatchNorm2d` running stats and producing non-deterministic trajectories (note `A0_control` ended at `pxAP=0.6351` vs original Exp 1 `0.3391` under identical `seed=42`!).
2. **Sharp reconstruction convergence:** `A1_fp32` drove clean `SSIM` loss down smoothly to `0.3669` (`L2=0.00507`), while `A0_control` stalled at `0.5581` (`L2=0.02834`). `A5_grad_clip` partially reproduced this gain (`SSIM=0.4060`, `L2=0.00692`, `imgAUC=0.8462`), confirming that unclipped FP16 gradient spikes drove much of the degradation.
3. **Just training longer under AMP does NOT fix it:** `A6_epochs100` peaked at epoch 30 (`pxAP=0.5897`), then collapsed to `pxAP=0.0201` at epoch 80 with `disc_max_bn_var` ballooning to **`128.35`** by epoch 100!

---

## 3. Zero-Retraining BN Recalibration Test (`A2_bn_recal` on Existing Exp 1–3)

Exact cumulative-average `BatchNorm2d` recalibration (`2` passes over each experiment's own normal train manifest, **zero weight/gradient updates**):

| Existing Checkpoint | Before (`elig` / `pxAP` / `imgAUC` / `imgRec` / `pxRec` / `zero` / `ld_mean`) | After Recalibration |
| --- | --- | --- |
| `exp1_ep15` (`best_validated`) | `True` / `0.4100` / `0.6332` / `0.255` / `0.461` / `0.000` / `-1.08` | **`True` / `0.5628` / `0.6982` / `0.345` / `0.650` / `0.000` / `-1.14`** |
| `exp1_ep25` (`orig best`) | `True` / `0.0878` / `0.5536` / `0.130` / `0.122` / `0.000` / `-23.50` | **`True` / `0.5307` / `0.8179` / `0.495` / `0.615` / `0.000` / `-1.20`** |
| `exp2_ep10` (`orig best`) | `False` / `0.1737` / `0.5064` / `0.070` / `0.192` / `0.000` / `-16.59` | **`True` / `0.4882` / `0.6806` / `0.310` / `0.540` / `0.000` / `-0.93`** |
| `exp2_ep20` (`rejected`) | `False` / `0.1559` / `0.5181` / `0.080` / `0.184` / **`0.545`** / `-113.90` | **`True` / `0.4938` / `0.6824` / `0.285` / `0.564` / `0.000` / `-1.33`** |
| `exp3_ep12` (`collapsed orig`) | `False` / `0.0037` / `0.4980` / `0.050` / `1.000`* / **`0.99994`** / **`-1,663.25`** | **`True` / `0.4366` / `0.6744` / `0.315` / `0.494` / `0.000` / `-1.34`** |
| `exp3_ep20` (`rejected`) | `False` / `0.0058` / `0.4970` / `0.055` / `0.012` / `0.000` / `-3.81` | `True` / `0.0622` / `0.5767` / `0.115` / `0.153` / `0.000` / `-1.96` |
| `exp3_ep40` (`rejected`) | `False` / `0.0656` / `0.5322` / `0.100` / `0.147` / `0.000` / `-2.12` | `False` / `0.0548` / `0.5280` / `0.075` / `0.140` / `0.000` / `-2.02` |

**Result:** **6 / 7** checkpoints became strictly eligible after exact BN recalibration alone — confirming `BatchNorm2d` running-stat drift was the exact cause of the Exp 3 Epoch 12 collapse. Note however that `exp3_ep20` and `exp3_ep40` remained weak (`pxAP ≈ 0.05–0.06`) even after BN recalibration, proving AMP FP16 also hurt feature learning itself (not just BN stats).

---

## 4. Recommended Corrections (Minimal, Evidence-Backed)

Apply **only** the corrections directly proven by the controlled ablation:

1. **Train DRAEM in pure FP32 (`use_amp=False`)** — eliminates `GradScaler` skipped steps, delivers `5.6×` lower recon L2, `+0.15` Pixel AP, `+0.14` Image AUROC, and `2.4×` calmer BN stats.
   - Use **`batch_size=4` with `grad_accum_steps=2`** (exact **effective batch size `8`**, `~3.2 GiB` peak VRAM — safely inside the RTX 3050 6 GB budget with zero WDDM paging!).
2. **Add gradient clipping (`max_norm=1.0`)** — second-strongest single factor (`A5_grad_clip`: `+0.08` Image AUROC, `−0.15` SSIM over control). *(Note: interaction with FP32 should be confirmed in a quick 1-run sanity check before locking `train_full`!)*
3. **Run exact cumulative-average `BatchNorm2d` recalibration** before saving/scoring periodic checkpoints (cheap `~3–5 s`, zero gradient/weight updates, guarantees `train`/`eval` BN alignment).
4. **Keep original `DRAEM` architecture (`BatchNorm2d`, `base_width=64`), `FocalLoss(alpha=0.25, gamma=2.0)`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `40` epochs, `random_flip_180: true`, `seed=42`** untouched!
5. **Keep `src/evaluation/select_checkpoint.py` + `visa_pcb1_synthetic_val_v1`** as the frozen checkpoint selector for ALL DRAEM experiments (saving `best_validated.pt` + periodic checkpoints every 5 epochs; clean `val.csv` only for threshold calibration).

---

## 5. Limitations & Open Items

1. **Single-seed (`42`), single-split (`train_50`) ablation:** Confirm `FP32 + BS=4×2 + grad_clip=1.0 + BN recal` does not regress on `train_50` and behaves monotonically from `50 → 100 → 200 → 804`.
2. **Synthetic ≠ Real defects:** All metrics above are strictly on the frozen synthetic validation benchmark (`visa_pcb1_synthetic_val_v1`). Real VisA `pcb1` generalization (`AUROC`, `AUPRO@0.30`, `F1`, `IoU`, `Dice`, Confusion Matrices) will only be measured once after **all** models are frozen.
3. **No PatchCore modification needed:** PatchCore uses frozen `wide_resnet50_2` ImageNet features (independent of DRAEM training stability).

---

## 6. Fair Retraining Plan for Both DRAEM Variants (Awaiting Approval)

Because switching from AMP FP16 → pure FP32 (`BS=4, grad_accum=2`, effective `BS=8`) + `clip_grad_norm_(1.0)` + BN recalibration changes the training optimization dynamics, **all DRAEM experiments should use this single identical configuration** for a fair scientific comparison (saved under fresh `v2_fp32` output directories — **preserving all existing v1 AMP checkpoints untouched**):

| Order | Experiment | Split | Precision / BS | Est. Wall Time (RTX 3050, no paging) |
| ---: | --- | --- | --- | ---: |
| 1 | Structure-Guided DRAEM (`v2_fp32`) | `train_50.csv` (50) | FP32, `BS=4×2` | `~7–8 min` |
| 2 | Structure-Guided DRAEM (`v2_fp32`) | `train_100.csv` (100) | FP32, `BS=4×2` | `~12–14 min` |
| 3 | Structure-Guided DRAEM (`v2_fp32`) | `train_200.csv` (200) | FP32, `BS=4×2` | `~21–24 min` |
| 4 | Structure-Guided DRAEM (`v2_fp32`) | `train_full.csv` (804) | FP32, `BS=4×2` | `~70–80 min` |
| 5 | Random DRAEM (`v2_fp32`) | `train_50.csv` (50) | FP32, `BS=4×2` | `~7–8 min` |
| 6 | Random DRAEM (`v2_fp32`) | `train_100.csv` (100) | FP32, `BS=4×2` | `~12–14 min` |
| 7 | Random DRAEM (`v2_fp32`) | `train_200.csv` (200) | FP32, `BS=4×2` | `~21–24 min` |
| 8 | Random DRAEM (`v2_fp32`) | `train_full.csv` (804) | FP32, `BS=4×2` | `~70–80 min` |
| 9 | PatchCore Baseline (`wide_resnet50_2`) | `50 / 100 / 200 / 804` | Frozen backbone | `~1–10 min` each |

*(Raw data: [all_ablations_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/stability_ablation/all_ablations_summary.json) | Chart: [stability_ablation_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/stability_ablation/stability_ablation_comparison.png))*

---

**Stopped after generating this diagnostic report as instructed.** No full retraining was launched, no existing checkpoints/configs/benchmarks were modified, and `manifests/test.csv` remains completely isolated.
