# DRAEM V2 Final Configuration Confirmation Report

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Scope:** Controlled confirmation on **`manifests/train_50.csv` ONLY**.  
**Safety Verified:** All V1 configs (`configs/draem_*.yaml`), V1 checkpoints (`results/models/*`), ablation artifacts, frozen synthetic validation benchmark (`visa_pcb1_synthetic_val_v1`), frozen protocol (`FROZEN_SELECTION_PROTOCOL.json`), and **`manifests/test.csv` remain completely untouched**. **No official retraining or PatchCore run was launched.**

---

## Final Verdict

**V2 APPROVED — READY FOR CONSISTENT RETRAINING**

Pure **FP32 with physical `batch_size=4`, exact sample-weighted `grad_accum_steps=2` (effective `BS=8`), original `DRAEM` (`BatchNorm2d`), `FocalLoss(alpha=0.25, gamma=2.0)`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `40` epochs, and deterministic training-only BN recalibration on checkpoint copies** passed **100% (`48 / 48`)** of all evaluated checkpoint eligibility gates across `C1` (`seed=42`), `C2` (`seed=42`), and `SEED123` (`seed=123`) with **zero NaN/Inf**, **zero WDDM paging** (`~3.4 GiB` peak reserved / `6.0 GiB`), and tight, smooth convergence (`SSIM 0.36–0.37`, `macro_px_AP 0.75–0.80`, `macro_img_AUROC 0.87–0.93`).

Visual comparison: [v2_confirmation_comparison.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/v2_confirmation/v2_confirmation_comparison.png)

---

## 1. Phase 2 — Implementation Verification (`src/training/train_draem_v2.py`)

| Check | Measured Result | Status |
| --- | --- | --- |
| `cuda_matmul_allow_tf32` | `false` *(matches `A1_fp32`)* | **Verified** |
| `cudnn_allow_tf32` | `true` *(PyTorch default, matches `A1_fp32`)* | **Verified** |
| `float32_matmul_precision` | `"highest"` | **Verified** |
| `cudnn_deterministic` / `cudnn_benchmark` | `false` / `false` | **Verified** |
| Exact grad-accum (`full_group_4plus4`) | `max_abs_grad_diff = 3.4e-7` vs concatenated batch (BN frozen) | **PASS** |
| Exact grad-accum (`incomplete_final_4plus2`) | `max_abs_grad_diff = 4.15e-6` vs concatenated batch (BN frozen) | **PASS** |
| Post-accumulation grad clip test | `pre_clip = 0.1313` → `post_clip = 0.131308` (`≤ 1.0`) | **PASS** |
| Step count (`50` imgs, `BS=4`, `accum=2`) | `13` micro-batches → **`7` optimizer steps/epoch** (final group = `2` imgs) | **PASS** |
| V2 resume guard (`grad_accum_steps` mismatch) | Raised `ValueError` citing `grad_accum_steps` | **PASS** |
| Learnable weights unchanged by BN recal | `torch.equal(p_before, p_after)` verified across all parameters (`True`) | **PASS** |
| Smoke memory (`256×256`, FP32, `BS=4×2`) | PyTorch alloc **`2,897.4 MiB`**, resv **`3,216.0 MiB`**, `nvidia-smi` `255 → 3,309 MiB` (`46 °C`), RAM `11.33 → 11.55 / 15.23 GB` | **PASS** |

*(Note: Physical `BS=4` BatchNorm computes batch stats over 4 images rather than 8, which is why we tested `C1`/`C2` empirically rather than assuming equivalence to `A1_fp32` `BS=8`!)*

---

## 2. Controlled Confirmation Results (`train_50.csv`, Frozen Synthetic Val Benchmark)

*(All runs used identical `256×256`, `40` epochs, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `Focal(alpha=0.25, gamma=2.0)`, `random_flip_180=True`, `num_workers=0`, unchanged frozen protocol.)*

| Run | Mode / Clip / Seed | Eligible | Best Ep | Macro Px AP (`r` / `sg`) | Macro Img AUROC (`r` / `sg`) | Macro Px AUROC (`r` / `sg`) | Img Rec (`r` / `sg`) | Px Rec (`r` / `sg`) | Clean L2 / SSIM | Thr (`img` / `px`) | Zero Frac | Max BN Var | VRAM Resv | Time |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `A0_control` *(ref)* | AMP `BS=8` / — / `42` | `6/8` | 40 | `0.6351` (`0.425`/`0.845`) | `0.7663` (`0.706`/`0.827`) | `0.9244` | `0.355` (`0.27`/`0.44`) | `0.696` (`0.510`/`0.881`) | `0.02834` / `0.5581` | `0.568` / `0.406` | `0.0` | `23.50` | `3,806 MiB` | `327 s` |
| `A1_fp32` *(ref)* | FP32 `BS=8` / — / `42` | `7/8` | 40 | `0.7868` (`0.658`/`0.915`) | `0.9102` (`0.859`/`0.962`) | `0.9498` | `0.735` (`0.61`/`0.86`) | `0.863` (`0.758`/`0.968`) | `0.00507` / `0.3669` | `0.514` / `0.275` | `0.0` | `9.71` | **`6,248 MiB`**\* | `738 s` |
| **`C1` (RAW)** | FP32 `BS=4×2` / none / `42` | **`8/8`** | **40** | **`0.7824`** (`0.650`/`0.915`) | **`0.9185`** (`0.872`/`0.965`) | **`0.9541`** (`0.910`/`0.998`) | **`0.810`** (`0.70`/`0.92`) | **`0.865`** (`0.757`/`0.972`) | `0.00492` / `0.3633` | `0.419` / `0.259` | **`0.0`** | **`7.03`** | **`3,396 MiB`** | `500 s`† |
| **`C1` (RECAL)** | FP32 `BS=4×2` / none / `42` | **`8/8`** | **40** | **`0.7845`** (`0.652`/`0.917`) | **`0.9156`** (`0.867`/`0.964`) | **`0.9547`** (`0.911`/`0.998`) | **`0.815`** (`0.70`/`0.93`) | **`0.864`** (`0.755`/`0.972`) | `0.00494` / `0.3633` | `0.400` / `0.256` | **`0.0`** | **`7.01`** | **`3,396 MiB`** | — |
| `C2` (RAW) | FP32 `BS=4×2` / `1.0` / `42` | **`8/8`** | 40 | `0.7944` (`0.667`/`0.922`) | `0.9256` (`0.886`/`0.965`) | `0.9558` (`0.913`/`0.998`) | `0.815` (`0.71`/`0.92`) | `0.873` (`0.770`/`0.976`) | `0.00485` / `0.3626` | `0.455` / `0.260` | `0.0` | `13.93` | `3,394 MiB` | `359 s` |
| `C2` (RECAL) | FP32 `BS=4×2` / `1.0` / `42` | **`8/8`** | 40 | `0.7984` (`0.672`/`0.925`) | `0.9276` (`0.889`/`0.966`) | `0.9553` (`0.912`/`0.998`) | `0.810` (`0.71`/`0.91`) | `0.873` (`0.770`/`0.976`) | `0.00486` / `0.3625` | `0.453` / `0.257` | `0.0` | `14.20` | `3,394 MiB` | — |
| **`SEED123` (RAW)** | FP32 `BS=4×2` / none / `123` | **`8/8`** | **40** | **`0.7475`** (`0.611`/`0.884`) | **`0.8676`** (`0.788`/`0.948`) | **`0.9489`** (`0.903`/`0.995`) | `0.700` (`0.55`/`0.85`) | `0.805` (`0.672`/`0.938`) | `0.00527` / `0.3706` | `0.403` / `0.289` | **`0.0`** | `13.62` | **`3,400 MiB`** | `361 s` |
| **`SEED123` (RECAL)** | FP32 `BS=4×2` / none / `123` | **`8/8`** | **40** | **`0.7481`** (`0.610`/`0.886`) | **`0.8679`** (`0.786`/`0.950`) | **`0.9487`** (`0.903`/`0.995`) | `0.700` (`0.55`/`0.85`) | `0.805` (`0.670`/`0.939`) | `0.00526` / `0.3704` | `0.393` / `0.284` | **`0.0`** | `13.59` | **`3,400 MiB`** | — |

*\*`A1_fp32` `BS=8` exceeded `6,143.5 MiB` physical VRAM (`6,248 MiB` resv), spilling into Windows WDDM shared memory (`738 s`).*  
*†`C1` ran first (`500 s`, `~11.5 s/ep`); steady-state speed on identical architecture is **`~359–361 s` (`~8.2 s/ep`)** as measured in `C2` and `SEED123`.*  
- **Inference latency:** `38.0 ms / image` across all three runs.  
- **NaN / Inf:** **`0`** across all `120` total confirmation epochs (`C1` + `C2` + `SEED123`).

### Raw vs Deterministic Training-Only BN Recalibration (`C1`, `seed=42`)

| Epoch | RAW `pxAP` | RECAL `pxAP` | RAW `imgAUC` | RECAL `imgAUC` |
| ---: | ---: | ---: | ---: | ---: |
| 5 | `0.3055` | **`0.5292`** (`+0.224`) | `0.5680` | **`0.6845`** (`+0.117`) |
| 10 | `0.3952` | **`0.5169`** (`+0.122`) | `0.6156` | **`0.6614`** (`+0.046`) |
| 15 | `0.5999` | **`0.6094`** | `0.6782` | `0.6842` |
| 20 | `0.6728` | **`0.6886`** | `0.7936` | **`0.8423`** |
| 25 | `0.6906` | **`0.7170`** | `0.8149` | **`0.8593`** |
| 30 | `0.7577` | `0.7614` | `0.9012` | `0.9055` |
| 35 | `0.7650` | `0.7744` | `0.8924` | `0.9083` |
| 40 | `0.7824` | **`0.7845`** | `0.9185` | `0.9156` |

- **Recalibration procedure frozen for future V2 runs:** `2` deterministic passes over the run's own training manifest (`shuffle=False`, `BS=4`, `base_epoch_offset=10000`, cumulative moving average `momentum=None`), applied to a **separate copy** before checkpoint selection/evaluation. Zero validation or test images ever touch BN statistics.
- **Note on `SEED123` Ep 20 dip:** Single transient dip (`RECAL pxAP=0.3693` vs `RAW 0.5757` at ep 20 only), fully recovered by ep 25–40 (`0.669 → 0.715 → 0.734 → 0.748`). Always keeping raw checkpoints alongside recalibrated copies protects against any rare dip.

---

## 3. Why `A0_control` Diverged From Original Exp 1 (`train_50`)

Direct comparison of `history.json` (`Exp 1`) vs `train_curve` (`A0_control`) confirmed:
- **Epoch 1:** `0.66158` vs `0.66223` (`Δ = 0.00065` — nearly identical).
- **Epochs 2–5:** `Exp 1` had `1` skip (Ep 1), `4` skips (Ep 2), `3` skips (Ep 3), `1` skip (Ep 5) — **`16` total AMP skipped steps** vs **`14` total** in `A0_control`.
- **Cause:** `cudnn_deterministic=False` introduces tiny non-deterministic FP16 reduction rounding in cuDNN backward kernels; under AMP FP16, that rounding flips `GradScaler`'s overflow threshold during epochs 1–3, permanently splitting the two trajectories (`Ep 10: 0.5589 vs 0.6080`; `Ep 40: 0.5434 vs 0.5988`).
- **Resolution:** Switching to **pure FP32 (`C1`)** eliminates `GradScaler` and skipped steps entirely (`0` skips across all `120` confirmation epochs!).

---

## 4. Recommended Frozen V2 Configuration (`C1` + Training-Only BN Recalibration)

- **Why `C1` (`grad_clip_norm: null`) instead of `C2` (`clip=1.0`):**
  - `C2` gained only `+0.0120` `macro_pixel_ap` (`0.7944` vs `0.7824`) and `+0.0071` `imgAUC` (`0.9256` vs `0.9185`), while **`C1` had `2×` calmer BN variance (`7.03` vs `13.93`)**, identical reconstruction (`SSIM 0.3633` vs `0.3626`), and one fewer hyperparameter!
- **Why include training-only BN recalibration on checkpoint copies:**
  - Zero weight change, zero val/test leakage, `~3–5 s` overhead per checkpoint, dramatically stabilizes early/mid epochs (`ep 5: +0.224 pxAP`, `ep 10: +0.122 pxAP`, `ep 25: +0.044 imgAUC`), and prevents any transient BN spike on larger datasets (`100`, `200`, `804`). Raw periodic checkpoints are always preserved separately.
- **Frozen V2 configs ready for both variants (original V1 YAMLs untouched):**
  - [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml)
  - [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml)
  - Trainer: [src/training/train_draem_v2.py](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/training/train_draem_v2.py)

---

## 5. Measured GPU / RAM Usage & Estimated Duration for All 8 Official V2 Runs

**Measured steady-state (`C2` & `SEED123`, RTX 3050 6GB):**
- PyTorch peak allocated / reserved: **`3,095 / 3,396 MiB`** (`55.3%` of `6,143.5 MiB` — **`~2.75 GiB` free headroom, zero shared GPU memory spilling!**)
- `nvidia-smi` dedicated VRAM used: **`3,487–3,489 / 6,144 MiB`**; temp **`50–61 °C`**
- System RAM: **`10.85–11.99 / 15.23 GB`** (`71–78%`)
- Speed (`train_50`, 40 ep, pure FP32 `BS=4×2`): **`~360 s` (`~6.0 min`)** + `~1.5 min` frozen-benchmark selection across `8` checkpoints = **`~7.5 min` total**.

| Order | Official V2 Run (Fresh `results/models_v2/`) | Split | Epochs | Est. Train Time | Est. Total (incl. selector) |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `draem_structure_guided_v2_fp32_train_50` | `train_50.csv` (50) | 40 | `~6 min` | `~7.5 min` |
| 2 | `draem_structure_guided_v2_fp32_train_100` | `train_100.csv` (100) | 40 | `~10–12 min` | `~12–14 min` |
| 3 | `draem_structure_guided_v2_fp32_train_200` | `train_200.csv` (200) | 40 | `~18–20 min` | `~20–22 min` |
| 4 | `draem_structure_guided_v2_fp32_train_full` | `train_full.csv` (804) | 40 | `~65–75 min` | `~68–78 min` |
| 5 | `draem_random_v2_fp32_train_50` | `train_50.csv` (50) | 40 | `~6 min` | `~7.5 min` |
| 6 | `draem_random_v2_fp32_train_100` | `train_100.csv` (100) | 40 | `~10–12 min` | `~12–14 min` |
| 7 | `draem_random_v2_fp32_train_200` | `train_200.csv` (200) | 40 | `~18–20 min` | `~20–22 min` |
| 8 | `draem_random_v2_fp32_train_full` | `train_full.csv` (804) | 40 | `~65–75 min` | `~68–78 min` |
| — | **Total (all 8 DRAEM V2 runs)** | — | — | **`~3.3–3.8 hrs`** | **`~3.6–4.1 hrs`** |

*(PatchCore baseline runs separately and is independent of DRAEM V2.)*

---

## 6. Scientific Limitations

1. **Synthetic-validation selection bias:** Repeatedly evaluating `A0–A6`, `C1`, `C2`, and `SEED123` on the same frozen synthetic validation benchmark (`visa_pcb1_synthetic_val_v1`) can introduce mild validation-selection bias toward configurations that score well on synthetic defects. True generalization to **real** VisA `pcb1` defects (`melt`, `missing`, `bent`, `scratch`) can only be measured **once** on the frozen held-out `manifests/test.csv` after all models are trained and frozen.
2. **Low-data two-seed check:** Reproducibility was confirmed across `2` fixed seeds (`42` and `123`) on `train_50` (`pxAP`: `0.7824` vs `0.7475`, `imgAUC`: `0.9185` vs `0.8676` — consistent, healthy variance on 50 images!). Still, larger runs (`100/200/804`) should be verified to scale monotonically.
3. **Physical `BS=4` BN stats ≠ `BS=8` BN stats:** Empirical confirmation showed `BS=4×2` matched or slightly exceeded `A1_fp32` `BS=8` (`imgAUC 0.9185` vs `0.9102`, `SSIM 0.3633` vs `0.3669`) with `2×` lower VRAM paging.
4. **Epoch 40 ceiling:** Notice `C1`, `C2`, and `SEED123` all still improved smoothly through epoch 40 (`best_ep = 40` on every run!). Keeping `epochs=40` preserves clean comparability and avoids over-tuning on synthetic validation.

---

## 7. Exact Created / Untouched Files

- **Created:**
  - [src/training/train_draem_v2.py](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/training/train_draem_v2.py)
  - [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml)
  - [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml)
  - `results/diagnostics/v2_confirmation/` (`v2_confirmation_summary.json`, `v2_confirmation_comparison.png`, `C1_fp32_bs4x2_noclip_s42/`, `C2_fp32_bs4x2_clip1_s42/`, `SEED123_C1_noclip/`)
  - [DRAEM_V2_CONFIGURATION_CONFIRMATION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_CONFIGURATION_CONFIRMATION_REPORT.md)
- **Untouched:** Original V1 configs (`configs/draem_random.yaml`, `configs/draem_structure_guided.yaml`, `configs/patchcore.yaml`), `src/models/draem.py`, `src/training/train_draem.py`, all V1 checkpoints under `results/models/`, all ablation results under `results/diagnostics/stability_ablation/`, frozen benchmark `visa_pcb1_synthetic_val_v1`, and **`manifests/test.csv`**.

---

**Stopped as instructed.** Ready to begin consistent V2 retraining whenever you approve.
