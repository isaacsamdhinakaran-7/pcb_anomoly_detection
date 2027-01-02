# Module 2 — V2 Experiment 3 Report: Random DRAEM (200 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1, Module 1 V2 (`50, 100, 200, 804`), Module 2 Exps 1–2 (`50, 100`), and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID TRAINING, CHECKPOINT SELECTION, AND CALIBRATION COMPLETED**

*(PASS indicates successful training, valid frozen 16-candidate checkpoint selection, and non-degenerate clean-only calibration — **not** superiority over another model.)*

Random DRAEM V2 (`200` normal training images, pure FP32, `BS=4×2=8`, non-streaming accumulation) completed all `40 / 40` epochs cleanly with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, **`0` calibration threshold ties**, and flat **`3,898.0 MiB`** PyTorch reserved VRAM. The frozen selector chose **`epoch_035.pt` (`bn_recal`)**, achieving `macro_pixel_ap = 0.8692`, `macro_image_auroc = 0.9189`, and `macro_pixel_auroc = 0.9896`.

---

## 1. Frozen Methodology, RAM Safety & Dataset Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified before and after training, `0` mismatches**).
- **Config / Trainer / Runner:** [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml) | `src/training/train_draem_v2.py` | `run_official_v2_exp.py` (**`stream_accum=False`**, matching Module 1 Exp 3).
- **Config Fairness (`28` keys compared vs `draem_structure_guided_v2_fp32.yaml`):** **Exactly `3` intended differences** (`experiment_name`, `synthetic_mode`, `training.output_dir`). Identical architecture (`BatchNorm2d`, `base_width=64`), FP32 (`use_amp=false`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Preflight Non-Streaming RAM Verification:** Baseline RAM `10.43 / 15.23 GB` (`4.81 GB` free) → `200`-image cache `462.6 MiB` (`10.83 GB`) → `list(loader)` (`50` micro-batches) `565.4 MiB` (`11.40 / 15.23 GB`, `3.84 GB` free), confirming safe headroom for non-streaming accumulation. Actual measured peak during training was **`12.47 / 15.23 GB`** (`≥ 2.76 GB` free headroom throughout).
- **Dataset Verification:** `dataset/Visa_20220922` — `manifests/train_200.csv` (`200` normal, `200` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `train_50 ⊂ train_100 ⊂ train_200`, `train_200 ∩ val = 0`, identical to Module 1 Exp 3. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_random_v2_fp32_train_200/` (new & isolated).

---

## 2. Training Execution, Stability & Hardware Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (`40` epochs, incl. per-epoch 100-img val + ckpt) | **`26m09s` (`1,568.77 s`)** |
| Total End-to-End Wall Time (`task-695`, incl. 16-cand selection + BN recal + cal + plots) | **`35m59s`** |
| Cache Init Time | `5.33 s` (`200` train + `100` val) |
| Mean Epoch Time (`train_summary.json` / loop range) | **`39.22 s`** (`37.05–39.49 s`, loop mean `38.44 s`) |
| Optimizer Steps / Micro-batches / Samples per Epoch | **`25` / `50` / `200`** (`non-streaming`, `stream_accum=False`) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.58297 → 0.32830` (`L2: 0.01994 → 0.00315`, `SSIM: 0.54278 → 0.32381`, `Focal: 0.02025 → 0.00134`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.03196 → 0.00338`, `vSSIM: 0.57603 → 0.34361`, `vFP: 0.43315 → 0.10509` |
| Discriminative Max BN Variance | `3.13` (Ep 1) → jump `8.96` (Ep 6) → peak `11.75` (Ep 23) → `8.50` (Ep 40; winner Ep 35 BN recal: **`8.85`**) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,114.5 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,898.0` across all `40` epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (dead flat across all `40` epochs, zero WDDM paging) |
| GPU Utilization / Temperature Range | `8%–100%` / `61.0–65.0 °C` (peak **`65.0 °C`**) |
| System RAM Used / Process RSS Range | **`11.17–12.47 / 15.23 GB`** / `853.8–2,536.5 MiB` |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`weights_unchanged_verified: True`** (`40` BN layers recalibrated per copy, `2` passes, `400` training samples seen, `BS=4`, `base_epoch_offset=10000`, `source_manifest_only=true`, zero val/test access).
- **Notable observations:** `bn_recal` improved `macro_pixel_ap` at `6 / 8` epochs (major rescues at Ep 5: `0.6530 → 0.7469`, **`+0.0939`**, and Ep 25: `0.7995 → 0.8533`, **`+0.0538`**), while `raw` edged slightly ahead at Ep 30 (`0.8577` vs `0.8535`) and Ep 40 (`0.8685` vs `0.8666`). Winner: **`epoch_035.pt` `bn_recal` (`0.8692`)**.

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Img Rec | Px Rec | Exact Zero | Max BN Var | `lMin` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.6530` / `0.7469` | `0.7864` / `0.8274` | `0.8727` / `0.9517` | `0.6056` / `0.7317` | `0.7003` / `0.7620` | `0.585` / `0.615` | `0.707` / `0.824` | `0.0` / `0.0` | `3.42` / `3.29` | `-5.35` / `-2.24` |
| 10 | `raw` / `bn_recal` | True / True | `0.7854` / `0.7866` | `0.8678` / `0.8750` | `0.9751` / `0.9748` | `0.7765` / `0.7768` | `0.7944` / `0.7963` | `0.640` / `0.635` | `0.860` / `0.853` | `0.0` / `0.0` | `9.50` / `9.18` | `-4.39` / `-3.80` |
| 15 | `raw` / `bn_recal` | True / True | `0.7902` / `0.7918` | `0.8076` / `0.8003` | `0.9712` / `0.9688` | `0.8069` / `0.8108` | `0.7735` / `0.7729` | `0.560` / `0.565` | `0.842` / `0.843` | `0.0` / `0.0` | `6.22` / `6.02` | `-2.40` / `-2.57` |
| 20 | `raw` / `bn_recal` | True / True | `0.8105` / `0.8204` | `0.8333` / `0.8530` | `0.9642` / `0.9657` | `0.8233` / `0.8340` | `0.7977` / `0.8069` | `0.635` / `0.635` | `0.857` / `0.875` | `0.0` / `0.0` | `6.29` / `6.34` | `-2.72` / `-2.94` |
| 25 | `raw` / `bn_recal` | True / True | `0.7995` / `0.8533` | `0.8337` / `0.8934` | `0.9850` / `0.9906` | `0.7828` / `0.8443` | `0.8163` / `0.8622` | `0.600` / `0.685` | `0.838` / `0.903` | `0.0` / `0.0` | `10.13` / `9.54` | `-2.74` / `-3.15` |
| 30 | `raw` / `bn_recal` | True / True | `0.8577` / `0.8535` | `0.9028` / `0.8961` | `0.9855` / `0.9843` | `0.8727` / `0.8715` | `0.8427` / `0.8355` | `0.670` / `0.670` | `0.923` / `0.913` | `0.0` / `0.0` | `8.94` / `8.79` | `-3.79` / `-3.78` |
| 35 | `raw` | True | `0.8666` | `0.9145` | `0.9893` | `0.8727` | `0.8604` | `0.720` | `0.926` | `0.0` | `8.91` | `-3.01` |
| **35** | **`bn_recal`** | **True** | **`0.8692`** | **`0.9189`** | **`0.9896`** | **`0.8751`** | **`0.8634`** | **`0.720`** | **`0.930`** | **`0.0`** | **`8.85`** | **`-3.07`** |
| 40 | `raw` / `bn_recal` | True / True | `0.8685` / `0.8666` | `0.9120` / `0.9102` | `0.9889` / `0.9886` | `0.8794` / `0.8781` | `0.8576` / `0.8552` | `0.635` / `0.655` | `0.929` / `0.927` | `0.0` / `0.0` | `8.50` / `8.62` | `-3.07` / `-3.01` |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/best_validated.pt) (`324.69 MB`, source: `epoch_035.pt`, variant: **`bn_recal`**).
- **Reload Verification:** Exact match (`0.8692 / 0.9189 / 0.9896`, `eligible=True`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` *(in-distribution)* | `0.9548` | `0.9944` | `0.8751` | `0.8500` | `0.9431` |
| `structure_guided` *(OOD synthetic)* | `0.8830` | `0.9848` | `0.8634` | `0.5900` | `0.9171` |
| **Macro Average (50 / 50)** | **`0.9189`** | **`0.9896`** | **`0.8692`** | **`0.7200`** | **`0.9301`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.529536`** |
| **`pixel_threshold`** | **`0.199446`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.140401 / 0.276611 ± 0.122669 / 0.232577 / 0.529536 / 0.726715 / 0.738994` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | **`0.00327` / `0.32527`** |
| `clean_logit_diff` (Min / Mean / Max) | `-3.07` / `-2.10` / `+1.46` |
| `clean_exact_zero_frac` / `bottom_to_interior_ratio` | **`0.000000`** / `0.60` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`43.82 ms / image`** (`validation_calibration.json`; `42.13 ms` in selection pass) |

---

## 5. Objective Comparison: M1 Exp 3 (`SG`, 200) vs M2 Exp 3 (`Random`, 200) & Random Scaling (`50 → 100 → 200`)

| Metric | M1 Exp 3 (`SG 200`) | M2 Exp 3 (`RAND 200`) | `RAND − SG` | `RAND 50` | `RAND 100` | `RAND 200` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected Checkpoint | Ep `35` `bn_recal` | Ep `35` `bn_recal` | identical | Ep `40` `bn_recal` | Ep `35` `bn_recal` | Ep `35` `bn_recal` |
| Eligible Candidates | `16 / 16` | `16 / 16` | `0` | `16 / 16` | `16 / 16` | `16 / 16` |
| **Macro Pixel AP** *(50/50)* | `0.8476` | **`0.8692`** | **`+0.0216`** | `0.7898` | `0.8238` | **`0.8692`** |
| **Macro Image AUROC** *(50/50)* | **`0.9451`** | `0.9189` | **`-0.0262`** | `0.8488` | `0.8910` | **`0.9189`** |
| **Macro Pixel AUROC** *(50/50)* | `0.9584` | **`0.9896`** | **`+0.0312`** | `0.9657` | `0.9863` | **`0.9896`** |
| **Macro Image Recall** (`q=0.95`) | **`0.8200`** | `0.7200` | **`-0.1000`** | `0.6150` | `0.6600` | **`0.7200`** |
| **Macro Pixel Recall** (`q=0.995`) | `0.9019` | **`0.9301`** | **`+0.0282`** | `0.8556` | `0.8959` | **`0.9301`** |
| `random_v2` PxAP / ImgAUC / PxAUC | `0.7253 / 0.8990 / 0.9170` | **`0.8751 / 0.9548 / 0.9944`** | `+0.1498 / +0.0558 / +0.0774` | `0.7854 / 0.9186 / 0.9488` | `0.8241 / 0.9422 / 0.9832` | **`0.8751 / 0.9548 / 0.9944`** |
| `random_v2` Img Rec / Px Rec | `0.7000 / 0.8069` | **`0.8500 / 0.9431`** | `+0.1500 / +0.1362` | `0.7700 / 0.8469` | `0.8300 / 0.8844` | **`0.8500 / 0.9431`** |
| `structure_guided` PxAP / ImgAUC / PxAUC | **`0.9698 / 0.9912 / 0.9998`** | `0.8634 / 0.8830 / 0.9848` | `-0.1064 / -0.1082 / -0.0150` | `0.7942 / 0.7790 / 0.9825` | `0.8235 / 0.8397 / 0.9894` | `0.8634 / 0.8830 / 0.9848` |
| `structure_guided` Img Rec / Px Rec | **`0.9400 / 0.9969`** | `0.5900 / 0.9171` | **`-0.3500 / -0.0798`** | `0.4600 / 0.8643` | `0.4900 / 0.9074` | `0.5900 / 0.9171` |
| Clean Recon `L2` / `SSIM` | `0.00348 / 0.32887` | **`0.00327 / 0.32527`** | `-0.00021 / -0.00360` | `0.00516 / 0.36893` | `0.00429 / 0.35094` | **`0.00327 / 0.32527`** |
| Clean Score Mean ± Std | **`0.2678 ± 0.0996`** | `0.2766 ± 0.1227` | `+0.0089 / +0.0230` | `0.3050 ± 0.0817` | `0.2907 ± 0.0929` | `0.2766 ± 0.1227` |
| `image_threshold` / `pixel_threshold` | `0.497516 / 0.171789` | `0.529536 / 0.199446` | `+0.0320 / +0.0277` | `0.485959 / 0.240322` | `0.509324 / 0.210034` | `0.529536 / 0.199446` |
| Discriminative Max BN Var | **`6.15`** | `8.85` | `+2.70` | `5.03` | `11.34` | `8.85` |
| Training Duration (`40` ep) | **`25m45s` (`1,544.60 s`)** | `26m09s` (`1,568.77 s`) | `+24.17 s` | `10m15s` | `15m48s` | `26m09s` |
| Inference Latency (`CUDA`) | **`40.18 ms / image`** | `43.82 ms / image` | `+3.64 ms` | `40.51 ms` | `40.08 ms` | `43.82 ms` |
| Peak Resv / `nvidia-smi` VRAM | `3,898.0 / 3,989.0 MiB` | `3,898.0 / 3,989.0 MiB` | **`0.0 MiB`** | `3,902.0 / 3,993.0` | `3,898.0 / 3,989.0` | `3,898.0 / 3,989.0` |
| Max GPU Temp / Peak System RAM | `65.0 °C / 11.55 GB` | `65.0 °C / 12.47 GB` | `0.0 °C / +0.92 GB` | `64.0 °C / 11.82` | `66.0 °C / 13.24` | `65.0 °C / 12.47` |

### Objective Interpretation (Including Non-Monotonic Trends)
- **Strong, monotonic Random V2 scaling (`50 → 100 → 200`):** Every primary metric, recall, and reconstruction loss improved monotonically (`macro_pixel_ap: +0.0794`, `macro_image_auroc: +0.0701`, `macro_pixel_recall: +0.0745`, `clean_recon_ssim: -0.04366`).
- **Clear divergence in metric preferences at `200` images:**
  - **Random V2 (`200`)** outperformed Structure-Guided V2 (`200`) on **`macro_pixel_ap` (`0.8692` vs `0.8476`)**, **`macro_pixel_auroc` (`0.9896` vs `0.9584`)**, **`macro_pixel_recall` (`0.9301` vs `0.9019`)**, and reconstruction (`L2 0.00327` vs `0.00348`, `SSIM 0.32527` vs `0.32887`).
  - **Structure-Guided V2 (`200`)** outperformed Random V2 (`200`) on **`macro_image_auroc` (`0.9451` vs `0.9189`)**, **`macro_image_recall` (`0.8200` vs `0.7200`)**, and **`structure_guided` image recall (`0.9400` vs `0.5900`, `+35` pp)** — a pattern driven by Random's wider clean-score tail (`std = 0.1227` vs `0.0996`, pushing `img_thr` to `0.5295`) and weaker peak response on component defects like `pin_bend` (`0.4375` vs `0.7662`).
- **Non-monotonic Random V2 observations:**
  - `structure_guided` pixel AUROC dipped slightly from `100 → 200` (`0.9894 → 0.9848`, `Δ = -0.0046`), even while `sg.pixel_ap` rose (`0.8235 → 0.8634`).
  - `clean_score_std` widened monotonically (`0.0817 → 0.0929 → 0.1227`), raising `image_threshold` (`0.4860 → 0.5093 → 0.5295`).
  - `disc_max_bn_var` was non-monotonic (`5.03 → 11.34 → 8.85`), and `latency_ms` ticked up slightly (`40.51 → 40.08 → 43.82 ms`).

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/training_curves.png) — smooth downward loss (`0.5830 → 0.3283`) with crisp LR step-down after Ep 28; normal val `vSSIM` (`0.5760 → 0.3436`) and `vFP` (`0.4331 → 0.1051`) converge cleanly; `disc_max_bn_var` jumped at Ep 6 (`8.96`) and Ep 23 (`11.75`) then settled to `8.50` at Ep 40; VRAM flat at `3,898.0 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/validation_heatmaps.png) (`vmax=0.7020`):
  - `clean_0000` cooled sharply to **`0.1701`** (vs `0.2575` at 100 images); `clean_0078` at **`0.2484`**.
  - `random_v2_0000` (off-board white scratch on dark foam) scored **`0.1688`** — still missed at `200` images.
  - `structure_guided_0000` (`transducer_damage`, **`0.8728`**) and `random_v2_0078` (`irregular_poly`, **`0.9844`**) localized sharply.
  - `structure_guided_0078` (`pin_bend`) scored **`0.4375`** (still below `img_thr = 0.529536`).
- **Scientific limitations:** Synthetic validation (`visa_pcb1_synthetic_val_v1`) evaluates synthetic defect distributions only; real VisA `pcb1` defect accuracy remains unmeasured until `manifests/test.csv` is evaluated once after Module 2 Exp 4 (`804`) and Module 3 (PatchCore) are frozen. Single fixed seed (`42`) per official run.

---

## 7. Exact Artifact Locations (`results/models/draem_random_v2_fp32_train_200/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/best_validated.pt) (`324.69 MB`, Ep `35`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_200/validation_heatmaps.png)

---

**Stopped after Module 2 V2 Experiment 3 as instructed.** No Module 2 Experiment 4 (`804`), PatchCore, or held-out test evaluation was launched.
