# Module 2 — V2 Experiment 4 Report: Random DRAEM (Full 804 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — Final experiment of Module 2; all 8 official DRAEM V2 models (`SG` + `Random`), V1 models, and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID TRAINING, CHECKPOINT SELECTION, AND CALIBRATION COMPLETED**

*(PASS indicates successful training, valid frozen 16-candidate checkpoint selection, and non-degenerate clean-only calibration — **not** superiority over another model.)*

Random DRAEM V2 (`train_full`, `804` normal training images, pure FP32, `BS=4×2=8`, `--stream-accum`) completed all `40 / 40` epochs cleanly with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, **`0` calibration threshold ties**, and flat **`3,898.0 MiB`** PyTorch reserved VRAM. The frozen selector chose **`epoch_040.pt` (`raw`)**, achieving:
- **Macro (50 / 50):** `pixel_ap = 0.9391`, `image_auroc = 0.9615`, `pixel_auroc = 0.9990`, `image_recall = 0.8400`, `pixel_recall = 0.9818`
- **`random_v2` *(in-distribution)*:** `pixel_ap = 0.9559`, `image_auroc = 0.9733`, `pixel_auroc = 0.9992`, `image_recall = 0.9100`, `pixel_recall = 0.9860`
- **`structure_guided` *(OOD synthetic)*:** `pixel_ap = 0.9224`, `image_auroc = 0.9496`, `pixel_auroc = 0.9989`, `image_recall = 0.7700`, `pixel_recall = 0.9776`

*(Synthetic validation results do **not** establish real VisA `pcb1` defect accuracy; `manifests/test.csv` remains completely untouched.)*

---

## 1. Frozen Methodology, Fairness, Runner Checksum & RAM Safety Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified before and after training, `0` mismatches**).
- **Runner Checksum Verified:** `run_official_v2_exp.py` (`36,664` bytes, SHA-256: **`93d0921ab2dbeb18a1e31c1fb12625e782323c8571306a6f2710019cc78ff1f9`**) — identical to Module 1 Exp 4.
- **Config / Fairness (`28` keys compared vs `draem_structure_guided_v2_fp32.yaml`):** **Exactly `3` intended differences** (`experiment_name`, `synthetic_mode`, `training.output_dir`). Identical architecture (`BatchNorm2d`, `base_width=64`), pure FP32 (`use_amp=false`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Phase 2 RAM Safety & Streaming Accumulation:**
  - Preflight cache check: baseline RAM `11.27 / 15.23 GB` (`3.96 GB` free) → `804`-image cache `1,791.4 MiB` (`12.55 / 15.23 GB`, `2.68 GB` free, `27.96 s`).
  - `--stream-accum` buffered at most `2` micro-batches (`~14 MiB`) instead of materializing all `201` (`~1.4 GiB`), preserving exact sample-weighted gradients (`201` micro-batches → **`101` optimizer steps/epoch**, incomplete final group **`last_group_micros = 1`, `last_group_samples = 4`** verified on all `40` epochs).
- **Dataset Integrity:** `dataset/Visa_20220922` — `manifests/train_full.csv` (`804` normal, `804` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `train_50 ⊂ train_100 ⊂ train_200 ⊂ train_full = True`, `train_full ∩ val = 0`, identical to Module 1 Exp 4. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_random_v2_fp32_train_full/` (new & isolated).

---

## 2. Training Execution, Stability & Hardware Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (`40` epochs, incl. per-epoch 100-img val + ckpt) | **`1h36m24s` (`5,783.95 s`)** |
| Total End-to-End Wall Time (`task-727`, incl. 16-cand selection + BN recal + cal + plots) | **`1h57m21s`** (`~20m57s` selection/calibration/plots) |
| Cache Init Time | `24.91 s` (`804` train + `100` val) |
| Mean Epoch Time (`train_summary.json` / steady-state Ep 3–40) | **`144.60 s`** *(steady-state `132.41–138.69 s`, mean **`135.08 s`**; one-time Ep 2 OS working-set trim `463.48 s`)* |
| Optimizer Steps / Micro-batches / Samples per Epoch | **`101` / `201` / `804`** (`last_group_micros=1`, `last_group_samples=4`) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.48841 → 0.30558` (`L2: 0.01205 → 0.00235`, `SSIM: 0.46623 → 0.30268`, `Focal: 0.01013 → 0.00055`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.00832 → 0.00257`, `vSSIM: 0.43399 → 0.32240`, `vFP: 0.21868 → 0.05082` |
| Discriminative Max BN Variance | `7.19` (Ep 1) → min `4.04` (Ep 6) → peak `24.60` (Ep 28) → **`15.80`** (Ep 40, `raw` winner) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,110.8 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,898.0` across all `40` epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (dead flat across all `40` epochs, zero WDDM paging) |
| GPU Utilization / Temperature Range | `0%–100%` / `62.0–64.0 °C` (peak **`64.0 °C`**) |
| System RAM Used / Available / Process RSS Range | **`10.32–13.05 / 15.23 GB`** (`2.19–4.91 GB` free) / `939.3–3,300.3 MiB` |

*(Health checks completed as requested: 10-min early check flagged Ep 2's one-time Windows working-set trim `RSS 3,300 → 1,641 MiB`; 5-min follow-up confirmed steady-state recovery to `133.4–136.6 s/ep` at `99%` GPU util; midpoint check at Ep 24 confirmed smooth convergence `Total=0.3204`, `vSSIM=0.3336`, `vFP=0.0603`, `0` NaN/Inf.)*

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`weights_unchanged_verified: True`** (`40` BN layers recalibrated per copy, `2` passes, `1,608` training samples seen per recalibration, `BS=4`, `base_epoch_offset=10000`, `source_manifest_only=true`, zero val/test access).
- **Notable observations:** `bn_recal` improved `macro_pixel_ap` at epochs `15, 20, 25, 30, 35`, while **`raw` won at epochs `5, 10, 40`** — with **`epoch_040.pt` `raw` (`0.9391`)** narrowly edging `epoch_040.pt` `bn_recal` (`0.9383`).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Img Rec | Px Rec | Exact Zero | Max BN Var | `lMin` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.8248` / `0.8118` | `0.8564` / `0.8498` | `0.9803` / `0.9814` | `0.8230` / `0.8111` | `0.8266` / `0.8126` | `0.610` / `0.600` | `0.873` / `0.862` | `0.0` / `0.0` | `4.06` / `4.06` | `-2.93` / `-3.16` |
| 10 | `raw` / `bn_recal` | True / True | `0.8679` / `0.8555` | `0.9082` / `0.8888` | `0.9920` / `0.9929` | `0.8897` / `0.8802` | `0.8462` / `0.8308` | `0.685` / `0.630` | `0.931` / `0.914` | `0.0` / `0.0` | `7.79` / `7.80` | `-3.24` / `-3.13` |
| 15 | `raw` / `bn_recal` | True / True | `0.9032` / `0.9053` | `0.9437` / `0.9391` | `0.9951` / `0.9957` | `0.9135` / `0.9235` | `0.8928` / `0.8872` | `0.715` / `0.720` | `0.959` / `0.954` | `0.0` / `0.0` | `14.84` / `15.46` | `-3.72` / `-3.96` |
| 20 | `raw` / `bn_recal` | True / True | `0.8828` / `0.8924` | `0.9484` / `0.9552` | `0.9927` / `0.9936` | `0.8799` / `0.8902` | `0.8857` / `0.8946` | `0.840` / `0.820` | `0.922` / `0.938` | `0.0` / `0.0` | `12.84` / `14.63` | `-4.44` / `-4.54` |
| 25 | `raw` / `bn_recal` | True / True | `0.9083` / `0.9256` | `0.9359` / `0.9562` | `0.9972` / `0.9982` | `0.9211` / `0.9408` | `0.8956` / `0.9104` | `0.760` / `0.765` | `0.961` / `0.974` | `0.0` / `0.0` | `18.26` / `18.76` | `-6.30` / `-6.36` |
| 30 | `raw` / `bn_recal` | True / True | `0.9304` / `0.9350` | `0.9548` / `0.9619` | `0.9982` / `0.9986` | `0.9522` / `0.9524` | `0.9087` / `0.9177` | `0.820` / `0.805` | `0.970` / `0.976` | `0.0` / `0.0` | `17.93` / `17.68` | `-4.04` / `-4.04` |
| 35 | `raw` / `bn_recal` | True / True | `0.9311` / `0.9340` | `0.9549` / `0.9578` | `0.9986` / `0.9988` | `0.9536` / `0.9548` | `0.9086` / `0.9132` | `0.835` / `0.825` | `0.978` / `0.981` | `0.0` / `0.0` | `17.08` / `17.16` | `-4.65` / `-4.52` |
| **40** | **`raw`** | **True** | **`0.9391`** | **`0.9615`** | **`0.9990`** | **`0.9559`** | **`0.9224`** | **`0.840`** | **`0.982`** | **`0.0`** | **`15.80`** | **`-4.50`** |
| 40 | `bn_recal` | True | `0.9383` | `0.9593` | `0.9991` | `0.9560` | `0.9206` | `0.820` | `0.981` | `0.0` | `15.77` | `-4.54` |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/best_validated.pt) (`324.69 MB`, source: `epoch_040.pt`, variant: **`raw`**).
- **Reload Verification:** Exact match (`0.9391 / 0.9615 / 0.9990`, `eligible=True`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` *(in-distribution)* | `0.9733` | `0.9992` | `0.9559` | `0.9100` | `0.9860` |
| `structure_guided` *(OOD synthetic)* | `0.9496` | `0.9989` | `0.9224` | `0.7700` | `0.9776` |
| **Macro Average (50 / 50)** | **`0.9615`** | **`0.9990`** | **`0.9391`** | **`0.8400`** | **`0.9818`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.489566`** |
| **`pixel_threshold`** | **`0.159572`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.098891 / 0.242649 ± 0.129771 / 0.201771 / 0.489566 / 0.641746 / 0.683388` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | **`0.00235` / `0.30213`** |
| `clean_logit_diff` (Min / Mean / Max) | `-4.50` / `-2.93` / `+1.56` |
| `clean_exact_zero_frac` / `bottom_to_interior_ratio` | **`0.000000`** / `0.55` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`40.51 ms / image`** (`validation_calibration.json`; `38.05 ms` in selection pass) |

---

## 5. Objective Comparison vs Module 1 Exp 4 (`SG`, 804 Normal Images)

| Metric | M1 Exp 4 (`SG 804`) | M2 Exp 4 (`RAND 804`) | `RAND − SG` |
| --- | ---: | ---: | ---: |
| Selected Checkpoint | Ep `35` `raw` | Ep `40` `raw` | `+5 ep` |
| Eligible Candidates | `16 / 16` | `16 / 16` | `0` |
| **Macro Pixel AP** *(50/50)* | `0.8967` | **`0.9391`** | **`+0.0424`** |
| **Macro Image AUROC** *(50/50)* | **`0.9717`** | `0.9615` | **`-0.0102`** |
| **Macro Pixel AUROC** *(50/50)* | `0.9690` | **`0.9990`** | **`+0.0300`** |
| **Macro Image Recall** (`q=0.95`) | **`0.9400`** | `0.8400` | **`-0.1000`** |
| **Macro Pixel Recall** (`q=0.995`) | `0.9329` | **`0.9818`** | **`+0.0489`** |
| `random_v2` PxAP / ImgAUC / PxAUC | `0.8065 / 0.9438 / 0.9382` | **`0.9559 / 0.9733 / 0.9992`** | `+0.1494 / +0.0295 / +0.0610` |
| `random_v2` Img Rec / Px Rec | `0.8800 / 0.8658` | **`0.9100 / 0.9860`** | `+0.0300 / +0.1202` |
| `structure_guided` PxAP / ImgAUC / PxAUC | **`0.9869 / 0.9995 / 0.9999`** | `0.9224 / 0.9496 / 0.9989` | `-0.0645 / -0.0499 / -0.0010` |
| `structure_guided` Img Rec / Px Rec | **`1.0000 / 1.0000`** | `0.7700 / 0.9776` | **`-0.2300 / -0.0224`** |
| Clean Recon `L2` / `SSIM` | `0.00244 / 0.30305` | **`0.00235 / 0.30213`** | `-0.00009 / -0.00092` |
| Clean Score Mean ± Std | **`0.1817 ± 0.0942`** | `0.2426 ± 0.1298` | `+0.0609 / +0.0356` |
| `image_threshold` / `pixel_threshold` | **`0.381464 / 0.091470`** | `0.489566 / 0.159572` | `+0.1081 / +0.0681` |
| Discriminative Max BN Var | `51.86` | **`15.80`** | `-36.06` |
| Training / Total Wall Duration | `1h29m56s` / `1h50m53s` | `1h36m24s` / `1h57m21s` | `+6m28s` / `+6m28s` |
| Inference Latency (`CUDA`) | **`39.95 ms / image`** | `40.51 ms / image` | `+0.56 ms` |
| Peak Resv / `nvidia-smi` VRAM | `3,898.0 / 3,989.0 MiB` | `3,898.0 / 3,989.0 MiB` | **`0.0 MiB`** |
| Max GPU Temp / Peak System RAM | `65.0 °C / 13.42 GB` | **`64.0 °C / 13.05 GB`** | `-1.0 °C / -0.37 GB` |

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/training_curves.png) — textbook monotonic convergence (`Total 0.4884 → 0.3056`), crisp LR step-down after Ep 28; normal val `vSSIM` (`0.4340 → 0.3224`) and `vFP` (`0.2187 → 0.0508`, brief early spike `0.2291` at Ep 7); `disc_max_bn_var` stayed calmer than SG `804` (`24.60` peak vs `53.78`); VRAM dead flat at `3,898.0 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/validation_heatmaps.png) (`vmax=0.7062`):
  - `clean_0000` (`0.1644`) shows a small faint cyan patch on the lower-right foam; `clean_0078` (`0.3582`) shows a localized faint cyan streak between the transducers (below `img_thr = 0.4896`).
  - `random_v2_0000` (off-board white scratch): faintly lit cyan (`0.1807` vs clean `0.1644` — finally showing slight response, though still well below `img_thr`).
  - `structure_guided_0000` (`transducer_damage`, **`0.9619`**) and `random_v2_0078` (`irregular_poly`, **`0.9918`**) localized sharply.
  - `structure_guided_0078` (`pin_bend`, **`0.6282`**) crossed `img_thr = 0.4896` cleanly (vs SG `804` **`0.8503`**).
- **Scientific limitations:** Synthetic validation (`visa_pcb1_synthetic_val_v1`) does **not** establish real VisA `pcb1` defect accuracy; `manifests/test.csv` remains completely untouched until Module 3 (PatchCore) is completed and all models are frozen. Single fixed seed (`42`).

---

## 7. Exact Artifact Locations (`results/models/draem_random_v2_fp32_train_full/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/best_validated.pt) (`324.69 MB`, Ep `40`, `raw`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_full/validation_heatmaps.png)

---

**Experiment 4 PASSED all required checks.** See [MODULE_2_V2_COMPLETION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_2_V2_COMPLETION_REPORT.md) for the complete 8-model DRAEM V2 comparison and Module 3 (PatchCore) readiness summary.
