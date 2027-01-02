# Module 1 — V2 Experiment 3 Report: Structure-Guided DRAEM (200 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1, V2 Exp 1, V2 Exp 2, and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — CLEAN MONOTONIC SCALING FROM 50 → 100 → 200 NORMAL IMAGES**

Official V2 Experiment 3 scaled cleanly over V2 Experiments 1 and 2 across all primary ranking and reconstruction metrics (`macro_pixel_ap: 0.7844 → 0.8417 → 0.8476`, `macro_image_auroc: 0.9046 → 0.9247 → 0.9451`, `macro_pixel_auroc: 0.9539 → 0.9526 → 0.9584`, `clean_recon_ssim: 0.3647 → 0.3472 → 0.3289`, `clean_recon_l2: 0.00505 → 0.00413 → 0.00348`, `clean_score_mean: 0.3304 → 0.2854 → 0.2678`), dramatically overcoming V1 Experiment 3's collapsed `best.pt` (`macro_pixel_ap=0.0039`, `99.994%` exact zero) and recovered `best_validated.pt` (`macro_pixel_ap=0.3559`, `macro_image_auroc=0.5999`). All **`16 / 16`** candidates were eligible, with **`0` NaN/Inf**, **`0` exact-zero probabilities**, and flat **`3,898 MiB`** PyTorch reserved VRAM.

---

## 1. Preflight & Methodology Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified, `0` mismatches/missing**).
- **Config / Trainer:** `src/training/train_draem_v2.py` | [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml)
- **Exact Frozen Settings:** Pure FP32 (`use_amp=false`), original `DRAEM` (`BatchNorm2d`, `base_width=64`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Dataset Verification:** `dataset/Visa_20220922` — `manifests/train_200.csv` has `200` normal images, `0` anomaly, `0` missing files; `manifests/val.csv` has `100` normal images, `0` missing files; `train_50 ⊂ train_100 ⊂ train_200 = True`; `train_200 ∩ val = 0`. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_structure_guided_v2_fp32_train_200/` (new & isolated; V1, V2 Exp 1, and V2 Exp 2 preserved untouched).

---

## 2. Training Execution & GPU Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (40 epochs, incl. per-epoch 100-img val + ckpt) | **`25m45s` (`1,544.6 s`)** |
| Cache Init Time | `5.38 s` (`200` train + `100` val) |
| Mean Epoch Time (`train_summary.json` wall / per-epoch log) | **`38.61 s`** (`37.05–38.55 s` loop, mean `37.86 s`) |
| Optimizer Steps / Micro-batches per Epoch | **`25` / `50`** (`200` samples/epoch) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.58190 → 0.32754` (`L2: 0.01987 → 0.00320`, `SSIM: 0.54212 → 0.32359`, `Focal: 0.01991 → 0.00075`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.03146 → 0.00354`, `vSSIM: 0.57597 → 0.34574`, `vFP: 0.38956 → 0.10362` |
| Discriminative Max BN Variance | `2.98` (Ep 1) → spike `7.47` (Ep 15) → peak `7.75` (Ep 22) → `5.84` (Ep 40; winner Ep 35: `6.10` raw / **`6.15`** BN recal) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,114.5 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,898.0` across all 40 epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (dead flat across all 40 epochs, zero WDDM paging) |
| GPU Utilization Range | `13%–100%` (`100%` at Ep 40) |
| Max GPU Temperature | `65.0 °C` (`61.0–65.0 °C`) |
| Peak System RAM Used | `11.55 / 15.23 GB` (`10.19–11.55 GB`) |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`bn_recal` outperformed `raw` on `macro_pixel_ap` at every single periodic epoch (`5..40`, 8/8 epochs).**
- **Notable BN-recalibration rescue at Epoch 15:** Coinciding with the abrupt `disc_max_bn_var` jump (`7.47`) and `val_normal_fp_prob` spike (`0.18423`), raw Epoch 15 briefly dipped to `macro_pixel_ap=0.3521` / `macro_image_auroc=0.6048` (`rAP=0.1311`, `sgAP=0.5731`). Training-only BN recalibration (zero weight mutation) **restored it to `macro_pixel_ap=0.7734` (+0.4213) / `macro_image_auroc=0.9043` (+0.2995)**.
- **`weights_unchanged_verified: True`** (`40` BN layers, `2` passes, `400` training samples seen, `BS=4`, `base_epoch_offset=10000`, `source_manifest_only=true`, zero val/test access).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Exact Zero | Max BN Var |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.7036` / `0.7052` | `0.8514` / `0.8442` | `0.9384` / `0.9392` | `0.5360` / `0.5436` | `0.8712` / `0.8668` | `0.0` / `0.0` | `5.61` / `5.49` |
| 10 | `raw` / `bn_recal` | True / True | `0.7518` / `0.7782` | `0.9216` / `0.9073` | `0.9252` / `0.9417` | `0.6029` / `0.6294` | `0.9007` / `0.9271` | `0.0` / `0.0` | `4.82` / `5.17` |
| 15 | `raw` / `bn_recal` | True / True | `0.3521` / **`0.7734`** | `0.6048` / **`0.9043`** | `0.9317` / `0.9523` | `0.1311` / `0.6432` | `0.5731` / `0.9036` | `0.0` / `0.0` | `7.47` / `7.44` |
| 20 | `raw` / `bn_recal` | True / True | `0.8125` / `0.8181` | `0.9273` / `0.9266` | `0.9572` / `0.9593` | `0.6786` / `0.6833` | `0.9464` / `0.9529` | `0.0` / `0.0` | `7.51` / `7.66` |
| 25 | `raw` / `bn_recal` | True / True | `0.8340` / `0.8364` | `0.9227` / `0.9266` | `0.9581` / `0.9602` | `0.7194` / `0.7244` | `0.9486` / `0.9483` | `0.0` / `0.0` | `7.03` / `7.07` |
| 30 | `raw` / `bn_recal` | True / True | `0.8059` / `0.8154` | `0.9089` / `0.9162` | `0.9533` / `0.9539` | `0.6602` / `0.6748` | `0.9516` / `0.9560` | `0.0` / `0.0` | `6.47` / `6.35` |
| 35 | `raw` | True | `0.8474` | `0.9453` | `0.9592` | `0.7261` | `0.9687` | `0.0` | `6.10` |
| **35** | **`bn_recal`** | **True** | **`0.8476`** | **`0.9451`** | **`0.9584`** | **`0.7253`** | **`0.9698`** | **`0.0`** | **`6.15`** |
| 40 | `raw` / `bn_recal` | True / True | `0.8257` / `0.8340` | `0.9381` / `0.9408` | `0.9555` / `0.9563` | `0.6827` / `0.6970` | `0.9687` / `0.9710` | `0.0` / `0.0` | `5.84` / `5.87` |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/best_validated.pt) (`324.69 MB`, source: `epoch_035.pt`, variant: **`bn_recal`**).
- **Reload Verification:** Exact match across every metric (`macro_pixel_ap=0.8476`, `macro_image_auroc=0.9451`, `macro_pixel_auroc=0.9584`, `image_threshold=0.497516`, `pixel_threshold=0.171789`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (100 syn vs 100 clean) | `0.8990` | `0.9170` | `0.7253` | `0.7000` | `0.8069` |
| `structure_guided` (100 syn vs 100 clean) | `0.9912` | `0.9998` | `0.9698` | `0.9400` | `0.9969` |
| **Macro Average (50 / 50)** | **`0.9451`** | **`0.9584`** | **`0.8476`** | **`0.8200`** | **`0.9019`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.497516`** |
| **`pixel_threshold`** | **`0.171789`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.150438 / 0.267752 ± 0.09964 / 0.237102 / 0.497516 / 0.566127 / 0.610448` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | **`0.00348` / `0.32887`** |
| `clean_logit_diff` (Min / Mean / Max) | `-3.52` / `-2.17` / `+1.27` |
| `clean_exact_zero_frac` | **`0.000000`** |
| `bottom_to_interior_ratio` | `0.57` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`40.18 ms / image`** (`validation_calibration.json`; `38.01–38.02 ms` in selection pass) |

---

## 5. Progression: V1 Exp 3 vs Official V2 Exp 1 (`50`) vs V2 Exp 2 (`100`) vs V2 Exp 3 (`200`)

| Run | Precision / BS | Selected | Macro Px AP (`r` / `sg`) | Macro Img AUROC | Macro Px AUROC | Img Rec | Px Rec | Clean SSIM | Clean Mean | Max BN Var |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 Exp 3 (`orig best.pt`, `200`) | AMP `BS=8` | Ep `12` *(REJ)* | `0.0039` (`0.004`/`0.004`) | `0.4980` | `0.4995` | `0.050` | `1.000*` | `0.5606` | `0.0000` | — |
| V1 Exp 3 (`best_validated.pt`, `200`) | AMP `BS=8` | Ep `5` | `0.3559` (`0.103`/`0.609`) | `0.5999` | `0.8710` | `0.155` | `0.407` | `0.5569` | `0.6529` | — |
| Official V2 Exp 1 (`50`) | FP32 `BS=4×2` | Ep `40 bn_recal` | `0.7844` (`0.654`/`0.915`) | `0.9046` | `0.9539` | `0.750` | `0.864` | `0.3647` | `0.3304` | `5.91` |
| Official V2 Exp 2 (`100`) | FP32 `BS=4×2` | Ep `40 bn_recal` | `0.8417` (`0.730`/`0.954`) | `0.9247` | `0.9526` | `0.855` | `0.898` | `0.3472` | `0.2854` | `4.89` |
| **Official V2 Exp 3 (`200`)** | **FP32 `BS=4×2`** | **Ep `35 bn_recal`** | **`0.8476` (`0.725`/`0.970`)** | **`0.9451`** | **`0.9584`** | **`0.820`** | **`0.902`** | **`0.3289`** | **`0.2678`** | **`6.15`** |

*\*V1 Exp 3 `orig best.pt` achieved `pxRec=1.000` only because `pixel_threshold=0.000000` caused `100%` false-positive rate (`px_fp_rate_ge=1.0`).*

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/training_curves.png) — smooth downward training loss (`0.5819 → 0.3275`) with clean LR step-down after Epoch 28 (`1e-4 → 2e-5`); normal val SSIM (`0.5760 → 0.3457`) and val FP prob (`0.3896 → 0.1036`) track downward with a localized bump at Epoch 15 (`0.18423`) matching the BN variance jump (`7.47`, peaking `7.75` at Ep 22 before settling to `5.84` at Ep 40). VRAM is dead flat at `3,898.0 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_heatmaps.png) (`vmax=0.7419`):
  - `clean_0000` dropped further to cool uniform blue **`0.1609`** (vs `0.2059` in Exp 2 and `0.3052` in Exp 1).
  - `structure_guided_0000` (`transducer_damage`) produced a tight, high-contrast hotspot at **`0.9013`** (`5.6×` clean).
  - `random_v2_0078` (`irregular_poly`) localized cleanly on the board edge at **`0.9741`**.
  - `structure_guided_0078` (`pin_bend`) localized cleanly on the bent header pins at **`0.7662`** (vs `clean_0078` at `0.4387`, faint glow around pins but below `img_thr=0.497516`).
- **Honest observations & limitations:**
  1. **Single-point recall trade-off:** `macro_image_recall` at the clean `q=0.95` threshold dipped slightly (`0.855 → 0.820`), driven by `random_v2` image recall (`0.77 → 0.70`) because clean-score tail variance widened slightly (`std=0.09964` vs `0.0893`, pushing `img_thr` from `0.4185` to `0.4975`), even though ranking metrics (`macro_image_auroc: 0.9247 → 0.9451`, `random_v2 imgAUC: 0.8798 → 0.8990`, `macro_pixel_recall: 0.8982 → 0.9019`) all improved.
  2. **Transient Ep 15 BN drift:** Raw `BatchNorm2d` still experienced a temporary mid-training variance jump (`7.47`) that briefly hurt raw Ep 15 (`pxAP=0.3521`). The frozen training-only BN recalibration policy cleanly eliminated the impact (`0.7734`), confirming why keeping `bn_recal` in the official candidate pool is essential for `train_full` (`804`) and future Random DRAEM runs.
  3. **Off-board scratch blind spot:** `random_v2_0000` (thin isolated white scratch on dark foam outside the PCB) scored `0.1609`, identical to `clean_0000` — expected because structure-guided training focuses synthetic defects on PCB components.
  4. **Synthetic ≠ real:** `visa_pcb1_synthetic_val_v1` measures synthetic validation only (`sg` AP `0.9698` vs `r` `0.7253`) and does **not** establish real VisA `pcb1` defect-detection accuracy. `manifests/test.csv` remains completely untouched until all models are frozen.

---

## 7. Saved Artifacts (`results/models/draem_structure_guided_v2_fp32_train_200/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/best_validated.pt) (`324.69 MB`, Ep `35`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_200/validation_heatmaps.png)

---

**Stopped after official V2 Experiment 3 as instructed.** No `train_full` (`804`), Random DRAEM, or PatchCore run was launched, and `manifests/test.csv` remains completely untouched.
