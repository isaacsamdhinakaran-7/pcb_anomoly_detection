# Module 1 — V2 Experiment 1 Report: Structure-Guided DRAEM (50 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1 & diagnostic artifacts untouched; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — OFFICIAL V2 BASELINE ESTABLISHED & REPRODUCIBLE (`Δ macro_pixel_ap = 0.0001` vs `C1`)**

The fresh official V2 run replicated `C1` almost identically (`macro_pixel_ap = 0.7844` vs `0.7845`), achieved **`16 / 16` (`100%`) eligible checkpoints**, zero NaN/Inf, zero exact-zero probabilities, calm BatchNorm variance (`5.91–7.33`), pinpoint synthetic-defect heatmaps, and **`+0.3744` `macro_pixel_ap` / `+0.2714` `macro_image_auroc` improvement** over V1 Experiment 1's recovered `best_validated.pt` — with zero changes to model architecture, loss functions, optimizer, LR, epochs, or dataset splits.

---

## 1. Frozen Methodology & Dataset Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md)
- **Trainer / Config:** `src/training/train_draem_v2.py` | [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml)
- **Architecture & Precision:** Original `DRAEM` (`BatchNorm2d`, `base_width=64`, `28.35M` params), **Pure FP32 (`use_amp=false`)**, `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42`, `num_workers=0`, `40` epochs, `256×256`, `random_flip_180=true`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`.
- **Datasets Verified:**
  - `manifests/train_50.csv`: **`50` normal, `0` anomaly**, SHA-256 `0f12a5cf...` (fresh init, zero weights reused from V1 or `C1`).
  - `manifests/val.csv`: **`100` normal, `0` anomaly**, SHA-256 `6c8286ab...` (matches frozen benchmark source).
  - `manifests/test.csv`: **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_structure_guided_v2_fp32_train_50/` (fresh & isolated).

---

## 2. Training Execution & GPU Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (40 epochs, incl. per-epoch 100-img val + ckpt) | **`13m49s` (`829.36 s`)** |
| Cache Init Time | `1.89 s` (`50` train + `100` val) |
| Mean Epoch Time | `20.73 s` *(note: Ep 15 experienced one transient `123.9 s` OS stall; steady-state epochs `16.1–19.5 s`)* |
| Optimizer Steps per Epoch | **`7`** (`13` micro-batches, exact sample-weighted final group of `2`) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.6547 → 0.3708` (`L2: 0.0280 → 0.0049`, `SSIM: 0.5951 → 0.3637`, `Focal: 0.0316 → 0.0022`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vSSIM: 0.5761 → 0.3859`, `vFP: 0.4423 → 0.1714` |
| Discriminative Max BN Variance | `1.43` (Ep 1) → peak `7.07` (Ep 18) → **`6.12`** (Ep 40; **`5.91`** after BN recal) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,112.5 MiB` / `3,902.0 MiB`** (`63.5%` of `6,143.5 MiB`, flat across all 40 epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,993.0 MiB` / `6,144 MiB`** (`~2.15 GiB` free headroom, zero WDDM paging) |
| Max GPU Temperature | `63 °C` |
| Peak System RAM Used | `11.82 / 15.23 GB` (stabilized `10.1–10.6 GB`) |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **All `16 / 16` candidates (`8 raw + 8 bn_recal`) PASSED every eligibility gate.**
- `weights_unchanged_verified: True` (all learnable parameters byte-identical before vs after training-only BN recalibration: `40` BN layers, `2` passes, `100` training samples, `BS=4`, `offset=10000`, zero val/test access).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Exact Zero | Max BN Var |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` | True | `0.2468` | `0.5607` | `0.8548` | `0.0` | `2.99` |
| 5 | `bn_recal` | True | `0.3485` | `0.6083` | `0.8917` | `0.0` | `3.05` |
| 10 | `raw` | True | `0.5329` | `0.6943` | `0.9032` | `0.0` | `3.32` |
| 10 | `bn_recal` | True | `0.5161` | `0.6415` | `0.9207` | `0.0` | `3.67` |
| 15 | `raw` | True | `0.6075` | `0.7227` | `0.9315` | `0.0` | `6.81` |
| 15 | `bn_recal` | True | `0.6306` | `0.7621` | `0.9373` | `0.0` | `7.33` |
| 20 | `raw` | True | `0.6588` | `0.7869` | `0.9346` | `0.0` | `7.04` |
| 20 | `bn_recal` | True | `0.6570` | `0.7783` | `0.9367` | `0.0` | `7.01` |
| 25 | `raw` | True | `0.7198` | `0.8563` | `0.9491` | `0.0` | `6.35` |
| 25 | `bn_recal` | True | `0.7142` | `0.8362` | `0.9460` | `0.0` | `6.16` |
| 30 | `raw` | True | `0.7588` | `0.8882` | `0.9419` | `0.0` | `6.07` |
| 30 | `bn_recal` | True | `0.7612` | `0.8912` | `0.9427` | `0.0` | `6.55` |
| 35 | `raw` | True | `0.7827` | `0.9088` | `0.9555` | `0.0` | `5.94` |
| 35 | `bn_recal` | True | `0.7773` | `0.8978` | `0.9546` | `0.0` | `6.01` |
| 40 | `raw` | True | `0.7827` | `0.9033` | `0.9526` | `0.0` | `6.12` |
| **40** | **`bn_recal`** | **True** | **`0.7844`** | **`0.9046`** | **`0.9539`** | **`0.0`** | **`5.91`** |

- **Selected Official Checkpoint:** **`best_validated.pt`** (`324.69 MB`, source: `epoch_040.pt`, variant: **`bn_recal`**, reload verification exact match: `0.7844 / 0.9046 / 0.9539`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (100 syn vs 100 clean) | `0.8522` | `0.9098` | `0.6536` | `0.6200` | `0.7574` |
| `structure_guided` (100 syn vs 100 clean) | `0.9570` | `0.9980` | `0.9152` | `0.8800` | `0.9715` |
| **Macro Average (50 / 50)** | **`0.9046`** | **`0.9539`** | **`0.7844`** | **`0.7500`** | **`0.8644`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.461971`** |
| **`pixel_threshold`** | **`0.253989`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.2428 / 0.3304 ± 0.0757 / 0.3095 / 0.4620 / 0.6311 / 0.6698` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | `0.00505` / `0.36470` |
| `clean_logit_diff` (Min / Mean / Max) | `-2.70` / `-1.58` / `+1.06` |
| `clean_exact_zero_frac` | **`0.000000`** |
| `bottom_to_interior_ratio` | `0.58` (no edge artifact) |
| Mean Inference Latency (`CUDA`, `BS=8`) | **`43.59 ms / image`** *(val.csv)* |

---

## 5. Comparison: V1 Exp 1 vs `C1` Confirmation vs Official V2 Exp 1

| Run | Precision / BS | Selected | Macro Px AP (`r` / `sg`) | Macro Img AUROC | Macro Px AUROC | Img Rec | Px Rec | Clean SSIM | Max BN Var |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 Exp 1 (`orig best.pt`) | AMP `BS=8` | Ep `25` | `0.0878` (`0.023`/`0.153`) | `0.5536` | `0.7965` | `0.130` | `0.122` | `0.5102` | `7.03` |
| V1 Exp 1 (`best_validated.pt`) | AMP `BS=8` | Ep `15` | `0.4100` (`0.128`/`0.692`) | `0.6332` | `0.9020` | `0.255` | `0.461` | `0.5173` | `5.78` |
| `C1` Confirmation (`seed=42`) | FP32 `BS=4×2` | Ep `40 bn_recal` | `0.7845` (`0.652`/`0.917`) | `0.9156` | `0.9547` | `0.815` | `0.864` | `0.3633` | `7.01` |
| **Official V2 Exp 1 (`seed=42`)** | **FP32 `BS=4×2`** | **Ep `40 bn_recal`** | **`0.7844` (`0.654`/`0.915`)** | **`0.9046`** | **`0.9539`** | **`0.750`** | **`0.864`** | **`0.3647`** | **`5.91`** |

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/training_curves.png) — smooth monotonic decay in train/val reconstruction losses and normal FP prob; BN variance plateaued cleanly at `5.9–7.0`; VRAM dead flat at `3,902 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_heatmaps.png) (`vmax=0.6223`) — clean normal PCBs are dramatically quieter (`0.3052` on `clean_0000`, no glowing crystal/transducer rims), while synthetic defects (`transducer_damage` `0.5284`, `irregular_poly` `0.9763`, `pin_bend` `0.5959`) localize sharply onto their exact GT masks.
- **Limitations:**
  1. Synthetic validation (`structure_guided` AP `0.9152` vs `random_v2` `0.6536`) includes in-distribution advantage and does **not** establish real VisA `pcb1` defect accuracy (`manifests/test.csv` remains untouched until all models are frozen).
  2. Loss and synthetic metrics were still gently improving at epoch 40 (`best_ep = 40`); epoch budget stays frozen at `40` across all 8 runs for strict comparability.

---

## 7. Saved Artifacts (`results/models/draem_structure_guided_v2_fp32_train_50/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/best_validated.pt) (`324.69 MB`, Ep `40`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/latest.pt) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_50/validation_heatmaps.png)

---

**Stopped after official V2 Experiment 1 as instructed.** No `train_100`, Random DRAEM, or PatchCore run was launched, and `manifests/test.csv` remains completely untouched.
