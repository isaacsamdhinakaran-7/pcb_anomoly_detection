# Module 1 — Experiment 2 Report: Structure-Guided DRAEM (100 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-30  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs)** — Experiment 1 artifacts preserved intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## 1. Experiment Configuration

| Setting | Value |
| --- | --- |
| Model / Experiment | `draem_structure_guided` (`DRAEM`, `base_width_recon=64`, `base_width_disc=64`, `28.35M` params) |
| Initialization | **Fresh initialization** (`seed=42`; zero weights reused from Exp 1 or smoke tests) |
| Synthetic Defect Mode | `structure_guided` (on-the-fly from normal training PCBs only) |
| Config Source | [configs/draem_structure_guided.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided.yaml) |
| Resolved Config Saved | [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/resolved_config.yaml) |
| Dataset Root | `dataset/Visa_20220922` (VisA `pcb1`, HC-SR04) |
| Training Split | `manifests/train_100.csv` (**100 normal**, `0` anomaly) |
| Validation Split | `manifests/val.csv` (**100 normal**, `0` anomaly) |
| Held-Out Test Split | `manifests/test.csv` — **NOT ACCESSED** |
| Resolution / Augmentation | `256 × 256` RGB, `random_flip_180: true` |
| Epochs / Batch Size | `40` / `8` (AMP FP16, FP32 loss computation) |
| DataLoader Workers | `0` (Windows spawn-safe; worker-independent RNG seed) |
| Optimizer / Schedule | `Adam(lr=1e-4)`, `MultiStepLR(milestones=[28, 36], gamma=0.2)` |
| Loss Weights | `L2=1.0`, `SSIM=1.0`, `Focal=1.0` (`focal_gamma=2.0`) |
| Checkpoint Interval | `save_every=5` (`epoch_005.pt`..`epoch_040.pt`) + `best.pt` and `latest.pt` every epoch |
| Output Directory | `results/models/draem_structure_guided_train_100/` |

---

## 2. Training Execution Summary

| Metric | Measured Value |
| --- | --- |
| Total Wall Training Time (40 epochs) | **`12m08s` (`727.50 s`)** |
| Dataset Structure-Cache Init Time | `3.00 s` (100 train + 100 val) |
| Mean Time per Epoch (incl. 100-img val + ckpt) | **`18.19 s`** |
| **Best Epoch** | **Epoch `10`** |
| **Best Validation Combined Metric** | **`0.60221`** (`val_recon_ssim=0.57449`, `fp=0.00071`) |
| Final Epoch (Epoch 40) Train Total Loss | `0.60394` (`L2=0.02493`, `SSIM=0.56797`, `Focal=0.01103`) |
| Final Epoch (Epoch 40) Val Combined Metric | `0.84547` (`val_recon_ssim=0.57508`, `fp=0.24525`) |
| Total NaN / Inf Loss Occurrences | **`0`** |
| Total AMP Skipped Steps (over 520 optimizer steps) | `16` (concentrated in early warmup: `ep 1–2` had 10 skips; steady-state epochs mostly `0`) |
| Peak PyTorch VRAM Reserved | **`3,760.0 MiB`** (`61.2%` of `6,143.5 MiB`, flat across all 40 epochs) |
| Peak `nvidia-smi` Dedicated VRAM Used | **`3,861.0 MiB`** (`~2.28 GiB` free headroom) |
| GPU Temperature Range | `52 °C` → `64 °C` (normal laptop thermal load) |

### Key Epoch Milestones

| Epoch | LR | Train Total | L2 | SSIM | Focal | Val Combined | Best Val | Val SSIM | Val Normal FP | Temp | Skip | Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.0e-4` | `0.6411` | `0.0263` | `0.5869` | `0.0279` | `1.0426` | `1.0426` | `0.5761` | `0.4374` | `52 °C` | 5 | `21.3s` |
| 5 | `1.0e-4` | `0.6032` | `0.0262` | `0.5684` | `0.0086` | `0.9065` | `0.9065` | `0.5776` | `0.2997` | `62 °C` | 1 | `19.7s` |
| 8 | `1.0e-4` | `0.6062` | `0.0282` | `0.5701` | `0.0080` | `0.6500` | `0.6500` | `0.5855` | `0.0302` | `62 °C` | 0 | `19.0s` |
| 9 | `1.0e-4` | `0.6028` | `0.0275` | `0.5668` | `0.0086` | `0.6075` | `0.6075` | `0.5776` | `0.0005` | `64 °C` | 0 | `19.0s` |
| **10** | `1.0e-4` | `0.6023` | `0.0267` | `0.5663` | `0.0094` | **`0.6022`** | **`0.6022`** | **`0.5745`** | **`0.0007`** | `63 °C` | 1 | `19.2s` |
| 15 | `1.0e-4` | `0.6179` | `0.0333` | `0.5757` | `0.0088` | `0.6574` | `0.6022` | `0.6018` | `0.0084` | `62 °C` | 0 | `18.5s` |
| 20 | `1.0e-4` | `0.6037` | `0.0293` | `0.5681` | `0.0064` | `0.6080` | `0.6022` | `0.5786` | `0.0000` | `64 °C` | 0 | `17.8s` |
| 25 | `1.0e-4` | `0.6037` | `0.0282` | `0.5696` | `0.0059` | `1.0140` | `0.6022` | `0.5760` | `0.4096` | `63 °C` | 0 | `18.3s` |
| 28 | `2.0e-5` | `0.6006` | `0.0271` | `0.5670` | `0.0065` | `0.9371` | `0.6022` | `0.5740` | `0.3360` | `64 °C` | 0 | `17.4s` |
| 36 | `4.0e-6` | `0.6035` | `0.0256` | `0.5668` | `0.0112` | `0.8190` | `0.6022` | `0.5742` | `0.2191` | `63 °C` | 0 | `18.1s` |
| 40 | `4.0e-6` | `0.6039` | `0.0249` | `0.5680` | `0.0110` | `0.8455` | `0.6022` | `0.5751` | `0.2453` | `64 °C` | 0 | `18.2s` |

---

## 3. Checkpoint Verification & Exp 1 Preservation

| File | Size | Verified Epoch | `best_val_loss` | History Length | Metadata Check |
| --- | ---: | ---: | ---: | ---: | --- |
| `best.pt` | `324.65 MB` | **`10`** | `0.60221` | `10` | **PASS** (`manifests/train_100.csv`, distinct SHA-256 vs Exp 1) |
| `latest.pt` | `324.69 MB` | **`40`** | `0.60221` | `40` | **PASS** (`best_val_loss` matches `best.pt`) |
| `epoch_005.pt` .. `epoch_040.pt` | `8` files | `5,10,...,40` | — | — | **PASS** |
| Exp 1 `best.pt` (`train_50`) | `324.65 MB` | `25` | `0.59116` | `25` | **INTACT / UNTOUCHED** |

---

## 4. Validation-Only Threshold Calibration & Inference (`best.pt`)

Evaluated strictly on **`manifests/val.csv`** (100 normal images, `0` anomalies, **zero test data touched**):

| Metric | Exp 1 (`train_50`, Ep 25) | **Exp 2 (`train_100`, Ep 10)** |
| --- | ---: | ---: |
| Calibration Method | `normal_only_val_quantile(0.95, 0.995)` | `normal_only_val_quantile(0.95, 0.995)` |
| **Calibrated Image Threshold** | `0.555212` | **`0.016303`** |
| **Calibrated Pixel Threshold** | `0.372796` | **`0.008964`** |
| Val Normal Score Mean ± Std | `0.487568 ± 0.035425` | **`0.011158 ± 0.002304`** |
| Val Score `p0 / p50 / p90 / p95 / p99 / p100` | `0.4075 / 0.4830 / 0.5335 / 0.5552 / 0.5679 / 0.6049` | `0.0083 / 0.0106 / 0.0140 / 0.0163 / 0.0182 / 0.0189` |
| Val Image FP Rate @ Threshold | `0.0500` | `0.0500` |
| Val Pixel FP Rate @ Threshold | `0.0050` | `0.0050` |
| Mean Inference Latency (`CUDA`, BS=8) | `41.74 ms / image` | **`40.02 ms / image`** |
| `held_out_test_touched` | `false` | **`false`** |

---

## 5. Scientific Observations & Visual Inspection

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/training_curves.png)
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/validation_heatmaps.png) (`vmax=0.0119`)
- **Very quiet normal background:** Compared to Exp 1 (`vmax=0.4384`), Exp 2 `best.pt` suppresses normal-PCB response dramatically (`vmax=0.0119`, ~37× lower) — crystal housing is nearly zero and both orientations (`pins_top` and `pins_bottom`, Rank `#2`) behave symmetrically. A tiny 1-row border artifact is visible along the bottom edge of the anomaly maps (worth watching during final evaluation).
- **Important scientific flag (verify on test later, NOT now):** Notice that in Exp 2, `val_recon_ssim` stayed flat around `~0.57–0.58` (vs `~0.53` in Exp 1), while `val_normal_fp_prob` dropped to `0.0000–0.0007` between epochs 9–20 before jumping sharply to `0.34–0.41` after epoch 23. Very low `fp` on normal images can mean either sharp separation **or** an overly conservative discriminative head predicting mostly background when defects are tiny (`0.2%` median area). Because `manifests/test.csv` is kept strictly isolated, **do not judge real defect recall or change hyperparameters yet** — the unified test-set comparison (`AUROC`, `AUPRO@0.30`, `F1`, `CM`) after all experiments are frozen will tell us the objective truth!

---

## 6. Saved Artifacts

- [best.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/best.pt) (`324.65 MB`, epoch 10)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/latest.pt) (`324.69 MB`, epoch 40)
- `epoch_005.pt` .. `epoch_040.pt` (`8` periodic checkpoints)
- [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/train_summary.json) | [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/resolved_config.yaml)
- [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_100/validation_heatmaps.png)

---

**Stopped after Experiment 2 as requested.** Experiment 1 is untouched, no other training runs were launched, and `manifests/test.csv` remains completely isolated.
