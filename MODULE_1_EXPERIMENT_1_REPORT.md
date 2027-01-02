# Module 1 — Experiment 1 Report: Structure-Guided DRAEM (50 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-30  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs)** — Held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## 1. Experiment Configuration

| Setting | Value |
| --- | --- |
| Model / Experiment | `draem_structure_guided` (`DRAEM`, `base_width_recon=64`, `base_width_disc=64`, `28.35M` params) |
| Synthetic Defect Mode | `structure_guided` (on-the-fly from normal training PCBs only) |
| Config Source | [configs/draem_structure_guided.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided.yaml) |
| Resolved Config Saved | [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/resolved_config.yaml) |
| Dataset Root | `dataset/Visa_20220922` (VisA `pcb1`, HC-SR04) |
| Training Split | `manifests/train_50.csv` (**50 normal**, `0` anomaly) |
| Validation Split | `manifests/val.csv` (**100 normal**, `0` anomaly) |
| Held-Out Test Split | `manifests/test.csv` — **NOT ACCESSED** |
| Resolution / Augmentation | `256 × 256` RGB, `random_flip_180: true` |
| Epochs | `40` |
| Batch Size | `8` (verified safe & fair from `LOCAL_GPU_READINESS_REPORT.md`) |
| Precision | AMP FP16 (`torch.amp.autocast("cuda")`, FP32 loss computation) |
| DataLoader Workers | `0` (Windows spawn-safe; worker-independent RNG seed) |
| Optimizer / Schedule | `Adam(lr=1e-4)`, `MultiStepLR(milestones=[28, 36], gamma=0.2)` |
| Loss Weights | `L2=1.0`, `SSIM=1.0`, `Focal=1.0` (`focal_gamma=2.0`) |
| Random Seed | `42` |
| Checkpoint Interval | Every epoch (`save_every=1`, `best.pt`, `latest.pt`, `epoch_001.pt`..`epoch_040.pt`) |
| Output Directory | `results/models/draem_structure_guided_train_50/` |

*(Fresh training run — zero smoke-test checkpoints reused.)*

---

## 2. Training Execution Summary

| Metric | Measured Value |
| --- | --- |
| Total Wall Training Time (40 epochs) | **`09m10s` (`550.47 s`)** |
| Dataset Structure-Cache Init Time | `1.62 s` (50 train + 100 val) |
| Mean Time per Epoch (incl. 100-img val + ckpt) | **`13.76 s`** |
| **Best Epoch** | **Epoch `25`** |
| **Best Validation Combined Metric** | **`0.59116`** (`fp=0.0372`) |
| Final Epoch (Epoch 40) Train Total Loss | `0.54340` (`L2=0.0211`, `SSIM=0.5154`, `Focal=0.0068`) |
| Final Epoch (Epoch 40) Val Combined Metric | `0.77587` (`fp=0.2227`) |
| Total NaN / Inf Loss Occurrences | **`0`** |
| Total AMP Skipped Steps (over 280 optimizer steps) | `16` (concentrated in early warmup: `ep 1–5` had 10 skips; steady-state epochs mostly `0`) |
| Peak PyTorch VRAM Reserved | **`3,770.0 MiB`** (`61.4%` of `6,143.5 MiB`, flat across all 40 epochs) |
| Peak `nvidia-smi` Dedicated VRAM Used | **`3,871.0 MiB`** (`~2.27 GiB` free headroom) |

### Key Epoch Milestones

| Epoch | LR | Train Total | L2 | SSIM | Focal | Val Combined | Best Val | Val Normal FP Prob | Skip | Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.0e-4` | `0.6616` | `0.0283` | `0.6019` | `0.0314` | `1.0673` | `1.0673` | `0.4621` | 1 | `17.9s` |
| 5 | `1.0e-4` | `0.6019` | `0.0214` | `0.5667` | `0.0137` | `0.9417` | `0.9417` | `0.3352` | 1 | `14.6s` |
| 10 | `1.0e-4` | `0.5589` | `0.0182` | `0.5332` | `0.0075` | `0.8302` | `0.8302` | `0.2629` | 0 | `14.0s` |
| 14 | `1.0e-4` | `0.5398` | `0.0175` | `0.5168` | `0.0056` | `0.7673` | `0.7673` | `0.2221` | 1 | `13.3s` |
| 20 | `1.0e-4` | `0.5513` | `0.0203` | `0.5246` | `0.0063` | `0.7631` | `0.7631` | `0.1842` | 0 | `14.0s` |
| **25** | `1.0e-4` | `0.5347` | `0.0187` | `0.5100` | `0.0060` | **`0.5912`** | **`0.5912`** | **`0.0372`** | 0 | `13.5s` |
| 28 | `2.0e-5` | `0.5562` | `0.0218` | `0.5276` | `0.0068` | `0.6924` | `0.5912` | `0.1099` | 1 | `13.7s` |
| 36 | `4.0e-6` | `0.5509` | `0.0215` | `0.5231` | `0.0063` | `0.7942` | `0.5912` | `0.2383` | 0 | `13.7s` |
| 40 | `4.0e-6` | `0.5434` | `0.0211` | `0.5154` | `0.0068` | `0.7759` | `0.5912` | `0.2227` | 0 | `13.6s` |

---

## 3. Checkpoint Verification

| File | Size | Verified Epoch | `best_val_loss` | History Length | Metadata / Resume Check |
| --- | ---: | ---: | ---: | ---: | --- |
| `best.pt` | `324.65 MB` | **`25`** | `0.59116` | `25` | **PASS** (`structure_guided`, SHA-256 matches) |
| `latest.pt` | `324.69 MB` | **`40`** | `0.59116` | `40` | **PASS** (`best_val_loss` matches `best.pt`) |
| `epoch_001.pt` .. `epoch_040.pt` | `40` files | `1..40` | — | — | **PASS** (all 40 epoch checkpoints present) |

---

## 4. Validation-Only Threshold Calibration & Inference Verification (`best.pt`)

Reloaded from disk (`best.pt`, epoch 25) and evaluated strictly on **`manifests/val.csv`** (100 normal images, `0` anomalies, **zero test data touched**):

| Metric | Value |
| --- | ---: |
| Calibration Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| Validation Images | `100` (`100` normal, `0` anomaly) |
| **Calibrated Image Threshold** | **`0.555212`** |
| **Calibrated Pixel Threshold** | **`0.372796`** |
| Val Normal Score Mean ± Std | `0.487568 ± 0.035425` |
| Val Normal Score Percentiles (`p0 / p50 / p90 / p95 / p99 / p100`) | `0.4075 / 0.4830 / 0.5335 / 0.5552 / 0.5679 / 0.6049` |
| Val Image FP Rate @ Threshold | `0.0500` (`5 / 100`) |
| Val Pixel FP Rate @ Threshold | `0.0050` |
| Mean Inference Latency (`best.pt`, CUDA, BS=8) | **`41.74 ms / image`** |
| Finite Output Assertion | **PASS** (all anomaly maps & scores finite) |
| `held_out_test_touched` | **`false`** |

---

## 5. Visual Observations (Curves & Normal Validation Heatmaps)

### Training & Validation Curves
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/training_curves.png)
- Total training loss dropped smoothly from `0.6616` to `~0.53–0.55`, dominated by SSIM reconstruction loss (`~0.51`).
- Normal-only validation combined metric reached a sharp minimum at **Epoch 25 (`0.5912`, `fp=0.0372`)** before drifting upward to `~0.77–0.83` after epoch 27, demonstrating why validation-based `best.pt` selection is essential on 50 images.
- Peak reserved VRAM stayed flat at `3,770 MiB` throughout all 40 epochs.

### Validation-Only Normal Anomaly Heatmaps
- [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/validation_heatmaps.png) (Ranks `#1, #2, #3, #51, #99, #100` out of 100 normal val PCBs, `vmax=0.4384`)
- **Background suppression:** Empty foam background is completely dark blue (`~0.0`).
- **Orientation invariance confirmed:** Both `pins_top` (`#1, #3, #51, #99, #100`) and `pins_bottom` (`#2`) produce symmetric heatmaps with comparable scores (`0.5675` vs `0.5657`).
- **Research observation (expected low-data behavior):** Residual normal-image activations concentrate on the **specular metallic crystal housing** and **ultrasonic transducer mesh rims** (`score 0.41–0.60`), reflecting that reconstruction SSIM (`~0.53`) is still relatively high after 40 epochs on only 50 training images and that structure-guided defects frequently target those exact high-contrast metallic regions. Comparing against Random DRAEM (50 imgs), PatchCore (50 imgs), and larger budgets (`100`, `200`, `804`) will quantify this trade-off on the frozen held-out test set once experimental settings are finalized.

---

## 6. Saved Artifacts Checklist

- [best.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/best.pt) (`324.65 MB`, epoch 25)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/latest.pt) (`324.69 MB`, epoch 40)
- `epoch_001.pt` .. `epoch_040.pt` (`40` per-epoch checkpoints)
- [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/history.json)
- [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/train_summary.json)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/resolved_config.yaml)
- [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/validation_calibration.json)
- [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/training_curves.png)
- [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_50/validation_heatmaps.png)

---

**Stopped as instructed.** No other training experiments (`100`, `200`, `804`, Random DRAEM, or PatchCore) were launched, and `manifests/test.csv` remains completely isolated.
