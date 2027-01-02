
**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-30  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **TRAINING COMPLETED (40 / 40 Epochs) — CRITICAL FINDING: `best.pt` (Epoch 12) EXHIBITS COMPLETE DISCRIMINATIVE-HEAD COLLAPSE (`softmax` underflow to exact `0.0`)**  
*(Experiments 1 & 2 preserved untouched; held-out test dataset `manifests/test.csv` **COMPLETELY UNTOUCHED**.)*

---

## 1. Experiment Configuration

| Setting | Value |
| --- | --- |
| Model / Experiment | `draem_structure_guided` (`DRAEM`, `base_width_recon=64`, `base_width_disc=64`, `28.35M` params) |
| Initialization | **Fresh initialization** (`seed=42`; zero weights reused from Exp 1, Exp 2, or smoke tests) |
| Synthetic Defect Mode | `structure_guided` (on-the-fly from normal training PCBs only) |
| Config Source | [configs/draem_structure_guided.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided.yaml) |
| Resolved Config Saved | [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/resolved_config.yaml) |
| Dataset Root | `dataset/Visa_20220922` (VisA `pcb1`, HC-SR04) |
| Training Split | `manifests/train_200.csv` (**200 normal**, `0` anomaly, `0` missing) |
| Validation Split | `manifests/val.csv` (**100 normal**, `0` anomaly) |
| Held-Out Test Split | `manifests/test.csv` — **NOT ACCESSED** |
| Resolution / Augmentation | `256 × 256` RGB, `random_flip_180: true` |
| Epochs / Batch Size | `40` / `8` (AMP FP16, FP32 loss computation) |
| DataLoader Workers | `0` (Windows spawn-safe; worker-independent RNG seed) |
| Optimizer / Schedule | `Adam(lr=1e-4)`, `MultiStepLR(milestones=[28, 36], gamma=0.2)` |
| Loss Weights | `L2=1.0`, `SSIM=1.0`, `Focal=1.0` (`focal_gamma=2.0`) |
| Checkpoint Interval | `save_every=5` (`epoch_005.pt`..`epoch_040.pt`) + `best.pt` and `latest.pt` every epoch |
| Output Directory | `results/models/draem_structure_guided_train_200/` |

---

## 2. Training Execution Summary

| Metric | Measured Value |
| --- | --- |
| Total Wall Training Time (40 epochs) | **`19m29s` (`1,169.21 s`)** |
| Dataset Structure-Cache Init Time | `6.75 s` (200 train + 100 val) |
| Mean Time per Epoch (incl. 100-img val + ckpt) | **`29.23 s`** |
| **Selected Best Epoch (`val_combined`)** | **Epoch `12`** *(see critical collapse finding below!)* |
| **Selected Best `val_combined`** | **`0.60787`** (`val_recon_ssim=0.57874`, `fp=0.00000`) |
| Final Epoch (Epoch 40) Train Total Loss | `0.62466` (`L2=0.03509`, `SSIM=0.58034`, `Focal=0.00924`) |
| Final Epoch (Epoch 40) Val Combined Metric | `0.85478` (`val_recon_ssim=0.59262`, `fp=0.22313`) |
| Total NaN / Inf Loss Occurrences | **`0`** |
| Total AMP Skipped Steps (over 1,000 optimizer steps) | `16` (9 in epoch 1 warmup; `0` across almost all later epochs) |
| Peak PyTorch VRAM Reserved | **`3,746.0 MiB`** (`61.0%` of `6,143.5 MiB`, flat across all 40 epochs) |
| Peak System RAM Used | `12.80 / 15.23 GB` (`84%` peak during early epochs, stabilized `10.7–11.1 GB` / `70%`) |
| GPU Temperature Range | `53 °C` → `64 °C` (normal laptop thermal load) |

### Key Epoch Milestones

| Epoch | LR | Train Total | L2 | SSIM | Focal | Val Combined | Best Val | Val SSIM | Val Normal FP | RAM | Temp | Skip | Time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.0e-4` | `0.6246` | `0.0250` | `0.5756` | `0.0240` | `0.9728` | `0.9728` | `0.5758` | `0.3675` | `12.8G` | `53°C` | 9 | `31.8s` |
| 3 | `1.0e-4` | `0.5831` | `0.0211` | `0.5549` | `0.0071` | `0.8297` | `0.8297` | `0.5583` | `0.2509` | `12.7G` | `61°C` | 0 | `29.0s` |
| 5 | `1.0e-4` | `0.5863` | `0.0247` | `0.5566` | `0.0049` | `0.8621` | `0.8297` | `0.5821` | `0.2324` | `12.7G` | `63°C` | 1 | `30.0s` |
| 6 | `1.0e-4` | `0.6149` | `0.0315` | `0.5774` | `0.0060` | `0.6485` | `0.6485` | `0.5899` | `0.0271` | `12.6G` | `62°C` | 1 | `29.8s` |
| 7 | `1.0e-4` | `0.6290` | `0.0325` | `0.5874` | `0.0092` | `0.6342` | `0.6342` | `0.6002` | **`0.0000`** | `12.6G` | `62°C` | 1 | `29.7s` |
| 10 | `1.0e-4` | `0.6214` | `0.0321` | `0.5804` | `0.0090` | `0.6197` | `0.6197` | `0.5867` | `0.0012` | `12.6G` | `62°C` | 0 | `30.1s` |
| **12** | `1.0e-4` | `0.6116` | `0.0300` | `0.5732` | `0.0084` | **`0.6079`** | **`0.6079`** | `0.5787` | **`0.0000`** | `12.2G` | `62°C` | 0 | `29.2s` |
| 13 | `1.0e-4` | `0.6106` | `0.0287` | `0.5710` | `0.0109` | `0.6082` | `0.6079` | `0.5794` | `0.0000` | `12.2G` | `62°C` | 0 | `28.9s` |
| 14 | `1.0e-4` | `0.6103` | `0.0273` | `0.5694` | `0.0136` | `0.9953` | `0.6079` | `0.5784` | `0.3908` | `10.7G` | `63°C` | 0 | `28.8s` |
| 20 | `1.0e-4` | `0.6176` | `0.0294` | `0.5815` | `0.0068` | `0.6578` | `0.6079` | `0.5878` | `0.0406` | `10.9G` | `63°C` | 0 | `29.5s` |
| 25 | `1.0e-4` | `0.6251` | `0.0332` | `0.5833` | `0.0087` | `0.7916` | `0.6079` | `0.6188` | `0.1104` | `10.7G` | `63°C` | 1 | `29.7s` |
| 28 | `2.0e-5` | `0.6091` | `0.0284` | `0.5713` | `0.0094` | `0.8745` | `0.6079` | `0.5796` | `0.2601` | `10.8G` | `63°C` | 0 | `28.9s` |
| 36 | `4.0e-6` | `0.6253` | `0.0355` | `0.5805` | `0.0093` | `0.8779` | `0.6079` | `0.5919` | `0.2474` | `10.8G` | `64°C` | 0 | `29.3s` |
| 40 | `4.0e-6` | `0.6247` | `0.0351` | `0.5803` | `0.0092` | `0.8548` | `0.6079` | `0.5926` | `0.2231` | `11.1G` | `64°C` | 0 | `29.7s` |

---

## 3. Checkpoint Verification & Preservation

| File | Size | Verified Epoch | `best_val_loss` | History Length | Metadata / Integrity |
| --- | ---: | ---: | ---: | ---: | --- |
| `best.pt` | `324.65 MB` | **`12`** | `0.60787` | `12` | Metadata valid; **weights show collapsed logits (see Sec. 5)** |
| `latest.pt` | `324.69 MB` | **`40`** | `0.60787` | `40` | Matches `best.pt` `best_val_loss` & SHA-256 |
| `epoch_005.pt` .. `epoch_040.pt` | `8` files | `5,10,...,40` | — | — | **PASS** (saved cleanly every 5 epochs) |
| Exp 1 `best.pt` (`train_50`) | `324.65 MB` | `25` | `0.59116` | `25` | **INTACT / UNTOUCHED** (distinct SHA-256) |
| Exp 2 `best.pt` (`train_100`) | `324.65 MB` | `10` | `0.60221` | `10` | **INTACT / UNTOUCHED** (distinct SHA-256) |

---

## 4. Validation-Only Threshold Calibration (`best.pt`, Epoch 12)

Evaluated strictly on **`manifests/val.csv`** (100 normal images, `0` anomalies, **zero test data touched**):

| Metric | Value | Flag |
| --- | ---: | --- |
| Calibration Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` | — |
| **Calibrated Image Threshold** | **`0.000000`** | **DEGENERATE** |
| **Calibrated Pixel Threshold** | **`0.000000`** | **DEGENERATE** |
| Val Normal Score Mean ± Std / Max | **`0.000000 ± 0.000000` / `0.000000`** | **COLLAPSED** |
| Val Score `p0 / p50 / p90 / p95 / p99 / p100` | `0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0` | **CONSTANT ZERO** |
| Val Image FP Rate @ Threshold | `0.0500` *(artifact of ties at `0.0`)* | — |
| Val Pixel FP Rate @ Threshold | **`1.0000`** *(every pixel `>= 0.0`!)* | **DEGENERATE** |
| Mean Inference Latency (`CUDA`, BS=8) | **`40.16 ms / image`** | OK |
| Border Diagnostics (`bottom / top / interior`) | `0.0 / 0.0 / 0.0` (`ratio = 0.0`) | Masked by collapse |
| `held_out_test_touched` | **`false`** | PASS |

---

## 5. Critical Scientific Diagnosis: Discriminative-Head Collapse

> [!CAUTION]
> **`best.pt` (Epoch 12) in Experiment 3 is unusable for anomaly detection as selected by `val_combined`**, because its discriminative subnetwork logits diverged sharply negative in `eval()` mode, causing `softmax(logits, dim=1)[:, 1]` to underflow to **exact `0.0`** at every pixel of every validation image.

### Logit Diagnostics Across Saved Experiment 3 Checkpoints (8 Normal Validation Images Only)

| Checkpoint | Epoch | `logit[1] - logit[0]` Min | Mean | Max | Prob Mean | Image Score Max | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`best.pt`** | **12** | **`-2,613.87`** | **`-1,677.36`** | **`-56.33`** | **`0.000000`** | **`0.000000`** | **COMPLETE COLLAPSE** |
| `epoch_005.pt` | 5 | `-2.64` | `-1.22` | `+0.99` | `0.232098` | `0.645865` | Active |
| `epoch_010.pt` | 10 | `-51.16` | `-13.43` | `-0.31` | `0.001134` | `0.110013` | Near-collapsed |
| `epoch_015.pt` | 15 | `-42.46` | `-4.56` | `+0.27` | `0.208784` | `0.539475` | Recovered / Active |
| `epoch_020.pt` | 20 | `-7.74` | `-3.73` | `-0.14` | `0.041597` | `0.393078` | Active |
| `epoch_025.pt` | 25 | `-22.16` | `-3.41` | `-0.13` | `0.111775` | `0.431813` | Active |
| `epoch_030.pt` | 30 | `-24.93` | `-2.26` | `-0.21` | `0.225290` | `0.437465` | Active |
| `epoch_035.pt` | 35 | `-20.22` | `-1.78` | `-0.23` | `0.245184` | `0.436791` | Active |
| `epoch_040.pt` | 40 | `-19.76` | `-1.97` | `-0.24` | `0.226436` | `0.432905` | Active |

### Cross-Experiment Trend Across Structure-Guided DRAEM (Validation Only)

| Experiment | Split | Selected `best.pt` Epoch | Val Recon SSIM | Val Normal Score Mean | Val Normal `fp` Prob | Discriminative Head State |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Exp 1 | `train_50.csv` | 25 | `~0.530` | `0.487568` | `0.03720` | Active (high baseline score) |
| Exp 2 | `train_100.csv` | 10 | `0.57449` | `0.011158` | `0.00071` | **Severely suppressed / near-collapse** |
| **Exp 3** | `train_200.csv` | **12** | `0.57874` | **`0.000000`** | **`0.00000`** | **Complete collapse (`logit_diff = -1,677`)** |

### Root Causes Identified
1. **Normal-only checkpoint selection rewards collapse:** `val_combined = val_l2 + val_ssim + val_normal_fp_prob` assigns the **best possible penalty (`0.0`)** to a discriminative head that outputs constant `0.0` everywhere! Any transient BatchNorm/logit spike that sends `logit[1] - logit[0] < -50` immediately wins `*BEST*`.
2. **BatchNorm running-stats instability + extreme class imbalance:** Tiny synthetic defects (`~0.2–0.3%` pixel area) under `FocalLoss(alpha=0.25)` push the discriminative subnetwork heavily toward background; transient `eval()` BatchNorm variance/mean drift spikes logits to `-1,677` around epochs 7–13 (while recovering to `[-20, -0.2]` by epochs 15–40!).
3. **Training curves & heatmaps:**
   - [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/training_curves.png) — clearly visualizes the wild `val_normal_fp_prob` swings (`0.0000` at ep 7, 12–13 → `0.3908` at ep 14 → `0.0406` at ep 20 → `0.3491` at ep 26 → `0.2231` at ep 40) while `train_total` stayed flat at `~0.61–0.62`.
   - [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/validation_heatmaps.png) — completely blank dark-blue maps (`score=0.0000` for all 100 images) confirming exact `softmax` underflow on `best.pt`.

### Recommended Options Before Proceeding to Exp 4 / Random DRAEM / PatchCore
*(Not applied — awaiting user review to preserve strict comparability!)*
1. **Monitor synthetic validation recall during checkpoint selection** (using a deterministic normal+synthetic validation split generated strictly from `val.csv`, ZERO real anomaly leakage!) so collapsed all-zero checkpoints are automatically rejected.
2. **Evaluate reconstruction-only checkpoint selection** (`val_l2 + val_ssim`) or **fixed final-epoch checkpoint (`latest.pt`, epoch 40)** across Exp 1–3 consistently — notice `epoch_040.pt` is active and non-collapsed in Exp 3!
3. **Diagnose why `SSIM` recon loss plateaus at `~0.57–0.58`** on 100–200 images (check DRAEM input normalization / `ReconstructiveSubNetwork` capacity / `FocalLoss` `alpha` class weighting / `lr` / gradient clipping / `val_recon_l2` trend).

---

## 6. Saved Artifacts

- [best.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/best.pt) (`324.65 MB`, Epoch 12 — collapsed)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/latest.pt) (`324.69 MB`, Epoch 40 — active)
- `epoch_005.pt` .. `epoch_040.pt` (`8` periodic checkpoints)
- [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/train_summary.json) | [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/resolved_config.yaml)
- [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_train_200/validation_heatmaps.png)

---

**Stopped after Experiment 3 as requested.** Experiments 1 & 2 are intact, no other training runs were launched, and `manifests/test.csv` remains completely isolated.
