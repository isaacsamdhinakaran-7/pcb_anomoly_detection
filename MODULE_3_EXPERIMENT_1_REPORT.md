# Module 3 — Experiment 1 Report: PatchCore Baseline (50 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (Memory-Bank Fit, Disk Reload, Clean Calibration & Shared Synthetic Val Passed)** — All 8 official DRAEM V2 models, V1 models, and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID MEMORY-BANK CONSTRUCTION, CALIBRATION, AND INFERENCE VERIFICATION**

*(PASS indicates successful memory-bank construction, zero NaN/Inf embeddings, valid clean-only calibration, disk reload verification, and inference on the shared synthetic validation benchmark — **not** superiority over DRAEM.)*

PatchCore (`wide_resnet50_2`, `layer2+layer3`, `10%` greedy coreset, `50` normal images / `100` views w/ 180° flip) built a **`60.00 MB`** memory bank (`10,240 × 1,536` FP32 embeddings, **`90.0%` reduction**) in **`49.18 s`** (`4.92 s` extraction + `44.26 s` CUDA coreset) with **`0` NaN/Inf**, **`0` threshold ties**, and **`31.34 ms/image`** validation latency (`29.32 ms/image` on the benchmark).

---

## 1. Frozen Methodology Integrity & Dataset Verification

- **DRAEM V2 Frozen Methodology:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified intact, `0` mismatches**).
- **PatchCore Frozen Hashes:** Saved to `results/models/patchcore_frozen_metadata/patchcore_frozen_hashes.json` (**`11 / 11` files verified intact**):

| File | SHA-256 |
| --- | --- |
| `configs/patchcore.yaml` | `5cb897d9319b9ce9b4ea5695f7ea72cac74fe969f6ce2a06e1cc6ede4a6d2a36` |
| `src/models/patchcore.py` | `b5d218eeaa706287d864cfe452d87fb51681b5938a00d33d60d19e1875b26fb5` |
| `src/training/run_patchcore.py` | `ba91ddfa7bff596922f497db78f951383ca5bcf79a7a0b34dae475b3267f56ab` |
| `src/models/draem_dataset.py` | `bea3ad0b5931855c2c995606dd7363390361329fda6f041af47c7e3040b607ce` |
| `manifests/train_50.csv` | `0f12a5cfb1344fdba05d5d90d9934e19bcaf0fe56cacb6a4c328604aaaef2f7b` |
| `manifests/train_100.csv` | `e54b83717456881b01f6a3aa5c234351e4647ca738b9848d308b2a704816cdfd` |
| `manifests/train_200.csv` | `59859c25ae4f61759f1d558a668f9534b3578bd470d1eeb4d750d39bdc35dfdd` |
| `manifests/train_full.csv` | `3d34b119d595d73fd5d7ce147ac6072210933ae3971309d7abbb5ebe3460085e` |
| `manifests/val.csv` | `6c8286ab015410f031b89107565810767dfba3a6e5107b78dc964995bdb2402b` |
| `results/diagnostics/checkpoint_selection/synthetic_val_benchmark/manifest.csv` | `df9702180b82ed5f1fa318e6fc98d91ba7c942053c01d3f540151cf8310864b3` |
| `results/diagnostics/checkpoint_selection/FROZEN_SELECTION_PROTOCOL.json` | `91741c09402ff243cd852a638dac5408607c11a54bdf48b88dcaccfdcfa07ae4` |

- **Dataset Verification:** `dataset/Visa_20220922` — `manifests/train_50.csv` (`50` normal, `50` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `0` overlap — identical to Module 1 Exp 1 and Module 2 Exp 1. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/patchcore_train_50/` (new & isolated).

---

## 2. Actual PatchCore Methodology (`configs/patchcore.yaml` & `src/models/patchcore.py`)

| Component | Actual Verified Implementation |
| --- | --- |
| Feature Extractor | `torchvision.models.wide_resnet50_2` (frozen, `requires_grad=False`, `.eval()`) |
| Pretrained Weight Source | `Wide_ResNet50_2_Weights.IMAGENET1K_V1` — local cache `wide_resnet50_2-95faca4d.pth` (`131.82 MB`) |
| Feature Extraction Layers | `layer2` (`512` ch, `32×32`) + `layer3` (`1,024` ch, `16×16` bilinearly aligned to `32×32`) |
| Patch Aggregation | `3×3 avg_pool2d(stride=1, padding=1)` per layer, concatenated along channels → **`1,536`-dim** |
| Input Resolution & Norm | `256 × 256` RGB, ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| Orientation Augmentation | `augment_bank_with_180: true` (`torch.rot90(..., k=2)` doubles each normal image to `2` views) |
| Synthetic Defects | **None** — normal training images only (`forbid_anomalies=True`, zero training epochs) |
| Coreset Sampling | Greedy k-center (`128`-dim Gaussian random projection, `seed=42`, `coreset_sampling_ratio=0.10`, CUDA for `full_count ≤ 300,000`) |
| Nearest-Neighbor Search | Exact L2 `torch.cdist` in chunks of `512` patches |
| **Actual Anomaly Scoring** | **`1`-NN exact L2 distance (`topk_d[:, 0]`)** → bilinear upsample `32×32 → 256×256` → `gaussian_filter(sigma=4.0)` → `max` image score *(audit note: code comment mentions reweighted kNN, while `num_neighbors=9` is computed in `topk` and index `0` is taken; kept unmodified per freeze rule)* |
| Batch Size / Workers / Device | `batch_size=8` / `num_workers=0` *(note: `patchcore.yaml` lists `2`, `run_patchcore.py` hardcodes `0`)* / `CUDA` (`RTX 3050 6GB`) |

---

## 3. Memory-Bank Statistics, Duration & Hardware Resources

| Metric | Measured Value |
| --- | --- |
| Training Images / Effective Views (`×2` w/ 180° flip) | **`50` / `100`** |
| Feature Map Size / Embedding Dim | **`32 × 32`** (`1,024` patches/view) / **`1,536`** |
| Full Extracted Memory Bank | **`102,400`** patch embeddings (`torch.float32`) |
| Selected Coreset Bank (`ratio=0.10`) | **`10,240`** patch embeddings (**`90.0%` reduction**) |
| Coreset Device | `cuda:0` |
| Saved `memory_bank.pt` File Size | **`60.00 MB`** |
| NaN / Inf Embeddings | **`0`** |
| Feature Extraction Duration | **`4.92 s`** |
| Greedy Coreset Duration | **`44.26 s`** |
| Total Fit Duration | **`49.18 s`** *(total end-to-end run incl. reload, val cal, syn eval, heatmaps: **`1m37s`**)* |
| Peak PyTorch VRAM (Fit: Alloc / Reserved) | **`1,060.8 MiB` / `1,432.0 MiB`** (`23.3%` of `6,143.5 MiB`) |
| Peak PyTorch VRAM (Val Inference: Alloc / Reserved) | **`788.4 MiB` / `1,004.0 MiB`** |
| `nvidia-smi` Snapshot (post-fit) / Max Temp / Peak RAM | `519.0 MiB` / **`56.0 °C`** / **`12.72 / 15.23 GB`** |

---

## 4. Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` Normal)

- Disk reload check (`PatchCore.load_bank("memory_bank.pt")`): **PASS** (`train_manifest` metadata matched; `0` NaN/Inf).
- **Important Scoring-Scale Difference:** PatchCore outputs **unbounded non-negative 1-NN L2 distances (`[0, ∞)`)**, whereas DRAEM outputs **bounded softmax probabilities (`[0, 1]`)**. Thresholds are therefore not numerically comparable across architectures, only quantile-matched (`q=0.95` image, `q=0.995` pixel).

| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** *(L2 dist)* | **`1.781265`** |
| **`pixel_threshold`** *(L2 dist)* | **`1.569115`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `1.419968 / 1.607243 ± 0.107417 / 1.592446 / 1.781265 / 1.911514 / 2.059195` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Anomaly Map Shape | `[256, 256]` |
| Mean Inference Latency (`CUDA`, `val.csv`) | **`31.34 ms / image`** *(benchmark pass: **`29.32 ms / image`**)* |

*(Minor audit note: `clean_check_score_mean` on the saved PNG benchmark copies was `1.617256` vs `1.607243` on direct `val.csv` JPGs — a benign `+0.010` JPEG→PNG serialization rounding difference.)*

---

## 5. Shared Synthetic Validation Benchmark (`visa_pcb1_synthetic_val_v1`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr | Syn Score Mean / Med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (`100` syn vs `100` clean) | `0.9333` | `0.9713` | `0.5387` | `0.8700` | `0.8873` | `2.6487 / 2.7401` |
| `structure_guided` (`100` syn vs `100` clean) | `0.8225` | `0.9959` | `0.7802` | `0.5900` | `0.9229` | `2.1462 / 1.9305` |
| **Macro Average (50 / 50)** | **`0.8779`** | **`0.9836`** | **`0.6594`** | **`0.7300`** | **`0.9051`** | — |

---

## 6. Objective Three-Model Comparison (`50` Normal Training Images, Synthetic Val Only)

| Metric | Structure-Guided DRAEM V2 (`50`) | Random DRAEM V2 (`50`) | PatchCore Baseline (`50`) |
| --- | ---: | ---: | ---: |
| **Macro Image AUROC** *(50/50)* | **`0.9046`** | `0.8488` | `0.8779` |
| **Macro Pixel AUROC** *(50/50)* | `0.9539` | `0.9657` | **`0.9836`** |
| **Macro Pixel AP** *(50/50)* | `0.7844` | **`0.7898`** | `0.6594` |
| **Macro Image Recall** (`q=0.95`) | **`0.7500`** | `0.6150` | `0.7300` |
| **Macro Pixel Recall** (`q=0.995`) | `0.8644` | `0.8556` | **`0.9051`** |
| `random_v2` ImgAUC / PxAUC / PxAP / ImgRec | `0.8522 / 0.9098 / 0.6536 / 0.620` | `0.9186 / 0.9488 /` **`0.7854`** `/ 0.770` | **`0.9333 / 0.9713`** `/ 0.5387 /` **`0.870`** |
| `structure_guided` ImgAUC / PxAUC / PxAP / ImgRec | **`0.9570 / 0.9980 / 0.9152 / 0.880`** | `0.7790 / 0.9825 / 0.7942 / 0.460` | `0.8225 / 0.9959 / 0.7802 / 0.590` |
| Fit / Train Duration | `13m49s` | `10m15s` | **`49.18 s`** *(~12–17× faster)* |
| Inference Latency (`CUDA`, `val.csv`) | `43.59 ms/img` | `40.51 ms/img` | **`31.34 ms/img`** |
| Saved Model / Bank Size | `324.69 MB` | `324.69 MB` | **`60.00 MB`** |
| Peak PyTorch VRAM (Reserved) | `3,902.0 MiB` | `3,902.0 MiB` | **`1,432.0 MiB`** *(fit)* / `1,004.0 MiB` *(val)* |
| Pretrained Backbone / Synthetic Training Data | No / Yes (`SG`) | No / Yes (`Random`) | **Yes (`ImageNet-1K`) / No** |

*(DRAEM reconstruction losses and 16-candidate checkpoint-selection statistics do not apply to PatchCore and are omitted accordingly.)*

### Visual & Objective Interpretation
- **Heatmap inspection:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/validation_heatmaps.png) (`vmin=1.03, vmax=2.52`):
  - `clean_0000` (`1.5108`) and `clean_0078` (`1.7128`) show mild patchy blue/cyan feature-distance texture across the frame.
  - `random_v2_0000` (thin off-board white scratch) scored `1.5108` — **all three** `50`-image models missed it.
  - `structure_guided_0000` (`transducer_damage`, **`2.6374`**), `random_v2_0078` (`irregular_poly`, **`3.0721`**), and `structure_guided_0078` (`pin_bend`, **`2.1539`**) were all cleanly detected **above `image_threshold = 1.7813`**.
- **Why PatchCore leads on `pxAUC`/`pxRec` yet trails DRAEM on `pxAP`:** Upsampling `32×32` patch descriptors `8×` to `256×256` with `gaussian_filter(sigma=4.0)` produces broader, smoother anomaly blobs — ideal for high recall and AUROC, softer on sharp synthetic pixel boundaries measured by pixel AP.
- **Balanced takeaway at `50` images:** PatchCore excels on **`macro_pixel_auroc` (`0.9836`), `macro_pixel_recall` (`0.9051`), `random_v2` image detection (`0.9333 / 0.870`), speed (`49.18 s` fit), latency (`31.34 ms`), and model size (`60 MB`)** — with zero synthetic defects. **Structure-Guided DRAEM V2** leads on **`macro_image_auroc` (`0.9046`), `macro_image_recall` (`0.750`), and `structure_guided` component defects (`0.9570 / 0.880`)**. **Random DRAEM V2** leads narrowly on **`macro_pixel_ap` (`0.7898`)**. Real-world superiority can only be determined on `manifests/test.csv` after all 12 models are frozen.

---

## 7. Scientific Limitations & Exact Artifact Locations

- **Limitations:**
  1. Synthetic validation (`visa_pcb1_synthetic_val_v1`) does **not** establish real VisA `pcb1` defect accuracy (`manifests/test.csv` untouched).
  2. PatchCore benefits from **ImageNet-1K pretraining** (`WideResNet50-2`), whereas both DRAEM models train from random initialization.
  3. Scoring uses `1`-NN (`topk_d[:, 0]`) rather than reweighted `k`-NN per the actual frozen `src/models/patchcore.py` implementation.
  4. PatchCore's `32×32` spatial grid + `sigma=4.0` blur limits razor-sharp localization precision on very thin defects (`random_scratch`).
- **Saved Artifacts (`results/models/patchcore_train_50/`):**
  - [memory_bank.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/memory_bank.pt) (`60.00 MB`)
  - [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/resolved_config.yaml) | [fit_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/fit_summary.json)
  - [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/validation_scores.csv)
  - [synthetic_val_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/synthetic_val_results.json) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_50/validation_heatmaps.png)

---

**Stopped after Module 3 Experiment 1 as instructed.** No PatchCore Experiment 2 (`100`), held-out test evaluation, or frontend/backend work has been started.
