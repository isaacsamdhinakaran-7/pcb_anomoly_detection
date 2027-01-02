# Module 3 — Experiment 4 Report: PatchCore Baseline (804 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS (`12` logical CPUs), NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (PASS — `12 / 12` Official Training Configurations Finished)** — All frozen files, all 11 prior official models, V1/diagnostic artifacts, and `manifests/test.csv` remain **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — FINAL OFFICIAL TRAINING EXPERIMENT COMPLETED CLEANLY (`24.97 min` TOTAL, `0` NaN/Inf, `0` TIES, EXACT DISK RELOAD)**

Module 3 — Experiment 4 (`manifests/train_full.csv`, `804` normal training images, `1,608` augmented views, `1,646,592 → 164,659 × 1,536` coreset) succeeded cleanly using the verified Option A two-pass streaming GPU-projected greedy k-center runner (`sqnorm_gemm`), completing **`~73.0×` faster** than the original CPU fallback (`22.26 min` vs `27.08 hrs`) and eliminating the `~19.63 GiB` RAM OOM hazard (`12.03 / 15.23 GB` peak RAM, `2,409 MiB` flat `nvidia-smi` fit VRAM).

---

## 1. Preflight & Methodology Verification (Phase 1 — PASS)

- **DRAEM V2 Frozen Hashes:** **`13 / 13`** verified intact.
- **Original PatchCore Frozen Hashes:** **`11 / 11`** verified intact (`src/models/patchcore.py`, `src/training/run_patchcore.py`, `configs/patchcore.yaml` untouched).
- **Verified Option A Streaming Hashes:**
  - `src/models/patchcore_streaming.py`: `f7dc832213286781d2b32067617d06fff73bf9a77376145cb850bc100c4c776d` (**OK**)
  - `src/training/run_patchcore_streaming.py`: `0453d4ea8d65baf7355162fe9fab7205691b42862bd0eb3caeee1830eb1c97bb` (**OK**)
- **Prior Artifacts:** `11 / 11` completed official configurations, V1 checkpoints, cached `wide_resnet50_2-95faca4d.pth` (`131.82 MB`), and `visa_pcb1_synthetic_val_v1` benchmark all verified intact.
- **Dataset (`dataset/Visa_20220922`):**
  - `manifests/train_full.csv`: **`804` normal, `804` unique, `0` anomalies, `0` missing**
  - `manifests/val.csv`: **`100` normal, `100` unique, `0` anomalies, `0` missing**
  - Nested subsets: `train_50 ⊂ train_100 ⊂ train_200 ⊂ train_full = True`; `train_full ∩ val = 0`
  - `manifests/test.csv`: **NOT ACCESSED**
- **Configuration:** `wide_resnet50_2` (`IMAGENET1K_V1`, frozen `eval()`), `layer2+layer3`, `256×256` ImageNet norm, `3×3` avg pool (`32×32` grid), `1,536`-dim bank, `proj_dim=128`, `augment_bank_with_180=true`, `coreset_sampling_ratio=0.10`, greedy k-center (`sqnorm_gemm`), `seed=42`, `batch_size=8`, `num_workers=0`, exact `1`-NN L2 (`topk_d[:, 0]`), bilinear upsample, `gaussian_filter(sigma=4.0)`, max anomaly-map image score, FP32.
- **Output Directory:** `results/models/patchcore_train_full/` (new & isolated; fresh memory-bank construction).

---

## 2. Memory-Bank Build, Stability & Hardware Monitoring (Phases 2–3)

| Metric | Measured Value | Pre-Run Estimate |
| --- | --- | --- |
| Processed Normal Images / Augmented Views | **`804` / `1,608`** | `804` / `1,608` |
| Extracted Patch Embeddings / Grid | **`1,646,592` × `1,536`** (`32 × 32`) | `1,646,592` |
| Projected CUDA Buffer (`proj_dim=128`, FP32) | **`804.0 MiB`** (`initial_idx = 755,504`) | `~804 MiB` |
| Selected Coreset Embeddings / Reduction | **`164,659` × `1,536`** (**`90.00%`**) | `~164,659` |
| Saved `memory_bank.pt` / Total Deployed Footprint | **`964.80 MB`** / **`1,096.62 MB`** *(+ `131.82 MB` backbone)* | `~965 MB` |
| NaN / Inf Embeddings / Dtype / Disk Reload | **`0`** / `torch.float32` / **`exact_equal = True`** | `0` |
| Pass-2 Reproducibility Max Projection Diff | **`1.37e-6`** | `~1e-6` |
| Pass 1 (Extract + Project) / Pass 2 (Recover `1,536`-dim) | **`24.91 s`** / **`37.44 s`** (total: `62.35 s`) | `~64 s` |
| Coreset Construction (`164,658` GPU `sqnorm_gemm` iters) | **`1,271.68 s` (`21.19 min`)** at **`7.7232 ms/iter`** | `21.23 min` (`7.74 ms/iter`) |
| **Total Fit Duration** | **`1,335.67 s` (`22.26 min`)** *(vs `27.08 hrs` CPU)* | `~22.3 min` |
| **Total Experiment Duration** (fit + cal + bench + plots) | **`1,498.40 s` (`24.97 min`)** | `25–27 min` |
| Fit Peak PyTorch VRAM (Alloc / Reserved) | **`1,964.0 MiB` / `2,312.0 MiB`** | — |
| Fit Peak `nvidia-smi` VRAM / GPU Util / Max Temp | **`2,409.0 MiB` / `6,144 MiB`** (`94%–97%` steady) / **`65.0 °C`** | `< 3.5 GiB` |
| Fit Peak System RAM / Process RSS | **`12.03 / 15.23 GB`** *(steady `9.90–11.30 GB`)* / `1,643.1 MiB` *(steady `408–570 MiB`)* | `< 12 GB` |
| Val Peak PyTorch VRAM (Alloc / Reserved) | `3,206.4 MiB` / `3,754.0 MiB` | — |

### Health-Check Trajectory
- **Early check (`5 min`):** `30,001 / 164,659` (`18.2%`), `7.771 ms/iter`, `GPU 96% / 2,409 MiB / 64 °C`, `RAM 11.22 GB / RSS 1,462 MiB`.
- **Midpoint check (`11.5 min`):** `80,001 / 164,659` (`48.6%`), `7.744 ms/iter`, `GPU 97% / 2,409 MiB / 65 °C`, `RAM 10.27 GB / RSS 570 MiB`.
- **Finish (`21.2 min` coreset):** `164,659 / 164,659` (`100%`), `7.723 ms/iter`, `GPU 95% / 2,409 MiB / 64 °C`, `RAM 9.95 GB / RSS 408 MiB` (zero errors, zero paging stalls, zero thermal throttling).

*(Note: CPU temperature is not exposed via unprivileged Windows sandbox APIs.)*

---

## 3. Clean Normal-Only Validation Calibration (Phase 4 — `manifests/val.csv`, `100` Normal)

| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| Score Scale | `unbounded_l2_distance_1nn` |
| **`image_threshold`** | **`1.485956`** |
| **`pixel_threshold`** | **`1.325979`** |
| Clean Score Min / Mean ± Std / Median | `1.179193` / **`1.348003 ± 0.086387`** / `1.333191` |
| Clean Score p95 / p99 / Max | `1.485956` / `1.634831` / `1.663916` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** *(zero ties)* |
| `px_fp_rate_ge` / Anomaly Map Shape | `0.0050` / `[256, 256]` |
| Mean Inference Latency (`val.csv` / `synth_val`) | **`370.93 ms / image`** / **`368.95 ms / image`** |

---

## 4. Shared Synthetic Validation Results (Phase 5 — `visa_pcb1_synthetic_val_v1`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr | Syn Score Mean / Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (`100` syn vs `100` clean) | `0.9464` | `0.9835` | `0.5439` | `0.9000` | `0.9197` | `2.5264` / `2.6518` |
| `structure_guided` (`100` syn vs `100` clean) | `0.9275` | `0.9971` | `0.7928` | `0.7500` | `0.9706` | `2.0177` / `1.7562` |
| **Macro Average (50 / 50)** | **`0.9369`** | **`0.9903`** | **`0.6683`** | **`0.8250`** | **`0.9451`** | `clean=1.3655`, `nan_inf=0` |

### Visual Heatmap Inspection ([validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_full/validation_heatmaps.png), `vmin=0.95, vmax=2.44`)
- `clean_0000` (`1.2295`) and `clean_0078` (`1.3915`): uniform cool blue; the mild bottom-right background artifact seen on `clean_0078` at `200` images disappeared at `804` images.
- `structure_guided_0000` (`transducer_damage`, `2.5435`): tight red hotspot (`2.07×` clean).
- `structure_guided_0078` (`pin_bend`, `1.9861`): clean hotspot directly on bent header pins (above `img_thr=1.485956`).
- `random_v2_0078` (`irregular_poly`, `3.0060`): saturated hotspot with Gaussian halo (`sigma=4.0`) slightly extending beyond the mask edge.
- `random_v2_0000` (`random_scratch` on gray mat, `1.2295`): **missed**, unchanged across all four PatchCore sizes (`3×3` avg-pooled `32×32` patch descriptors suppress thin scratches on textured mat background).

---

## 5. Objective Three-Model Comparison (`804` Normal Images — Synthetic Val Only)

| Metric | SG DRAEM V2 (`804`) | Random DRAEM V2 (`804`) | **PatchCore (`804`)** |
| --- | ---: | ---: | ---: |
| Deployed Footprint (incl. backbone) | **`324.69 MB`** | **`324.69 MB`** | `1,096.62 MB` (`964.80 MB` bank) |
| Build / Training Duration | `1h29m56s` (`5,395.5 s`) | `1h36m24s` (`5,784.0 s`) | **`22m16s` (`1,335.7 s`)** |
| **Macro Image AUROC** | **`0.9717`** | `0.9615` | `0.9369` |
| **Macro Pixel AUROC** | `0.9690` | **`0.9990`** | `0.9903` |
| **Macro Pixel AP** | `0.8967` | **`0.9391`** | `0.6683` |
| **Macro Image Recall** (`q=0.95`) | **`0.9400`** | `0.8400` | `0.8250` |
| **Macro Pixel Recall** (`q=0.995`) | `0.9329` | **`0.9818`** | `0.9451` |
| `random_v2` PxAP / ImgAUC / PxAUC | `0.8065 / 0.9438 / 0.9382` | **`0.9559 / 0.9733 / 0.9992`** | `0.5439 / 0.9464 / 0.9835` |
| `structure_guided` PxAP / ImgAUC / PxAUC | **`0.9869 / 0.9995 / 0.9999`** | `0.9224 / 0.9496 / 0.9989` | `0.7928 / 0.9275 / 0.9971` |
| Inference Latency (`val.csv`, CUDA) | **`39.95 ms / img`** | `40.51 ms / img` | **`370.93 ms / img`** *(`9.28×` slower)* |

**Key objective observations (synthetic val only):**
- At `804` images, **PatchCore** finishes fitting **`~4.0–4.3×` faster** than DRAEM V2 training, achieves strong `macro_pixel_auroc` (`0.9903`, beating SG DRAEM V2 `0.9690`), and beats SG DRAEM V2 on `macro_pixel_recall` (`0.9451` vs `0.9329`), **but** lags behind both DRAEM V2 models on `macro_image_auroc` (`0.9369`), `macro_image_recall` (`0.8250`), and `macro_pixel_ap` (`0.6683` — `-0.2708` vs Random V2, `-0.2284` vs SG V2), while requiring **`3.38×` more storage (`1,096.62 MB`) and `9.28×` slower CUDA inference (`370.93 ms/img`)**.
- Real VisA `pcb1` generalization remains completely untested until the Dell Latitude 7430 team executes the final frozen `manifests/test.csv` evaluation.

---

## 6. Saved Artifacts (`results/models/patchcore_train_full/`)

- `memory_bank.pt` (`964.80 MB`), `selected_coreset_indices.npy`, `resolved_config.yaml`, `fit_summary.json`, `validation_calibration.json`, `validation_scores.csv`, `synthetic_val_results.json`, `validation_heatmaps.png`.

**STOPPED after Module 3 Experiment 4 and final verification.** Held-out test evaluation (`manifests/test.csv`) has **not** been started.
