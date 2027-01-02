# Module 3 — Experiment 3 Report: PatchCore Baseline (200 Normal Images)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2027-01-01  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS (`12` logical CPUs, `torch_num_threads=6`), NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (PASS — Option A Streaming `sqnorm_gemm`)** — Original Phase 2 `BLOCKED` safety-gate findings preserved below; all frozen files (`13/13` DRAEM V2, `11/11` original PatchCore), all 10 prior official models, and `manifests/test.csv` remain **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — EXPERIMENT 3 COMPLETED IN `2.57 min` (`106.89 s` FIT) WITH ZERO METHODOLOGICAL CHANGE**

After stopping safely at the original Phase 2 CPU-fallback gate (**`100.5 min` / `~15.07 GB` RAM hazard**), **Option A** (two-pass streaming GPU-projected greedy k-center with `sqnorm_gemm`, verified **`100.00%` byte-for-byte row-set identical** on both `train_50` and `train_100` — see [PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md)) unblocked Experiment 3 cleanly:
- **Fit time:** **`106.89 s` (`1.78 min`)** vs `100.5 min` CPU fallback (**`56.4×` faster fit**; `89.28 s` coreset vs `6,032.4 s` CPU = **`67.6×` faster coreset**)
- **Total wall time (fit + disk reload + calibration + synthetic val + heatmaps):** **`154.02 s` (`2.57 min`)**
- **Peak memory:** `10.34 / 15.23 GB` RAM (`1,580.2 MiB` RSS), **`815.2 / 1,104.0 MiB`** PyTorch fit VRAM (`1,201.0 MiB` `nvidia-smi`, `64.0 °C`)
- **Memory bank:** **`40,960 × 1,536`** FP32 (`240.00 MB` bank / **`371.82 MB` deployed** incl. `131.82 MB` `wide_resnet50_2`), **`0` NaN/Inf**, **exact disk reload**, **`0` threshold ties**
- **Synthetic Val (`visa_pcb1_synthetic_val_v1`):** **`macro_image_auroc=0.9151`**, **`macro_pixel_auroc=0.9878`**, **`macro_pixel_ap=0.6632`**, **`macro_image_recall=0.7700`**, **`macro_pixel_recall=0.9251`**

---

## 1. Optimization History & Original Phase 2 `BLOCKED` Findings (Preserved)

Before Option A was approved and executed, the initial unmodified Phase 2 safety audit stopped Experiment 3 **before** launching `patchcore_train_200`:
- **`src/models/patchcore.py` CPU fallback trigger:** `full_count > 300,000` triggered on `train_200` (`409,600` patches) and `train_full` (`1,646,592` patches).
- **`torch.cat` RAM hazard (line 135):** Temporarily held both `all_patches` and `full_bank` in CPU RAM simultaneously (`~15.07 / 15.23 GB` on Exp 3; **`~19.63 GiB`** on Exp 4 — exceeding physical RAM!).
- **Pairwise distance audit:** `_greedy_coreset` allocated only `[N]` (`1.56 MiB` for Exp 3) — **no** $N \times N$ matrix.
- **Measured CPU fallback benchmark (`Ryzen 7 7445HS`, `6` threads, `80` iters):** **`147.24 ms / iter`** → projected Exp 3 **`6,032.4 s` (`100.5 min`)**, projected Exp 4 **`97,471 s` (`27.08 hrs`)**.
- **Resolution — Approved Option A (`sqnorm_gemm`):** Separate helper [`src/models/patchcore_streaming.py`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/models/patchcore_streaming.py) (`SHA-256: f7dc832213286781d2b32067617d06fff73bf9a77376145cb850bc100c4c776d`) and runner [`src/training/run_patchcore_streaming.py`](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/training/run_patchcore_streaming.py) (`SHA-256: 0453d4ea8d65baf7355162fe9fab7205691b42862bd0eb3caeee1830eb1c97bb`). Verified against original saved `patchcore_train_50` (**`10,240/10,240` exact `blake2b` row-set match**) and `patchcore_train_100` (**`20,480/20,480` exact `blake2b` row-set match**), with **`0.0`** difference in every validation score, heatmap pixel, and calibration threshold. Zero frozen files were edited.

---

## 2. Preflight, Dataset & Frozen Methodology Verification

- **Frozen Hashes:** `13 / 13` DRAEM V2 hashes intact; `11 / 11` original PatchCore hashes intact (`configs/patchcore.yaml`, `src/models/patchcore.py`, `src/training/run_patchcore.py` unmodified).
- **Dataset (`dataset/Visa_20220922`):**
  - `manifests/train_200.csv`: **`200` normal images, `0` anomalies, `0` missing**
  - `manifests/val.csv`: **`100` normal images, `0` anomalies, `0` missing**
  - Nested subsets: `train_50 ⊂ train_100 ⊂ train_200 = True`; `train_200 ∩ val = 0`
  - `manifests/test.csv`: **COMPLETELY UNTOUCHED**
- **Configuration (identical to Exps 1–2):** `wide_resnet50_2` (`IMAGENET1K_V1` cached `131.82 MB`, frozen `eval()`), `layer2+layer3`, `256×256` ImageNet norm, `3×3` avg pool (`32×32` grid), `1,536`-dim bank, `augment_bank_with_180=true`, `proj_dim=128`, `coreset_sampling_ratio=0.10`, greedy k-center (`sqnorm_gemm`), `seed=42`, `batch_size=8`, `num_workers=0`, exact `1`-NN L2 (`topk_d[:, 0]`), bilinear upsample, `gaussian_filter(sigma=4.0)`, max anomaly-map image score, FP32.
- **Output Directory:** `results/models/patchcore_train_200/` (fresh & isolated; fresh memory-bank construction).

---

## 3. Memory-Bank Build, Stability & Hardware Resource Summary

| Metric | Measured Value |
| --- | --- |
| Processed Training Images / Augmented Views | **`200` / `400`** |
| Extracted Patch Embeddings / Dim / Grid | **`409,600` × `1,536`** (`32 × 32`) |
| Projected CUDA Buffer (`proj_dim=128`, FP32) | **`200.0 MiB`** (`initial_idx = 187,936`) |
| Selected Coreset Embeddings / Reduction | **`40,960` × `1,536`** (**`90.00%`** reduction) |
| Saved `memory_bank.pt` Size / Deployed Footprint | **`240.00 MB`** / **`371.82 MB`** *(+ `131.82 MB` `wide_resnet50_2` cache)* |
| NaN / Inf Embeddings / Dtype / Disk Reload Check | **`0`** / `torch.float32` / **`exact_equal = True`** |
| Pass-2 Reproducibility Max Projection Diff | **`1.37e-6`** |
| Pass 1 (Extract + Project) / Pass 2 (Recover `1,536`-dim) | `6.89 s` / `9.79 s` (total extract: `16.68 s`) |
| Coreset Construction (`40,959` GPU `sqnorm_gemm` iters) | **`89.28 s`** (**`2.1798 ms / iter`**) |
| **Total Fit Duration** | **`106.89 s` (`1.78 min`)** *(vs `100.5 min` CPU fallback)* |
| **Total Experiment Duration** (fit + cal + bench + plots) | **`154.02 s` (`2.57 min`)** |
| Fit Peak PyTorch VRAM (Alloc / Reserved) | **`815.2 MiB` / `1,104.0 MiB`** |
| Fit Peak `nvidia-smi` VRAM / GPU Util / Max Temp | **`1,201.0 MiB` / `6,144 MiB`** (`84%–90%` util) / **`64.0 °C`** |
| Fit Peak System RAM / Process RSS | **`10.34 / 15.23 GB`** / **`1,580.2 MiB`** *(zero paging)* |
| Val Peak PyTorch VRAM (Alloc / Reserved) | `1,284.8 MiB` / `1,564.0 MiB` |

---

## 4. Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` Normal)

| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| Score Scale | `unbounded_l2_distance_1nn` |
| **`image_threshold`** | **`1.671030`** |
| **`pixel_threshold`** | **`1.433611`** |
| Clean Score Min / Mean ± Std / Median | `1.264487` / **`1.466659 ± 0.092550`** / `1.452379` |
| Clean Score p95 / p99 / Max | `1.671030` / `1.709808` / `1.736208` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** *(zero ties)* |
| `px_fp_rate_ge` / Anomaly Map Shape | `0.0050` / `[256, 256]` |
| Mean Inference Latency (`val.csv` / `synth_val`) | **`93.61 ms / image`** / **`92.30 ms / image`** |

---

## 5. Shared Synthetic Validation Results (`visa_pcb1_synthetic_val_v1`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr | Syn Score Mean / Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (`100` syn vs `100` clean) | `0.9371` | `0.9790` | `0.5381` | `0.8900` | `0.8975` | `2.5915` / `2.6954` |
| `structure_guided` (`100` syn vs `100` clean) | `0.8930` | `0.9965` | `0.7883` | `0.6500` | `0.9528` | `2.0804` / `1.8302` |
| **Macro Average (50 / 50)** | **`0.9151`** | **`0.9878`** | **`0.6632`** | **`0.7700`** | **`0.9251`** | `clean=1.4813`, `nan_inf=0` |

### Visual Heatmap Inspection ([validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/patchcore_train_200/validation_heatmaps.png), `vmin=0.97, vmax=2.48`)
- `clean_0000` (`normal`, `1.3659`) and `clean_0078` (`normal`, `1.4965`): uniform cool blue, comfortably below `img_thr=1.671030` (mild background texture response bottom-right on `0078`).
- `structure_guided_0000` (`transducer_damage`, `2.5864`): tight, high-contrast red hotspot directly on the damaged transducer.
- `structure_guided_0078` (`pin_bend`, `2.0532`): clean yellow-orange hotspot centered on the bent header pins.
- `random_v2_0078` (`irregular_poly`, `3.0309`): strong saturated hotspot over the polygon, with Gaussian-smoothed halo (`sigma=4.0`) spilling slightly outside the sharp mask boundary (matching the `pxAUC=0.9790` vs `pxAP=0.5381` gap).
- `random_v2_0000` (`random_scratch` on gray background mat, `1.3659`): **missed** — thin scratch blends into normal textured mat patches after `3×3` avg pooling at `32×32`.

---

## 6. Objective Three-Model Comparison (`200` Normal Images — Synthetic Val Only)

| Metric | SG DRAEM V2 (`200`) | Random DRAEM V2 (`200`) | **PatchCore (`200`)** |
| --- | ---: | ---: | ---: |
| Model / Bank Size (Deployed Footprint) | `324.69 MB` | `324.69 MB` | `240.00 MB` bank (**`371.82 MB` total**) |
| Training / Fit Duration | `25m45s` (`1,544.6 s`) | `26m09s` (`1,568.8 s`) | **`1m47s` (`106.89 s`)** |
| **Macro Image AUROC** | **`0.9451`** | `0.9189` | `0.9151` |
| **Macro Pixel AUROC** | `0.9584` | **`0.9896`** | `0.9878` |
| **Macro Pixel AP** | `0.8476` | **`0.8692`** | `0.6632` |
| **Macro Image Recall** (`q=0.95`) | **`0.8200`** | `0.7200` | `0.7700` |
| **Macro Pixel Recall** (`q=0.995`) | `0.9019` | **`0.9301`** | `0.9251` |
| `random_v2` ImgAUC / PxAUC / PxAP | `0.8990 / 0.9170 / 0.7253` | **`0.9548 / 0.9944 / 0.8751`** | `0.9371 / 0.9790 / 0.5381` |
| `random_v2` ImgRec / PxRec | `0.7000 / 0.8069` | `0.8500 / 0.9431` | **`0.8900`** / `0.8975` |
| `structure_guided` ImgAUC / PxAUC / PxAP | **`0.9912 / 0.9998 / 0.9698`** | `0.8830 / 0.9848 / 0.8634` | `0.8930 / 0.9965 / 0.7883` |
| `structure_guided` ImgRec / PxRec | **`0.9400 / 0.9969`** | `0.5900 / 0.9171` | `0.6500 / 0.9528` |
| Inference Latency (`val.csv`, CUDA) | **`40.18 ms / image`** | `43.82 ms / image` | **`93.61 ms / image`** *(`2.33×` slower)* |

**Key objective observations (synthetic val only — real defect accuracy awaits `manifests/test.csv`):**
- **Build time:** PatchCore (`1.78 min`) is **`~14.5×` faster to fit** than DRAEM V2 training (`~26 min`).
- **Deployment trade-off reverses at `200` images:** PatchCore is now **both larger deployed (`371.82 MB` vs `324.69 MB`) and `>2.1×` slower at inference (`93.61 ms` vs `40.18–43.82 ms`)** because exact `1`-NN L2 scales linearly with bank size.
- **Detection profile:** On `visa_pcb1_synthetic_val_v1`, **SG DRAEM V2** leads `macro_image_auroc` (`0.9451`) and `macro_image_recall` (`0.8200`); **Random DRAEM V2** leads `macro_pixel_ap` (`0.8692`), `macro_pixel_auroc` (`0.9896`), and `macro_pixel_recall` (`0.9301`); **PatchCore** achieves competitive `macro_pixel_auroc` (`0.9878`) and `random_v2` `imgRec` (`0.8900`) but lags sharply on `macro_pixel_ap` (`0.6632`) due to blurred `32×32` patch halos and missed thin mat scratches.

---

## 7. PatchCore Scaling (`50 → 100 → 200`) & Revised Experiment 4 (`804`) Estimate

| Metric | PatchCore `50` | PatchCore `100` | **PatchCore `200`** | PatchCore `804` *(Est. Option A)* |
| --- | ---: | ---: | ---: | ---: |
| Coreset (`K × 1,536`) | `10,240` | `20,480` | `40,960` | `164,659` |
| Bank / Deployed Size | `60.00 / 191.82 MB` | `120.00 / 251.82 MB` | `240.00 / 371.82 MB` | `~964.80 / ~1,096.62 MB` |
| Fit Duration | `49.18 s` *(cdist)* | `177.48 s` *(cdist)* | **`106.89 s`** *(`sqnorm_gemm`)* | **`~22.3 min`** *(`sqnorm_gemm`)* |
| Clean Score Mean / `img_thr` | `1.6072 / 1.7813` | `1.5373 / 1.7385` | **`1.4667 / 1.6710`** | — |
| Macro Image AUROC | `0.8779` | `0.8987` | **`0.9151`** | — |
| Macro Pixel AUROC | `0.9836` | `0.9862` | **`0.9878`** | — |
| Macro Pixel AP | `0.6594` | `0.6617` | **`0.6632`** | — |
| Macro Img / Px Recall | `0.7300 / 0.9051` | `0.7350 / 0.9175` | **`0.7700 / 0.9251`** | — |
| Inference Latency (`val.csv`) | `31.34 ms` | `48.97 ms` | **`93.61 ms`** | `~360–380 ms/img` *(est.)* |

**Experiment 4 (`804` normal images, `1,646,592 → 164,659`) Feasibility Verdict:** **FULLY FEASIBLE** under Option A `sqnorm_gemm` (`~21.2 min` coreset + `~1.1 min` pass 1+2 + `~3–4 min` val/bench ≈ **`~25–27 min` total**; `804 MiB` projected VRAM, `964.8 MiB` final CPU bank, `<12 GB` RAM — zero OOM/paging risk, vs `27.08 hrs` / `19.63 GiB` OOM on the original CPU fallback!).

---

## 8. Scientific Limitations & Artifact Locations

- **Synthetic validation ≠ real defect accuracy:** Metrics on `visa_pcb1_synthetic_val_v1` measure synthetic-anomaly ranking only; real VisA `pcb1` evaluation on `manifests/test.csv` remains held out until all `12/12` models are frozen.
- **No retraining variance:** Single deterministic seed (`42`) per configuration.
- **Saved artifacts (`results/models/patchcore_train_200/`):** `memory_bank.pt`, `selected_coreset_indices.npy`, `resolved_config.yaml`, `fit_summary.json`, `validation_calibration.json`, `validation_scores.csv`, `synthetic_val_results.json`, `validation_heatmaps.png`.

**STOPPED after Module 3 Experiment 3 as instructed.** Experiment 4 (`manifests/train_full.csv`) and unified held-out test evaluation (`manifests/test.csv`) have **not** been started.
