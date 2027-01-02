# Module 1 — V2 Experiment 4 Report: Structure-Guided DRAEM (Full 804 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — Final experiment of Module 1; all V1, V2 Exps 1–3, and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — ALL CHECKS PASSED; HIGHEST SYNTHETIC VALIDATION PERFORMANCE IN MODULE 1**

Official V2 Experiment 4 (`train_full`, `804` normal training images) completed all `40 / 40` epochs cleanly with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, **`0` calibration threshold ties**, and flat **`3,898.0 MiB`** PyTorch reserved VRAM. The frozen 16-candidate protocol selected **`epoch_035.pt` (`raw`)**, achieving:
- **Macro (50 / 50):** `pixel_ap = 0.8967`, `image_auroc = 0.9717`, `pixel_auroc = 0.9690`, `image_recall = 0.9400`, `pixel_recall = 0.9329`
- **`structure_guided`:** `pixel_ap = 0.9869`, `image_auroc = 0.9995`, `pixel_auroc = 0.9999`, `image_recall = 1.0000`, `pixel_recall = 1.0000`
- **`random_v2` (OOD synthetic):** `pixel_ap = 0.8065`, `image_auroc = 0.9438`, `pixel_auroc = 0.9382`, `image_recall = 0.8800`, `pixel_recall = 0.8658`

*(Synthetic validation results do **not** establish real VisA `pcb1` defect-detection accuracy; `manifests/test.csv` remains completely isolated.)*

---

## 1. Frozen Methodology & Dataset Integrity Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified before and after training, `0` mismatches/missing**).
- **Config / Trainer:** `src/training/train_draem_v2.py` | [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml) | Runner: `run_official_v2_exp.py` (`--stream-accum`, exact memory-efficient group-buffered counterpart to `train_one_epoch_accum`).
- **Exact Frozen Settings:** Pure FP32 (`use_amp=false`), original `DRAEM` (`BatchNorm2d`, `base_width=64`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Preflight RAM-Safety Check & Streaming Accumulation:**
  - Caching `804` training images took `25.48–25.61 s` and added `1,790.2 MiB` RSS (`12.28 / 15.23 GB` system RAM used before loading CUDA/model/val/epoch buffers).
  - Because `train_one_epoch_accum` materializes `batches = list(loader)` (`~1.4 GiB` extra per epoch for `804` FP32 augmented tensors), `--stream-accum` streamed at most `grad_accum_steps=2` micro-batches (`~14 MiB`) in RAM without touching any of the `13` frozen files or changing any training hyperparameter. Equivalence test confirmed `ref vs stream` max param diff (`0.000999`) matches baseline `ref vs ref` CUDA backward non-determinism (`0.001002`).
- **Dataset Verification:** `dataset/Visa_20220922`:
  - `manifests/train_full.csv`: **`804` normal (`uniq=804`), `0` anomalies, `0` missing files**.
  - `manifests/val.csv`: **`100` normal (`uniq=100`), `0` missing files**.
  - Nested subsets: **`train_50 ⊂ train_100 ⊂ train_200 ⊂ train_full = True`**; **`train_full ∩ val = 0`**.
  - `manifests/test.csv`: **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_structure_guided_v2_fp32_train_full/` (new & isolated; all prior V1, V2, and diagnostic artifacts preserved untouched).

---

## 2. Training Execution, Stability & Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (`40` epochs, incl. per-epoch 100-img val + ckpt) | **`1h29m56s` (`5,395.54 s`)** |
| Total End-to-End Wall Time (`task-569`, incl. 16-cand selection + BN recal + cal + plots) | **`1h50m53s`** (`~20m57s` selection/calibration/plots) |
| Cache Init Time | `25.48 s` (`804` train + `100` val) |
| Mean Epoch Time (`train_summary.json` / loop range) | **`134.89 s`** (`131.45–138.59 s`, loop mean `134.09 s`) |
| Optimizer Steps / Micro-batches / Samples per Epoch | **`101` / `201` / `804`** |
| Incomplete Final Accumulation Group (all `40` epochs) | **`last_group_micros = 1`, `last_group_samples = 4`** (exact sample-weighted) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.49826 → 0.30499` (`L2: 0.01295 → 0.00236`, `SSIM: 0.47570 → 0.30241`, `Focal: 0.00961 → 0.00022`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.01324 → 0.00258`, `vSSIM: 0.48580 → 0.32245`, `vFP: 0.21747 → 0.04345` |
| Discriminative Max BN Variance | `6.56` (Ep 1) → `9.71` (Ep 25) → **`51.51` (Ep 26)** → peak `53.78` (Ep 28) → `51.89` (Ep 40; winner Ep 35: **`51.86`**) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,110.8 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,898.0` across all `40` epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (dead flat across all `40` epochs, zero WDDM paging) |
| GPU Utilization Range | `0%–100%` (instantaneous `nvidia-smi` sample; `100%` on most epochs) |
| GPU Temperature Range | `61.0–65.0 °C` (peak **`65.0 °C`**) |
| System RAM Used / Available Range | **`10.14–13.42 GB` / `15.23 GB`** (`1.82–5.10 GB` free headroom) |
| Process RSS Range | `1,218.2–3,446.6 MiB` (settled `~1.3–1.6 GiB` after initial Windows working-set trim) |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`weights_unchanged_verified: True`** (`40` BN layers recalibrated per copy via exact cumulative moving average `momentum=None`, `passes=2`, `base_epoch_offset=10000`, `batch_size=4`, `shuffle=False`, `1,608` training samples seen per recalibration, zero val/test access).
- **Notable observations:**
  - `bn_recal` edged `raw` at epochs `5, 10, 15, 20, 25, 30` (largest gain at Ep 5: `0.8030 → 0.8233`), while **`raw` narrowly edged `bn_recal` at epochs `35` (`0.8967` vs `0.8957`) and `40` (`0.8921` vs `0.8914`)**.
  - At Ep 26, `disc_max_bn_var` jumped abruptly from `9.71` → `51.51` (staying `51.29–53.78` through Ep 40), yet pure FP32 completely avoided softmax underflow (`clean_exact_zero_frac = 0.000000` at all `16` candidates; winner `clean_logit_diff_min = -4.67`, `mean = -3.10`).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Img Rec | Px Rec | Exact Zero | Max BN Var | `lMin` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.8030` / `0.8233` | `0.9030` / `0.9163` | `0.9501` / `0.9556` | `0.6792` / `0.7055` | `0.9267` / `0.9410` | `0.740` / `0.840` | `0.855` / `0.873` | `0.0` / `0.0` | `13.00` / `13.47` | `-4.61` / `-4.51` |
| 10 | `raw` / `bn_recal` | True / True | `0.8716` / `0.8740` | `0.9529` / `0.9561` | `0.9627` / `0.9640` | `0.7729` / `0.7767` | `0.9702` / `0.9712` | `0.850` / `0.870` | `0.914` / `0.918` | `0.0` / `0.0` | `11.91` / `11.54` | `-3.91` / `-4.47` |
| 15 | `raw` / `bn_recal` | True / True | `0.8779` / `0.8814` | `0.9681` / `0.9666` | `0.9744` / `0.9743` | `0.7812` / `0.7858` | `0.9746` / `0.9770` | `0.915` / `0.910` | `0.920` / `0.921` | `0.0` / `0.0` | `11.77` / `11.63` | `-7.05` / `-7.88` |
| 20 | `raw` / `bn_recal` | True / True | `0.8748` / `0.8813` | `0.9574` / `0.9644` | `0.9726` / `0.9704` | `0.7733` / `0.7832` | `0.9763` / `0.9794` | `0.875` / `0.905` | `0.921` / `0.924` | `0.0` / `0.0` | `9.33` / `9.47` | `-31.04` / `-24.40` |
| 25 | `raw` / `bn_recal` | True / True | `0.8818` / `0.8901` | `0.9588` / `0.9675` | `0.9674` / `0.9709` | `0.7847` / `0.7972` | `0.9788` / `0.9831` | `0.880` / `0.925` | `0.919` / `0.927` | `0.0` / `0.0` | `9.71` / `9.75` | `-4.22` / `-4.27` |
| 30 | `raw` / `bn_recal` | True / True | `0.8877` / `0.8892` | `0.9650` / `0.9677` | `0.9648` / `0.9658` | `0.7915` / `0.7938` | `0.9839` / `0.9846` | `0.915` / `0.930` | `0.926` / `0.928` | `0.0` / `0.0` | `52.66` / `52.79` | `-5.34` / `-5.35` |
| **35** | **`raw`** | **True** | **`0.8967`** | **`0.9717`** | **`0.9690`** | **`0.8065`** | **`0.9869`** | **`0.940`** | **`0.933`** | **`0.0`** | **`51.86`** | **`-4.67`** |
| 35 | `bn_recal` | True | `0.8957` | `0.9718` | `0.9668` | `0.8043` | `0.9870` | `0.940` | `0.932` | `0.0` | `51.95` | `-5.06` |
| 40 | `raw` / `bn_recal` | True / True | `0.8921` / `0.8914` | `0.9724` / `0.9716` | `0.9672` / `0.9669` | `0.7981` / `0.7969` | `0.9862` / `0.9859` | `0.935` / `0.935` | `0.930` / `0.928` | `0.0` / `0.0` | `51.89` / `52.06` | `-5.46` / `-5.22` |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/best_validated.pt) (`324.69 MB`, source: `epoch_035.pt`, variant: **`raw`**).
- **Reload Verification:** Exact match (`macro_pixel_ap=0.8967`, `macro_image_auroc=0.9717`, `macro_pixel_auroc=0.9690`, `eligible=True`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (`100` syn vs `100` clean) | `0.9438` | `0.9382` | `0.8065` | `0.8800` | `0.8658` |
| `structure_guided` (`100` syn vs `100` clean) | `0.9995` | `0.9999` | `0.9869` | `1.0000` | `1.0000` |
| **Macro Average (50 / 50)** | **`0.9717`** | **`0.9690`** | **`0.8967`** | **`0.9400`** | **`0.9329`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.381464`** |
| **`pixel_threshold`** | **`0.091470`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.076704 / 0.181709 ± 0.094211 / 0.150061 / 0.381464 / 0.407006 / 0.472921` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | **`0.00244` / `0.30305`** |
| `clean_logit_diff` (Min / Mean / Max) | `-4.67` / `-3.10` / `+1.88` |
| `clean_exact_zero_frac` | **`0.000000`** |
| `bottom_to_interior_ratio` | `0.55` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`39.95 ms / image`** (`validation_calibration.json`; `38.05 ms` in selection pass) |

---

## 5. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/training_curves.png) — textbook monotonic convergence (`Total 0.4983 → 0.3050`), crisp step-down after LR milestone Ep 28 (`1e-4 → 2e-5`), calm normal val (`vSSIM 0.4858 → 0.3225`, `vFP 0.2175 → 0.0435`), flat VRAM at `3,898.0 MiB`. The sharp Ep 26 BN-variance step (`9.71 → 51.51`) is clearly visible in Panel 3 yet caused zero degradation in val losses or downstream metrics.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_heatmaps.png) (`vmax=0.7720`):
  - `clean_0000` (normal): whisper-quiet uniform deep blue **`0.0821`** (down from `0.3052 → 0.2059 → 0.1609`).
  - `structure_guided_0000` (`transducer_damage`): razor-sharp localized hotspot **`0.9646`** (**`11.7×`** clean).
  - `random_v2_0078` (`irregular_poly`): tight mask-aligned localization **`0.9828`**.
  - `structure_guided_0078` (`pin_bend`): sharp localized hotspot on the bent pin **`0.8503`**.
  - `clean_0078` (normal): **`0.3811`** (just below `image_threshold=0.381464`, faint glow around inner header/transducer rims).
- **Honest limitations:**
  1. **Isolated off-board scratch blind spot:** `random_v2_0000` (thin white scratch on dark foam outside the PCB) scored `0.0823` vs `0.0821` clean — consistent across all four structure-guided models.
  2. **Ep 26 BN-variance step (`9.71 → 51.51`) & Ep 20 logit-min dip (`-31.04`):** Although pure FP32 completely prevented numerical collapse (`0.0` exact-zero, `16/16` eligible), elevated BN running variance in BatchNorm2d remains an intrinsic characteristic of the original DRAEM architecture at larger step counts and should be watched during Module 2 (Random DRAEM V2 `train_full`).
  3. **Memory-efficient streaming note:** `--stream-accum` streamed groups of `2` micro-batches to stay safely inside `16 GB` RAM without altering any frozen file or hyperparameter (empirically verified equal to `list(loader)` within baseline CUDA backward `atomicAdd` non-determinism).
  4. **Synthetic ≠ real:** `visa_pcb1_synthetic_val_v1` measures synthetic validation only; real VisA `pcb1` defect accuracy cannot be claimed until unified held-out test evaluation after all modules are frozen. `manifests/test.csv` remains untouched.

---

## 6. Saved Artifacts (`results/models/draem_structure_guided_v2_fp32_train_full/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/best_validated.pt) (`324.69 MB`, Ep `35`, `raw`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_full/validation_heatmaps.png)

---

**Experiment 4 PASSED all required checks.** See [MODULE_1_V2_COMPLETION_REPORT.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/MODULE_1_V2_COMPLETION_REPORT.md) for the complete 4-experiment Module 1 comparison and Module 2 readiness summary.
