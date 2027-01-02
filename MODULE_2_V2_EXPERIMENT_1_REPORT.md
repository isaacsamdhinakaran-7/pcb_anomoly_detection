# Module 2 — V2 Experiment 1 Report: Random DRAEM (50 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1, Module 1 V2 (`50, 100, 200, 804`), and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID TRAINING, CHECKPOINT SELECTION, AND CALIBRATION COMPLETED**

*(Per protocol, PASS indicates successful training, valid frozen 16-candidate checkpoint selection, and non-degenerate clean-only calibration — **not** superiority over another model.)*

Random DRAEM V2 (`50` normal training images, pure FP32, `BS=4×2=8`, non-streaming accumulation) completed all `40 / 40` epochs with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, **`0` calibration threshold ties**, and flat **`3,902.0 MiB`** PyTorch reserved VRAM. The frozen selector chose **`epoch_040.pt` (`bn_recal`)**, achieving `macro_pixel_ap = 0.7898`, `macro_image_auroc = 0.8488`, and `macro_pixel_auroc = 0.9657`.

---

## 1. Frozen Methodology & Scientific Fairness Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified before and after training, `0` mismatches**).
- **Config / Trainer / Runner:** [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml) | `src/training/train_draem_v2.py` | `run_official_v2_exp.py` (**`stream_accum=False`**, matching Module 1 Exp 1).
- **Automated Config Diff (`28` keys compared vs `configs/draem_structure_guided_v2_fp32.yaml`):** **Exactly `3` intended differences**:
  1. `experiment_name`: `'draem_structure_guided_v2_fp32'` → `'draem_random_v2_fp32'`
  2. `synthetic_mode`: `'structure_guided'` → `'random_v2'`
  3. `training.output_dir`: `'results/models_v2/draem_structure_guided_v2_fp32'` → `'results/models_v2/draem_random_v2_fp32'` *(overridden to isolated `results/models/draem_random_v2_fp32_train_50`)*
- **Identical Frozen Hyperparameters:** Original `DRAEM` (`BatchNorm2d`, `base_width=64`), pure FP32 (`use_amp=false`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Dataset Integrity:** `dataset/Visa_20220922` — `manifests/train_50.csv` (`50` normal, `50` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `0` overlap — identical to Module 1 Exp 1. `manifests/test.csv` **NOT ACCESSED**.

### Algorithmic Difference: `random_v2` vs `structure_guided` (`src/synthetic/defect_generators.py`)
- **Shared identically:** Same `DRAEMTrainDataset`, `(512, 384)` work resolution, per-sample deterministic RNG (`base_seed + epoch * 100003 + idx * 97`), `alt_idx` cross-image sampling, `random_flip_180=True`, `_create_anomaly_texture` (`alt_image`, `color_jitter`, `noise_stripes`, `burnt_dark`, `metallic_bright`), `_generate_perlin_mask`, and `_blend_mask`.
- **`random_v2` (unconstrained):** Samples `(cx, cy)` uniformly across the full frame (margin `max(24, min(h,w)//14)`), radius `[min//16, min//6]`, uniform choice of `perlin_blob` (`thr=0.48`), `irregular_poly` (`10–20` vertices), or `random_scratch` (`3–6` pt polyline), blended with `beta ~ U(0.55, 0.95)` and **zero PCB/component mask clipping**.
- **`structure_guided` (PCB-aware):** Weighted choice among 6 component-targeted primitives (`pin_bend`/`pin_oxidation` `0.22`, `solder_melt_bridge` `0.22`, `transducer_*` `0.22`, `surface_scratch` `0.18`, `crystal_*` `0.08`, `surface_patch` `0.08`), clipped physically onto detected PCB component masks.

---

## 2. Training Execution, Stability & Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (`40` epochs, incl. per-epoch 100-img val + ckpt) | **`10m15s` (`614.75 s`)** |
| Total End-to-End Wall Time (`task-631`, incl. 16-cand selection + BN recal + cal + plots) | **`16m21s`** |
| Cache Init Time | `1.52 s` (`50` train + `100` val) |
| Mean Epoch Time (`train_summary.json` / loop range) | **`15.37 s`** (`14.25–15.62 s`, loop mean `14.62 s`) |
| Optimizer Steps / Micro-batches / Samples per Epoch | **`7` / `13` / `50`** (`non-streaming`, `stream_accum=False`) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.65683 → 0.37642` (`L2: 0.02853 → 0.00509`, `SSIM: 0.59617 → 0.36846`, `Focal: 0.03213 → 0.00287`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.02902 → 0.00549`, `vSSIM: 0.57616 → 0.39031`, `vFP: 0.44410 → 0.17198` |
| Discriminative Max BN Variance | `1.20` (Ep 1) → `3.77` (Ep 15) → peak `5.18` (Ep 33) → `4.98` (Ep 40; winner Ep 40 BN recal: **`5.03`**) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,112.5 MiB` / `3,902.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,902.0` across all `40` epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,993.0 MiB` / `6,144 MiB`** (dead flat across all `40` epochs, zero WDDM paging) |
| GPU Utilization / Temperature Range | `0%–100%` / `60.0–64.0 °C` (peak **`64.0 °C`**) |
| System RAM Used / Process RSS Range | **`9.82–11.82 / 15.23 GB`** / `685.2–1,900.6 MiB` |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`weights_unchanged_verified: True`** (`40` BN layers recalibrated per copy, `2` passes, `100` training samples seen, `BS=4`, `base_epoch_offset=10000`, `source_manifest_only=true`, zero val/test access).
- **Notable BN-recalibration effect:** `bn_recal` improved `macro_pixel_ap` at `7 / 8` periodic epochs (only slight dip at Ep 10: `0.6481 → 0.6360`), rescuing the Ep 15 dip (`0.4970 → 0.6475`, **`+0.1505`**) and narrowly winning at Ep 40 (`0.7898` vs `raw` `0.7897`).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Img Rec | Px Rec | Exact Zero | Max BN Var | `lMin` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.3426` / `0.4244` | `0.6344` / `0.7001` | `0.9065` / `0.8973` | `0.2064` / `0.3756` | `0.4788` / `0.4731` | `0.135` / `0.190` | `0.577` / `0.642` | `0.0` / `0.0` | `2.76` / `2.75` | `-2.00` / `-2.23` |
| 10 | `raw` / `bn_recal` | True / True | `0.6481` / `0.6360` | `0.7487` / `0.7671` | `0.9322` / `0.9345` | `0.5889` / `0.5954` | `0.7072` / `0.6766` | `0.475` / `0.495` | `0.707` / `0.703` | `0.0` / `0.0` | `2.60` / `2.56` | `-2.34` / `-2.30` |
| 15 | `raw` / `bn_recal` | True / True | `0.4970` / `0.6475` | `0.6904` / `0.7299` | `0.9226` / `0.9229` | `0.4510` / `0.6088` | `0.5430` / `0.6862` | `0.390` / `0.435` | `0.556` / `0.688` | `0.0` / `0.0` | `3.77` / `3.18` | `-2.14` / `-4.62` |
| 20 | `raw` / `bn_recal` | True / True | `0.6933` / `0.7244` | `0.7779` / `0.8122` | `0.9339` / `0.9381` | `0.6701` / `0.6960` | `0.7165` / `0.7527` | `0.475` / `0.560` | `0.768` / `0.802` | `0.0` / `0.0` | `3.22` / `3.22` | `-2.45` / `-2.45` |
| 25 | `raw` / `bn_recal` | True / True | `0.7303` / `0.7460` | `0.8031` / `0.8356` | `0.9535` / `0.9582` | `0.7078` / `0.7195` | `0.7527` / `0.7725` | `0.530` / `0.585` | `0.797` / `0.827` | `0.0` / `0.0` | `4.36` / `5.12` | `-2.85` / `-2.56` |
| 30 | `raw` / `bn_recal` | True / True | `0.7184` / `0.7438` | `0.8133` / `0.8199` | `0.9423` / `0.9538` | `0.7266` / `0.7460` | `0.7101` / `0.7415` | `0.565` / `0.600` | `0.801` / `0.817` | `0.0` / `0.0` | `5.12` / `5.16` | `-2.75` / `-2.62` |
| 35 | `raw` / `bn_recal` | True / True | `0.7813` / `0.7851` | `0.8270` / `0.8372` | `0.9654` / `0.9651` | `0.7764` / `0.7782` | `0.7862` / `0.7919` | `0.600` / `0.630` | `0.848` / `0.852` | `0.0` / `0.0` | `5.07` / `5.00` | `-2.44` / `-2.50` |
| 40 | `raw` | True | `0.7897` | `0.8509` | `0.9658` | `0.7850` | `0.7945` | `0.605` | `0.856` | `0.0` | `4.98` | `-2.59` |
| **40** | **`bn_recal`** | **True** | **`0.7898`** | **`0.8488`** | **`0.9657`** | **`0.7854`** | **`0.7942`** | **`0.615`** | **`0.856`** | **`0.0`** | **`5.03`** | **`-2.45`** |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/best_validated.pt) (`324.69 MB`, source: `epoch_040.pt`, variant: **`bn_recal`**).
- **Reload Verification:** Exact match (`0.7898 / 0.8488 / 0.9657`, `eligible=True`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` *(in-distribution)* | `0.9186` | `0.9488` | `0.7854` | `0.7700` | `0.8469` |
| `structure_guided` *(OOD synthetic)* | `0.7790` | `0.9825` | `0.7942` | `0.4600` | `0.8643` |
| **Macro Average (50 / 50)** | **`0.8488`** | **`0.9657`** | **`0.7898`** | **`0.6150`** | **`0.8556`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.485959`** |
| **`pixel_threshold`** | **`0.240322`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.226517 / 0.304987 ± 0.081729 / 0.274571 / 0.485959 / 0.597714 / 0.609879` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | `0.00516` / `0.36893` |
| `clean_logit_diff` (Min / Mean / Max) | `-2.45` / `-1.56` / `+0.78` |
| `clean_exact_zero_frac` / `bottom_to_interior_ratio` | **`0.000000`** / `0.56` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`40.51 ms / image`** (`validation_calibration.json`; `38.02 ms` in selection pass) |

---

## 5. Fair Objective Comparison: Module 1 Exp 1 (`SG`, 50) vs Module 2 Exp 1 (`Random`, 50)

| Metric | Module 1 Exp 1 (`structure_guided`) | Module 2 Exp 1 (`random_v2`) | Difference (`RAND − SG`) |
| --- | ---: | ---: | ---: |
| Selected Checkpoint | Ep `40` `bn_recal` | Ep `40` `bn_recal` | identical |
| Eligible Candidates | `16 / 16` | `16 / 16` | identical |
| **Macro Pixel AP** *(50/50)* | `0.7844` | **`0.7898`** | **`+0.0054`** |
| **Macro Image AUROC** *(50/50)* | **`0.9046`** | `0.8488` | **`-0.0558`** |
| **Macro Pixel AUROC** *(50/50)* | `0.9539` | **`0.9657`** | **`+0.0118`** |
| **Macro Image Recall** (`q=0.95`) | **`0.7500`** | `0.6150` | **`-0.1350`** |
| **Macro Pixel Recall** (`q=0.995`) | **`0.8644`** | `0.8556` | **`-0.0088`** |
| `random_v2` PxAP / ImgAUC / PxAUC | `0.6536 / 0.8522 / 0.9098` | **`0.7854 / 0.9186 / 0.9488`** | `+0.1318 / +0.0664 / +0.0390` |
| `random_v2` Img Rec / Px Rec | `0.6200 / 0.7574` | **`0.7700 / 0.8469`** | `+0.1500 / +0.0895` |
| `structure_guided` PxAP / ImgAUC / PxAUC | **`0.9152 / 0.9570 / 0.9980`** | `0.7942 / 0.7790 / 0.9825` | `-0.1210 / -0.1780 / -0.0155` |
| `structure_guided` Img Rec / Px Rec | **`0.8800 / 0.9715`** | `0.4600 / 0.8643` | **`-0.4200 / -0.1072`** |
| Clean Recon `L2` / `SSIM` | **`0.00505 / 0.36470`** | `0.00516 / 0.36893` | `+0.00011 / +0.00423` |
| Clean Score Mean ± Std | `0.3304 ± 0.0757` | **`0.3050 ± 0.0817`** | `-0.0254 / +0.0060` |
| `image_threshold` / `pixel_threshold` | `0.461971 / 0.253989` | `0.485959 / 0.240322` | `+0.0240 / -0.0137` |
| Discriminative Max BN Var | `5.91` | **`5.03`** | `-0.88` |
| Training Duration (`40` ep) | `13m49s` (`829.36 s`)* | **`10m15s` (`614.75 s`)** | `-214.61 s` |
| Inference Latency (`CUDA`) | `43.59 ms / image` | **`40.51 ms / image`** | `-3.08 ms` |
| Peak Alloc / Resv / `nvidia-smi` VRAM | `3,112.5 / 3,902.0 / 3,993.0 MiB` | `3,112.5 / 3,902.0 / 3,993.0 MiB` | **`0.0 MiB`** |
| Max GPU Temp / Peak System RAM | `63.0 °C / 11.82 GB` | `64.0 °C / 11.82 GB` | `+1.0 °C / 0.0 GB` |

*\*Module 1 Exp 1 experienced one transient `123.9 s` OS stall at Ep 15; steady-state speed was `16.1–19.5 s/ep` vs `14.25–15.62 s/ep` here.*

### Objective Interpretation
- **Classic mirror-symmetric in-distribution effect on Pixel AP:** Random DRAEM beat Structure-Guided on `random_v2` synthetic defects by **`+0.1318`** PxAP (`0.7854` vs `0.6536`), while Structure-Guided beat Random on `structure_guided` synthetic defects by **`+0.1210`** PxAP (`0.9152` vs `0.7942`). On the 50/50 macro average, **`macro_pixel_ap` (`0.7898` vs `0.7844`) and `macro_pixel_auroc` (`0.9657` vs `0.9539`) slightly favored Random**.
- **Image-level divergence on component defects:** Structure-Guided achieved notably higher **macro image AUROC (`0.9046` vs `0.8488`)** and **macro image recall (`0.7500` vs `0.6150`)**, driven primarily by `structure_guided` image recall (`0.8800` vs `0.4600`, **`+42` pp**) on PCB component defects such as `pin_bend` (Random scored `0.4007` < `img_thr 0.4860`).
- **Neither model can be declared superior overall from synthetic validation alone.** Real-world effectiveness depends on which defects occur on actual held-out VisA `pcb1` boards — to be measured **once** after Modules 2 and 3 are frozen.

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/training_curves.png) — smooth monotonic convergence (`Total 0.6568 → 0.3764`, small bumps at Ep 12 & 17, crisp step-down after LR milestone Ep 28), calm val (`vSSIM 0.5762 → 0.3903`, `vFP 0.4441 → 0.1720`), bounded BN variance (`1.20–5.18`), flat VRAM `3,902.0 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/validation_heatmaps.png) (`vmax=0.6302`):
  - `clean_0000` (`0.2449`) and `clean_0078` (`0.2947`) show mild broad cyan halos around the board outline.
  - `random_v2_0000` (thin off-board white scratch on dark foam) scored **`0.2445`** — **even Random DRAEM missed it** at `50` images.
  - `structure_guided_0000` (`transducer_damage`) localized cleanly at **`0.7120`**; `random_v2_0078` (`irregular_poly`) localized strongly at **`0.9793`**.
  - `structure_guided_0078` (`pin_bend`) scored only **`0.4007`** (weak yellow tip response, below `img_thr = 0.485959`).
- **Scientific limitations:**
  1. Synthetic validation (`visa_pcb1_synthetic_val_v1`) favors whichever model matches each half of the benchmark; it does **not** prove real VisA `pcb1` defect accuracy (`manifests/test.csv` untouched).
  2. Both `50`-image models were still improving gently at epoch 40 (`best_ep = 40`). Keeping `epochs=40` preserves strict comparability.
  3. Single seed (`42`) per official experiment; seed variance on `train_50` was previously measured in `DRAEM_V2_CONFIGURATION_CONFIRMATION_REPORT.md` (`~0.035` `pxAP` on `SG`).

---

## 7. Exact Artifact Locations (`results/models/draem_random_v2_fp32_train_50/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/best_validated.pt) (`324.69 MB`, Ep `40`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_50/validation_heatmaps.png)

---

**Stopped after Module 2 V2 Experiment 1 as instructed.** No Module 2 Experiment 2 (`100`), PatchCore, or held-out test evaluation was launched.
