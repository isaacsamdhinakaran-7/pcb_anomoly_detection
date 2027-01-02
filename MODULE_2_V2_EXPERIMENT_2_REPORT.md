# Module 2 — V2 Experiment 2 Report: Random DRAEM (100 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM (VisA `pcb1`, HC-SR04)  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1, Module 1 V2 (`50, 100, 200, 804`), Module 2 Exp 1 (`50`), and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — VALID TRAINING, CHECKPOINT SELECTION, AND CALIBRATION COMPLETED**

*(PASS indicates successful training, valid frozen 16-candidate checkpoint selection, and non-degenerate clean-only calibration — **not** superiority over another model.)*

Random DRAEM V2 (`100` normal training images, pure FP32, `BS=4×2=8`, non-streaming accumulation) completed all `40 / 40` epochs cleanly with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, **`0` calibration threshold ties**, and flat **`3,898.0 MiB`** PyTorch reserved VRAM. The frozen selector chose **`epoch_035.pt` (`bn_recal`)**, achieving `macro_pixel_ap = 0.8238`, `macro_image_auroc = 0.8910`, and `macro_pixel_auroc = 0.9863`.

---

## 1. Frozen Methodology & Dataset Integrity Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (**`13 / 13` SHA-256 hashes verified before and after training, `0` mismatches**).
- **Config / Trainer / Runner:** [configs/draem_random_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_random_v2_fp32.yaml) | `src/training/train_draem_v2.py` | `run_official_v2_exp.py` (**`stream_accum=False`**, matching Module 1 Exp 2).
- **Config Fairness (`28` keys compared vs `draem_structure_guided_v2_fp32.yaml`):** **Exactly `3` intended differences** (`experiment_name`, `synthetic_mode`, `training.output_dir`). Identical architecture (`BatchNorm2d`, `base_width=64`), FP32 (`use_amp=false`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`, `save_every=5`.
- **Dataset Verification:** `dataset/Visa_20220922` — `manifests/train_100.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `manifests/val.csv` (`100` normal, `100` unique, `0` anomalies, `0` missing), `train_50 ⊂ train_100 = True`, `train_100 ∩ val = 0`, identical to Module 1 Exp 2. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_random_v2_fp32_train_100/` (new & isolated).

---

## 2. Training Execution, Stability & Hardware Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (`40` epochs, incl. per-epoch 100-img val + ckpt) | **`15m48s` (`947.78 s`)** |
| Total End-to-End Wall Time (`task-663`, incl. 16-cand selection + BN recal + cal + plots) | **`22m55s`** |
| Cache Init Time | `3.58 s` (`100` train + `100` val) |
| Mean Epoch Time (`train_summary.json` / loop range) | **`23.69 s`** (`21.89–24.30 s`, loop mean `22.86 s`) |
| Optimizer Steps / Micro-batches / Samples per Epoch | **`13` / `25` / `100`** (`non-streaming`, `stream_accum=False`) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.62076 → 0.35697` (`L2: 0.02390 → 0.00413`, `SSIM: 0.57057 → 0.35077`, `Focal: 0.02629 → 0.00208`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vL2: 0.02976 → 0.00447`, `vSSIM: 0.57573 → 0.37015`, `vFP: 0.38125 → 0.13803` |
| Discriminative Max BN Variance | `1.85` (Ep 1) → jump `8.83` (Ep 12) → peak `12.23` (Ep 30) → `11.20` (Ep 40; winner Ep 35 BN recal: **`11.34`**) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,114.5 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, dead flat `3,898.0` across all `40` epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (dead flat across all `40` epochs, zero WDDM paging) |
| GPU Utilization / Temperature Range | `7%–100%` / `57.0–66.0 °C` (peak **`66.0 °C`**) |
| System RAM Used / Process RSS Range | **`11.28–13.24 / 15.23 GB`** / `665.4–2,131.2 MiB` |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **Protocol:** `draem_v2_frozen_16cand_selection_v1` — `8 raw + 8 bn_recal` candidates; selection order: `macro_pixel_ap (desc) → macro_image_auroc (desc) → epoch (asc) → raw > bn_recal`.
- **All `16 / 16` candidates PASSED every eligibility gate.**
- **`weights_unchanged_verified: True`** (`40` BN layers recalibrated per copy, `2` passes, `200` training samples seen, `BS=4`, `base_epoch_offset=10000`, `source_manifest_only=true`, zero val/test access).
- **Notable observations:**
  - `bn_recal` beat `raw` on `macro_pixel_ap` at `6 / 8` epochs (major rescue at Ep 10: `0.6742 → 0.7344`, and Ep 20: `0.7005 → 0.7667`, `+0.0662`).
  - Selection was razor-close at the top: `ep 35 bn_recal` (**`0.8238`**) narrowly edged `ep 35 raw` (`0.8237`) and `ep 40 raw` (`0.8237`) by **`+0.0001`**.

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | `r` Px AP | `sg` Px AP | Img Rec | Px Rec | Exact Zero | Max BN Var | `lMin` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.6195` / `0.6489` | `0.7345` / `0.7611` | `0.9246` / `0.9162` | `0.5661` / `0.5918` | `0.6729` / `0.7061` | `0.455` / `0.440` | `0.687` / `0.738` | `0.0` / `0.0` | `3.77` / `3.48` | `-2.20` / `-2.26` |
| 10 | `raw` / `bn_recal` | True / True | `0.6742` / `0.7344` | `0.7278` / `0.7668` | `0.9355` / `0.9383` | `0.6102` / `0.7103` | `0.7382` / `0.7585` | `0.440` / `0.530` | `0.709` / `0.781` | `0.0` / `0.0` | `3.22` / `3.02` | `-2.22` / `-2.58` |
| 15 | `raw` / `bn_recal` | True / True | `0.7623` / `0.7574` | `0.7925` / `0.7827` | `0.9508` / `0.9506` | `0.7604` / `0.7520` | `0.7642` / `0.7629` | `0.545` / `0.530` | `0.817` / `0.819` | `0.0` / `0.0` | `9.91` / `9.65` | `-2.35` / `-2.43` |
| 20 | `raw` / `bn_recal` | True / True | `0.7005` / `0.7667` | `0.7496` / `0.8149` | `0.9475` / `0.9541` | `0.6713` / `0.7664` | `0.7297` / `0.7670` | `0.475` / `0.580` | `0.752` / `0.814` | `0.0` / `0.0` | `9.21` / `8.97` | `-2.47` / `-2.67` |
| 25 | `raw` / `bn_recal` | True / True | `0.8026` / `0.8122` | `0.8425` / `0.8766` | `0.9754` / `0.9763` | `0.7966` / `0.8010` | `0.8086` / `0.8233` | `0.605` / `0.625` | `0.855` / `0.873` | `0.0` / `0.0` | `8.80` / `8.40` | `-2.58` / `-2.63` |
| 30 | `raw` / `bn_recal` | True / True | `0.8088` / `0.8089` | `0.8764` / `0.8686` | `0.9854` / `0.9852` | `0.8165` / `0.8160` | `0.8010` / `0.8019` | `0.660` / `0.660` | `0.876` / `0.875` | `0.0` / `0.0` | `12.23` / `12.13` | `-2.72` / `-2.76` |
| 35 | `raw` | True | `0.8237` | `0.8876` | `0.9876` | `0.8247` | `0.8228` | `0.680` | `0.896` | `0.0` | `11.38` | `-2.74` |
| **35** | **`bn_recal`** | **True** | **`0.8238`** | **`0.8910`** | **`0.9863`** | **`0.8241`** | **`0.8235`** | **`0.660`** | **`0.896`** | **`0.0`** | **`11.34`** | **`-2.74`** |
| 40 | `raw` / `bn_recal` | True / True | `0.8237` / `0.8235` | `0.8974` / `0.8902` | `0.9850` / `0.9848` | `0.8316` / `0.8321` | `0.8158` / `0.8149` | `0.660` / `0.660` | `0.895` / `0.893` | `0.0` / `0.0` | `11.20` / `11.25` | `-2.73` / `-2.69` |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/best_validated.pt) (`324.69 MB`, source: `epoch_035.pt`, variant: **`bn_recal`**).
- **Reload Verification:** Exact match (`0.8238 / 0.8910 / 0.9863`, `eligible=True`, `nan_inf_count=0`).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` *(in-distribution)* | `0.9422` | `0.9832` | `0.8241` | `0.8300` | `0.8844` |
| `structure_guided` *(OOD synthetic)* | `0.8397` | `0.9894` | `0.8235` | `0.4900` | `0.9074` |
| **Macro Average (50 / 50)** | **`0.8910`** | **`0.9863`** | **`0.8238`** | **`0.6600`** | **`0.8959`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.509324`** |
| **`pixel_threshold`** | **`0.210034`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.195580 / 0.290684 ± 0.092921 / 0.264036 / 0.509324 / 0.639297 / 0.686806` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | `0.00429` / `0.35094` |
| `clean_logit_diff` (Min / Mean / Max) | `-2.74` / `-1.79` / `+1.13` |
| `clean_exact_zero_frac` / `bottom_to_interior_ratio` | **`0.000000`** / `0.57` (no edge artifact) |
| Mean Inference Latency (`CUDA`) | **`40.08 ms / image`** (`validation_calibration.json`; `37.99 ms` in selection pass) |

---

## 5. Objective Comparison: M1 Exp 2 (`SG`, 100) vs M2 Exp 2 (`Random`, 100) & Scaling (`50 → 100`)

| Metric | M1 Exp 2 (`SG 100`) | M2 Exp 2 (`RAND 100`) | `RAND − SG` | M2 Exp 1 (`RAND 50`) | `RAND 100 − 50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected Checkpoint | Ep `40` `bn_recal` | Ep `35` `bn_recal` | `-5 ep` | Ep `40` `bn_recal` | `-5 ep` |
| Eligible Candidates | `16 / 16` | `16 / 16` | `0` | `16 / 16` | `0` |
| **Macro Pixel AP** *(50/50)* | **`0.8417`** | `0.8238` | **`-0.0179`** | `0.7898` | **`+0.0340`** |
| **Macro Image AUROC** *(50/50)* | **`0.9247`** | `0.8910` | **`-0.0337`** | `0.8488` | **`+0.0422`** |
| **Macro Pixel AUROC** *(50/50)* | `0.9526` | **`0.9863`** | **`+0.0337`** | `0.9657` | **`+0.0206`** |
| **Macro Image Recall** (`q=0.95`) | **`0.8550`** | `0.6600` | **`-0.1950`** | `0.6150` | **`+0.0450`** |
| **Macro Pixel Recall** (`q=0.995`) | **`0.8982`** | `0.8959` | `-0.0023` | `0.8556` | **`+0.0403`** |
| `random_v2` PxAP / ImgAUC / PxAUC | `0.7300 / 0.8798 / 0.9058` | **`0.8241 / 0.9422 / 0.9832`** | `+0.0941 / +0.0624 / +0.0774` | `0.7854 / 0.9186 / 0.9488` | `+0.0387 / +0.0236 / +0.0344` |
| `random_v2` Img Rec / Px Rec | `0.7700 / 0.8058` | **`0.8300 / 0.8844`** | `+0.0600 / +0.0786` | `0.7700 / 0.8469` | `+0.0600 / +0.0375` |
| `structure_guided` PxAP / ImgAUC / PxAUC | **`0.9535 / 0.9696 / 0.9994`** | `0.8235 / 0.8397 / 0.9894` | `-0.1300 / -0.1299 / -0.0100` | `0.7942 / 0.7790 / 0.9825` | `+0.0293 / +0.0607 / +0.0069` |
| `structure_guided` Img Rec / Px Rec | **`0.9400 / 0.9907`** | `0.4900 / 0.9074` | **`-0.4500 / -0.0833`** | `0.4600 / 0.8643` | `+0.0300 / +0.0431` |
| Clean Recon `L2` / `SSIM` | **`0.00413 / 0.34720`** | `0.00429 / 0.35094` | `+0.00016 / +0.00374` | `0.00516 / 0.36893` | `-0.00087 / -0.01799` |
| Clean Score Mean ± Std | **`0.2854 ± 0.0893`** | `0.2907 ± 0.0929` | `+0.0053 / +0.0036` | `0.3050 ± 0.0817` | `-0.0143 / +0.0112` |
| `image_threshold` / `pixel_threshold` | `0.418477 / 0.208187` | `0.509324 / 0.210034` | `+0.0908 / +0.0018` | `0.485959 / 0.240322` | `+0.0234 / -0.0303` |
| Discriminative Max BN Var | **`4.89`** | `11.34` | `+6.45` | `5.03` | `+6.31` |
| Training Duration (`40` ep) | **`15m25s` (`924.67 s`)** | `15m48s` (`947.78 s`) | `+23.11 s` | `10m15s` (`614.75 s`) | `+333.03 s` |
| Inference Latency (`CUDA`) | `40.48 ms / image` | **`40.08 ms / image`** | `-0.40 ms` | `40.51 ms / image` | `-0.43 ms` |
| Peak Resv / `nvidia-smi` VRAM | `3,898.0 / 3,989.0 MiB` | `3,898.0 / 3,989.0 MiB` | **`0.0 MiB`** | `3,902.0 / 3,993.0 MiB` | `-4.0 MiB` |
| Max GPU Temp / Peak System RAM | `64.0 °C / 11.62 GB` | `66.0 °C / 13.24 GB` | `+2.0 °C / +1.62 GB` | `64.0 °C / 11.82 GB` | `+2.0 °C / +1.42 GB` |

### Objective Interpretation
- **Clean monotonic scaling for Random V2 (`50 → 100`):** Every single primary, per-strategy, recall, and reconstruction metric improved when doubling from `50` to `100` normal images (`macro_pixel_ap: +0.0340`, `macro_image_auroc: +0.0422`, `macro_pixel_auroc: +0.0206`).
- **Complementary strengths at `100` images:** Structure-Guided V2 (`100`) pulled ahead on **`macro_pixel_ap` (`0.8417` vs `0.8238`)**, **`macro_image_auroc` (`0.9247` vs `0.8910`)**, and **`structure_guided` image recall (`0.9400` vs `0.4900`, `+45` pp)**, while Random V2 (`100`) led decisively on **`macro_pixel_auroc` (`0.9863` vs `0.9526`, `+0.0337`)** and all `random_v2` metrics (`r.pixel_ap: 0.8241` vs `0.7300`).
- **Note on why `sg.img_recall` remained low (`0.4900`) despite `sg.px_recall` reaching `0.9074`:** Random DRAEM detects many pixels inside `structure_guided` defects, yet produces lower peak anomaly scores relative to its higher normal-tail `image_threshold` (`0.509324` vs SG's `0.418477`).

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/training_curves.png) — smooth downward loss (`0.6208 → 0.3570`) and val (`vSSIM 0.5757 → 0.3701`, `vFP 0.3812 → 0.1380`); `disc_max_bn_var` stepped cleanly at Ep 12 (`3.72 → 8.83`, peaking `12.23` at Ep 30) with zero collapse; VRAM dead flat at `3,898.0 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/validation_heatmaps.png) (`vmax=0.6974`):
  - `clean_0000` (`0.2575`) and `clean_0078` (`0.2699`) show faint board-outline halos.
  - `random_v2_0000` (off-board white scratch on dark foam) scored **`0.2541`** — still missed at `100` images.
  - `structure_guided_0000` (`transducer_damage`, **`0.8293`**) and `random_v2_0078` (`irregular_poly`, **`0.9718`**) localized cleanly.
  - `structure_guided_0078` (`pin_bend`) scored **`0.4067`** (weak yellow tip dot, below `img_thr = 0.509324`).
- **Scientific limitations:** Synthetic validation measures synthetic defect distributions only (`visa_pcb1_synthetic_val_v1`); real VisA `pcb1` defect accuracy remains untested until `manifests/test.csv` is evaluated once after Modules 2 and 3 are frozen. Single fixed seed (`42`) per official run.

---

## 7. Exact Artifact Locations (`results/models/draem_random_v2_fp32_train_100/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/best_validated.pt) (`324.69 MB`, Ep `35`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/latest.pt) (`324.69 MB`) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched; `324.69–324.70 MB` each)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_random_v2_fp32_train_100/validation_heatmaps.png)

---

**Stopped after Module 2 V2 Experiment 2 as instructed.** No Module 2 Experiment 3 (`200`), PatchCore, or held-out test evaluation was launched.
