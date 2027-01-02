# Module 1 — V2 Experiment 2 Report: Structure-Guided DRAEM (100 Normal Images, Pure FP32)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-31  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Status:** **COMPLETED (40 / 40 Epochs, 16 / 16 Candidates Eligible)** — All V1, V2 Exp 1, and diagnostic artifacts intact; held-out test dataset (`manifests/test.csv`) **COMPLETELY UNTOUCHED**

---

## Final Verdict

**PASS — CLEAN MONOTONIC SCALING FROM 50 → 100 NORMAL IMAGES**

Official V2 Experiment 2 scaled cleanly and monotonically over V2 Experiment 1 across every primary metric (`macro_pixel_ap: 0.7844 → 0.8417`, `macro_image_auroc: 0.9046 → 0.9247`, `macro_image_recall: 0.750 → 0.855`, `clean_recon_ssim: 0.3647 → 0.3472`, `clean_score_mean: 0.3304 → 0.2854`, `disc_max_bn_var: 5.91 → 4.89`) with **`16 / 16` eligible checkpoints**, **`0` NaN/Inf**, **`0` exact-zero probabilities**, and **`3.8 GiB` flat VRAM**.

---

## 1. Preflight & Methodology Verification

- **Frozen Methodology Reference:** [DRAEM_V2_FROZEN_METHODOLOGY.md](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/DRAEM_V2_FROZEN_METHODOLOGY.md) (`13 / 13` SHA-256 hashes verified, `0` mismatches).
- **Config / Trainer:** `src/training/train_draem_v2.py` | [configs/draem_structure_guided_v2_fp32.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/configs/draem_structure_guided_v2_fp32.yaml)
- **Exact Frozen Settings:** Pure FP32 (`use_amp=false`), original `DRAEM` (`BatchNorm2d`, `base_width=64`), `BS=4`, `grad_accum=2` (eff `BS=8`), `grad_clip_norm=null`, `seed=42` (fresh init, zero weight reuse), `40` epochs, `256×256`, `random_flip_180=true`, `num_workers=0`, `Adam(lr=1e-4)`, `MultiStepLR([28, 36], gamma=0.2)`, `L2=SSIM=Focal=1.0`, `Focal(alpha=0.25, gamma=2.0)`.
- **Dataset Verification:** `manifests/train_100.csv` — `100` normal, `0` anomaly, `0` missing files, `train_50 ⊂ train_100 = True`. `manifests/test.csv` **NOT ACCESSED**.
- **Output Directory:** `results/models/draem_structure_guided_v2_fp32_train_100/` (new & isolated; V2 Exp 1 preserved untouched).

---

## 2. Training Execution & GPU Resource Summary

| Metric | Measured Value |
| --- | --- |
| Total Training Time (40 epochs, incl. per-epoch 100-img val + ckpt) | **`15m25s` (`924.67 s`)** *(total wall w/ selection: `22m15s`)* |
| Cache Init Time | `3.07 s` (`100` train + `100` val) |
| Mean Epoch Time | **`23.12 s`** (`21.8–23.4 s`, remarkably consistent) |
| Optimizer Steps per Epoch | **`13`** (`25` micro-batches, exact sample-weighted final group) |
| Train Loss Progression (`Ep 01 → Ep 40`) | `Total: 0.6247 → 0.3537` (`L2: 0.0248 → 0.0040`, `SSIM: 0.5743 → 0.3485`, `Focal: 0.0255 → 0.0012`) |
| Normal Val Progression (`Ep 01 → Ep 40`) | `vSSIM: 0.5758 → 0.3681`, `vFP: 0.3781 → 0.1384` |
| Discriminative Max BN Variance | `1.80` (Ep 1) → peak `5.83` (Ep 8) → **`4.88`** (Ep 40; **`4.89`** after BN recal) |
| NaN / Inf Occurrences | **`0`** |
| Peak PyTorch VRAM (Alloc / Reserved) | **`3,114.5 MiB` / `3,898.0 MiB`** (`63.5%` of `6,143.5 MiB`, flat across all 40 epochs) |
| Peak `nvidia-smi` Dedicated VRAM | **`3,989.0 MiB` / `6,144 MiB`** (`~2.15 GiB` free headroom, zero WDDM paging) |
| Max GPU Temperature | `64 °C` |
| Peak System RAM Used | `11.62 / 15.23 GB` (stabilized `10.8–11.2 GB`) |

---

## 3. Official 16-Candidate Checkpoint Selection (`visa_pcb1_synthetic_val_v1`)

- **All `16 / 16` candidates (`8 raw + 8 bn_recal`) PASSED every eligibility gate.**
- **`bn_recal` outperformed `raw` on `macro_pixel_ap` at every single periodic epoch (`5..40`).**
- `weights_unchanged_verified: True` (`40` BN layers, `2` passes, `200` training samples, `BS=4`, `offset=10000`, zero val/test access).

| Ep | Variant | Elig | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Exact Zero | Max BN Var |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | `raw` / `bn_recal` | True / True | `0.3217` / `0.4447` | `0.5743` / `0.6707` | `0.8957` / `0.9243` | `0.0` / `0.0` | `4.37` / `4.35` |
| 10 | `raw` / `bn_recal` | True / True | `0.5989` / `0.6888` | `0.7183` / `0.8303` | `0.9363` / `0.9429` | `0.0` / `0.0` | `5.25` / `5.23` |
| 15 | `raw` / `bn_recal` | True / True | `0.7462` / `0.7515` | `0.8908` / `0.8953` | `0.9544` / `0.9592` | `0.0` / `0.0` | `5.24` / `4.97` |
| 20 | `raw` / `bn_recal` | True / True | `0.7851` / `0.7928` | `0.9057` / `0.9060` | `0.9480` / `0.9465` | `0.0` / `0.0` | `4.85` / `4.98` |
| 25 | `raw` / `bn_recal` | True / True | `0.7980` / `0.8144` | `0.9060` / `0.9128` | `0.9456` / `0.9458` | `0.0` / `0.0` | `5.00` / `5.02` |
| 30 | `raw` / `bn_recal` | True / True | `0.8259` / `0.8305` | `0.9179` / `0.9218` | `0.9495` / `0.9500` | `0.0` / `0.0` | `5.36` / `5.35` |
| 35 | `raw` / `bn_recal` | True / True | `0.8274` / `0.8296` | `0.9104` / `0.9091` | `0.9548` / `0.9536` | `0.0` / `0.0` | `4.88` / `4.92` |
| 40 | `raw` | True | `0.8352` | `0.9221` | `0.9526` | `0.0` | `4.88` |
| **40** | **`bn_recal`** | **True** | **`0.8417`** | **`0.9247`** | **`0.9526`** | **`0.0`** | **`4.89`** |

- **Selected Official Checkpoint:** [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/best_validated.pt) (`324.69 MB`, source: `epoch_040.pt`, variant: **`bn_recal`**).

---

## 4. Per-Strategy Synthetic Validation Metrics & Clean Calibration (`best_validated.pt`)

| Strategy | Image AUROC | Pixel AUROC | Pixel AP | Img Recall @ Clean Thr | Px Recall @ Clean Thr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_v2` (100 syn vs 100 clean) | `0.8798` | `0.9058` | `0.7300` | `0.7700` | `0.8058` |
| `structure_guided` (100 syn vs 100 clean) | `0.9696` | `0.9994` | `0.9535` | `0.9400` | `0.9907` |
| **Macro Average (50 / 50)** | **`0.9247`** | **`0.9526`** | **`0.8417`** | **`0.8550`** | **`0.8982`** |

### Clean Normal-Only Validation Calibration (`manifests/val.csv`, `100` normal, zero test access)
| Metric | Value |
| --- | ---: |
| Method | `normal_only_validation_quantile(img_q=0.95, px_q=0.995)` |
| **`image_threshold`** | **`0.418477`** |
| **`pixel_threshold`** | **`0.208187`** |
| Clean Score Min / Mean ± Std / Median / p95 / p99 / Max | `0.1990 / 0.2854 ± 0.0893 / 0.2698 / 0.4185 / 0.6668 / 0.7544` |
| `img_fp_rate_ge` / `img_fp_rate_gt` / `img_eq_thr_count` | `0.0500` / `0.0500` / **`0`** (zero ties!) |
| `px_fp_rate_ge` | `0.0050` |
| Clean Recon `L2` / `SSIM` | **`0.00413` / `0.34720`** |
| `clean_logit_diff` (Min / Mean / Max) | `-2.58` / `-1.84` / `+1.41` |
| `clean_exact_zero_frac` | **`0.000000`** |
| `bottom_to_interior_ratio` | `0.55` (no edge artifact) |
| Mean Inference Latency (`CUDA`, `BS=8`) | **`40.48 ms / image`** *(val.csv)* |

---

## 5. Progression: V1 Exp 2 vs Official V2 Exp 1 (`50`) vs Official V2 Exp 2 (`100`)

| Run | Precision / BS | Selected | Macro Px AP (`r` / `sg`) | Macro Img AUROC | Macro Px AUROC | Img Rec | Px Rec | Clean SSIM | Clean Mean | Max BN Var |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 Exp 2 (`orig best.pt`, `100`) | AMP `BS=8` | Ep `10` *(REJ)* | `0.1737` (`0.007`/`0.341`) | `0.5064` | `0.7628` | `0.070` | `0.192` | `0.5541` | `0.0129` | `6.02` |
| V1 Exp 2 (`best_validated.pt`, `100`) | AMP `BS=8` | Ep `40` | `0.2257` (`0.072`/`0.380`) | `0.6085` | `0.8398` | `0.165` | `0.312` | `0.5568` | `0.5654` | — |
| Official V2 Exp 1 (`50`) | FP32 `BS=4×2` | Ep `40 bn_recal` | `0.7844` (`0.654`/`0.915`) | `0.9046` | `0.9539` | `0.750` | `0.864` | `0.3647` | `0.3304` | `5.91` |
| **Official V2 Exp 2 (`100`)** | **FP32 `BS=4×2`** | **Ep `40 bn_recal`** | **`0.8417` (`0.730`/`0.954`)** | **`0.9247`** | **`0.9526`** | **`0.855`** | **`0.898`** | **`0.3472`** | **`0.2854`** | **`4.89`** |

---

## 6. Visual Inspection & Scientific Limitations

- **Curves:** [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/training_curves.png) — ultra-smooth monotonic convergence across train losses, val SSIM, and val FP prob; BN variance tightly bounded (`4.4–5.8`); VRAM dead flat at `3,898 MiB`.
- **Heatmaps:** [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_heatmaps.png) (`vmax=0.7019`) — `clean_0000` dropped further to cool blue `0.2059` (vs `0.3052` in V2 Exp 1), while `transducer_damage` jumped to `0.8706` (`4.2×` clean!), `irregular_poly` hit `0.9603`, and `pin_bend` hit `0.7145`.
- **Honest limitations:**
  1. Thin isolated background scratch (`random_v2_0000`, white scratch on dark foam outside the PCB) scored `0.2060` vs clean `0.2059` — expected for a structure-guided model that focuses defect priors on the PCB itself.
  2. Synthetic validation (`sg` AP `0.9535` vs `r` `0.7300`) does **not** prove real VisA `pcb1` accuracy (`manifests/test.csv` remains completely untouched until all models are frozen).

---

## 7. Saved Artifacts (`results/models/draem_structure_guided_v2_fp32_train_100/`)

- [best_validated.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/best_validated.pt) (`324.69 MB`, Ep `40`, `bn_recal`)
- [latest.pt](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/latest.pt) + `epoch_005.pt` .. `epoch_040.pt` (raw, untouched)
- [resolved_config.yaml](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/resolved_config.yaml) | [history.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/history.json) | [train_summary.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/train_summary.json)
- [selection_results.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/selection_results.json) | [validation_calibration.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_calibration.json) | [validation_scores.csv](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_scores.csv)
- [training_curves.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/training_curves.png) | [validation_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/models/draem_structure_guided_v2_fp32_train_100/validation_heatmaps.png)

---

**Stopped after official V2 Experiment 2 as instructed.** No `train_200`, `train_full`, Random DRAEM, or PatchCore run was launched, and `manifests/test.csv` remains completely untouched.
