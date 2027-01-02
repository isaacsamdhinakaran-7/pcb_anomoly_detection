# DRAEM Checkpoint-Selection Correction & Root-Cause Report

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-30  
**Scope:** Methodological correction discovered during validation of Module 1 (Experiments 1–3). **No Experiment 4 (`804`), Random DRAEM, or PatchCore training was launched.** **Zero access to `manifests/test.csv`, real anomalous images, or real masks.** All original `best.pt` and `latest.pt` files preserved intact (SHA-256 verified unchanged).

---

## Final Verdict

**PARTIALLY RECOVERED — FURTHER INVESTIGATION REQUIRED**

Retrospective reselection under the frozen synthetic validation benchmark successfully rescued a **non-degenerate, strictly eligible `best_validated.pt` checkpoint for all three completed experiments** (improving Exp 1 `macro_px_AP` by `4.7×`, Exp 2 by `1.3×`, and Exp 3 by `91×` over the original collapsed `best.pt`).  
However, we **cannot** declare the pipeline ready to launch Experiment 4 (`804` images) or Random DRAEM without further investigation/fixes, because:
1. **`6 / 8` periodic checkpoints in Exp 2 (`train_100`) and `7 / 8` in Exp 3 (`train_200`) failed eligibility** (`macro_img_AUROC < 0.55` or underflow/dead response).
2. **Severe `BatchNorm2d` running-stat drift** was confirmed between `train()` and `eval()` modes (causing Exp 3's `logit_diff` to explode to `-1,677.36` in `eval()` vs `-1.34` in `train()`).
3. **Performance degraded from 50 → 100 → 200 images** (`0.4100` → `0.2257` → `0.3559`), and the best checkpoints still show elevated clean-PCB activation (`clean_mean ≈ 0.57–0.65`) and high reconstruction error (`val_recon_ssim ≈ 0.52–0.56`).

---

## 1. Confirmed Root Causes vs Unresolved Hypotheses

### Confirmed Findings (Verified by Code & Tensor Audits)

1. **Normal-only checkpoint selection rewards collapse (`train_draem.py`):**
   - `val_combined = val_l2 + val_ssim + val_normal_fp_prob` is computed exclusively on normal images (`manifests/val.csv`).
   - A collapsed discriminative head outputting exact `0.0` everywhere receives the **lowest possible penalty (`0.0`)** for `val_normal_fp_prob`, so any transient negative logit spike wins `*BEST*`.
2. **Severe `BatchNorm2d` running-stat drift (`train()` vs `eval()` divergence):**
   - On the **exact same Exp 3 `best.pt` (Ep 12) weights and validation batch**:
     - `eval()` mode (uses BN running stats): `logit_diff = [-2,613.87, -56.33]` (mean **`-1,677.36`**), `prob_mean = 0.0`, **`exact_zero_frac = 0.999937`** (`99.994%` FP32 `softmax` underflow!).
     - `train()` mode (uses batch stats): `logit_diff = [-19.00, +1.33]` (mean **`-1.34`**), `prob_mean = 0.237353`, `prob_max = 0.791232`, **`exact_zero_frac = 0.0`**.
   - `discriminative.out_conv` weights and biases remained benign (`bias = [+0.1389, -0.0276]`, `|W|_max = 0.1412`), proving the blow-up originated in upstream `BatchNorm2d` running stats:
     - `discriminative.d4.block.1.running_var`: `3.36` (Ep 5) → `26.69` (Ep 10) → **`50.25` (Ep 12)** → `67.11` (Ep 15) → **`115.05` (Ep 20)**.
     - `discriminative.d3.block.1.running_mean`: `16.63` (Ep 15) → `14.61` (Ep 40).
     - `discriminative.e1.block.1.running_var` minimum shrunk to `0.000462` (Ep 30).
     - By comparison, Exp 1 `best.pt` (`7.04`) and Exp 2 `best.pt` (`6.02`) had `~8×` smaller max BN variance.
3. **Extreme class imbalance remains under `FocalLoss(alpha=0.25, gamma=2.0)`:**
   - Verified `FocalLoss` class assignment is **correct**: anomaly (`target == 1`) weight `= 0.75`, normal (`target == 0`) weight `= 0.25` (`3.0×` FN/FP ratio; `loss_fn = 7.499` vs `loss_fp = 2.500` at logit `±5`).
   - Verified synthetic mask alignment is **exact** across 50 `train_200` samples: `mean_pixel_diff_inside_mask = 0.21824` vs `outside_mask = 0.000065` (**`3,357×`** ratio), `0` empty masks.
   - However, because median synthetic defect area is only **`0.3632%`** (mean `0.8497%`), the effective anomaly-class weighted loss share is only **`~2.51%`** vs **`~97.49%`** background.
4. **Degenerate tie-handling in clean threshold calibration (`evaluate_models.py`):**
   - `_binary_classification_stats` uses `>= threshold`. When all clean scores collapse to `0.0`, `np.quantile(c_scores, 0.95) == 0.0`, making `px_fp_rate_ge = 1.0` (and `syn_px_rec = 1.0`) — silently producing an unusable threshold.
5. **High clean-PCB false-positive floor & slow reconstruction convergence:**
   - Across all eligible checkpoints, `clean_recon_ssim` stayed around **`0.51–0.56`** (even after 40 epochs), and clean normal validation PCBs received `clean_mean = 0.48–0.83` because `predict_anomaly_map()` takes `max()` after `7×7` average pooling — saturating on specular metallic crystal/transducer rims and elevated background noise.

### Unresolved Hypotheses (Require Controlled Ablations)
- **H1:** Replacing `BatchNorm2d` (or lowering BN momentum / running a post-epoch BN recalibration pass) will stabilize epochs 10–40 and prevent `1,000+` negative logit drift.
- **H2:** With only `280–1,000` total optimizer steps (`40` epochs on `50–200` images at `BS=8`), `ReconstructiveSubNetwork` (`SSIM ≈ 0.52–0.56`) is under-trained; the original DRAEM paper trains significantly longer (`~700` epochs on MVTec) and/or uses external texture augmentation (DTD).
- **H3:** AMP FP16 early gradient spikes (9–16 skipped steps in early epochs) may contribute slightly to initial BN stat perturbation, though `nan_inf_count == 0` throughout training.

---

## 2. Shared Synthetic Validation Benchmark & Frozen Protocol

- **Benchmark:** `results/diagnostics/checkpoint_selection/synthetic_val_benchmark/` (`visa_pcb1_synthetic_val_v1`)
  - Built strictly from **`manifests/val.csv`** (`100` normal images, `is_anomaly == 0` asserted, **`held_out_test_accessed: false`**).
  - Composition: **`100` clean normal + `100` `random_v2` + `100` `structure_guided` = `300` images** (paired on identical base PCBs; `77 top / 23 bottom`; `0` resamples needed for non-empty masks).
  - Seed: `20261230` | Resolution: `256×256` (`work_size = 512×384`).
  - Defect area (% of image): `random_v2` median `0.4585%` (range `0.076%–2.647%`); `structure_guided` median `0.3136%` (range `0.087%–5.739%`).
  - Checksums saved in [checksums.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/synthetic_val_benchmark/checksums.json) (`manifest_sha256 = df9702180b82ed5f1fa318e6fc98d91ba7c942053c01d3f540151cf8310864b3`).
- **Frozen Protocol (saved BEFORE scoring any checkpoint):** [FROZEN_SELECTION_PROTOCOL.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/FROZEN_SELECTION_PROTOCOL.json)
  - Common periodic candidates: `epoch_005, 010, 015, 020, 025, 030, 035, 040` (`best.pt` evaluated separately as diagnostic-only).
  - **Eligibility gates (all required):** finite outputs; `clean_score_std > 1e-4`; `clean_map_pixel_std > 1e-4`; `clean_exact_zero_prob_frac < 0.90`; `syn_map_max_median > 1e-3`; valid clean calibration (`img_thr > 0`, `px_thr > 0`, `p95 > p0`, `eq_thr_frac <= 0.20`); `macro_img_auroc >= 0.55`; `macro_px_auroc >= 0.55`.
  - **Primary metric:** `macro_pixel_ap = 0.5 * (pixel_ap_random_v2 + pixel_ap_structure_guided)`.
  - **Tie-breakers:** `macro_image_auroc` (higher) → earliest `epoch`.

---

## 3. Checkpoint-by-Checkpoint Diagnostic Results

### Experiment 1 — `draem_structure_guided_train_50` (`7 / 8` Eligible)

| Checkpoint | Ep | Macro Px AP | Macro Img AUROC | `random_v2` Px AP | `sg` Px AP | Clean Mean | Exact Zero | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `epoch_005.pt` | 5 | `0.1874` | `0.5182` | `0.0144` | `0.3603` | `0.5129` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_010.pt` | 10 | `0.3781` | `0.5895` | `0.1150` | `0.6413` | `0.5200` | `0.0000` | ELIGIBLE |
| **`epoch_015.pt`** | **15** | **`0.4100`** | **`0.6332`** | **`0.1280`** | **`0.6920`** | `0.6101` | `0.0000` | **SELECTED (`best_validated.pt`)** |
| `epoch_020.pt` | 20 | `0.3244` | `0.5869` | `0.0916` | `0.5572` | `0.5756` | `0.0000` | ELIGIBLE |
| `epoch_025.pt` *(orig `best.pt`)* | 25 | `0.0878` | `0.5536` | `0.0229` | `0.1527` | `0.4833` | `0.0000` | ELIGIBLE |
| `epoch_030.pt` | 30 | `0.2672` | `0.5890` | `0.0334` | `0.5010` | `0.7537` | `0.0000` | ELIGIBLE |
| `epoch_035.pt` | 35 | `0.0883` | `0.5503` | `0.0201` | `0.1565` | `0.8326` | `0.0000` | ELIGIBLE |
| `epoch_040.pt` | 40 | `0.3391` | `0.5891` | `0.0684` | `0.6097` | `0.7267` | `0.0000` | ELIGIBLE |

### Experiment 2 — `draem_structure_guided_train_100` (`2 / 8` Eligible)

| Checkpoint | Ep | Macro Px AP | Macro Img AUROC | `random_v2` Px AP | `sg` Px AP | Clean Mean | Exact Zero | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `epoch_005.pt` | 5 | `0.2386` | `0.5324` | `0.0274` | `0.4498` | `0.9343` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_010.pt` *(orig `best.pt`)* | 10 | `0.1737` | `0.5064` | `0.0067` | `0.3407` | `0.0129` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_015.pt` | 15 | `0.0188` | `0.5375` | `0.0210` | `0.0166` | `0.2209` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_020.pt` | 20 | `0.1559` | `0.5181` | `0.0054` | `0.3063` | `0.0015` | **`0.5449`** | REJECT (`const_maps; img_auroc`) |
| `epoch_025.pt` | 25 | `0.0388` | `0.5000` | `0.0143` | `0.0634` | `0.7286` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_030.pt` | 30 | `0.0287` | `0.5595` | `0.0270` | `0.0304` | `0.6561` | `0.0000` | ELIGIBLE |
| `epoch_035.pt` | 35 | `0.0112` | `0.5003` | `0.0082` | `0.0142` | `0.6352` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| **`epoch_040.pt`** | **40** | **`0.2257`** | **`0.6085`** | **`0.0719`** | **`0.3795`** | `0.5654` | `0.0000` | **SELECTED (`best_validated.pt`)** |

### Experiment 3 — `draem_structure_guided_train_200` (`1 / 8` Eligible)

| Checkpoint | Ep | Macro Px AP | Macro Img AUROC | `random_v2` Px AP | `sg` Px AP | Clean Mean | Exact Zero | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`epoch_005.pt`** | **5** | **`0.3559`** | **`0.5999`** | **`0.1033`** | **`0.6085`** | `0.6529` | `0.0000` | **SELECTED (`best_validated.pt`)** |
| `epoch_010.pt` | 10 | `0.0249` | `0.5340` | `0.0235` | `0.0264` | `0.0592` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_015.pt` | 15 | `0.0617` | `0.5242` | `0.0058` | `0.1176` | `0.5253` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_020.pt` | 20 | `0.0058` | `0.4970` | `0.0072` | `0.0044` | `0.3488` | `0.0000` | REJECT (`img & px auroc`) |
| `epoch_025.pt` | 25 | `0.0066` | `0.5343` | `0.0084` | `0.0049` | `0.4035` | `0.0000` | REJECT (`img & px auroc`) |
| `epoch_030.pt` | 30 | `0.0185` | `0.5327` | `0.0167` | `0.0202` | `0.4369` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_035.pt` | 35 | `0.0592` | `0.5179` | `0.0154` | `0.1031` | `0.4341` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `epoch_040.pt` | 40 | `0.0656` | `0.5322` | `0.0147` | `0.1165` | `0.4308` | `0.0000` | REJECT (`img_auroc < 0.55`) |
| `best.pt` *(orig, diag)* | 12 | **`0.0039`** | **`0.4980`** | `0.0038` | `0.0039` | **`0.0000`** | **`0.9999`** | **REJECT (7 gates failed!)** |

---

## 4. Original `best.pt` vs Reselected `best_validated.pt` Comparison

| Experiment | Checkpoint | Ep | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Img Rec (`r`/`sg`) | Px Rec (`r`/`sg`) | `img_thr` | `px_thr` | Bottom/Int Ratio | Recon SSIM |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Exp 1 (`50`) | ORIG `best.pt` | 25 | `0.0878` | `0.5536` | `0.7965` | `0.13 / 0.13` | `0.067 / 0.178` | `0.5445` | `0.3662` | `0.00` | `0.5102` |
| **Exp 1 (`50`)** | **NEW `best_validated.pt`** | **15** | **`0.4100`** | **`0.6332`** | **`0.9020`** | **`0.20 / 0.31`** | **`0.206 / 0.716`** | `0.6856` | `0.5262` | `0.53` | `0.5173` |
| Exp 2 (`100`) | ORIG `best.pt` | 10 | `0.1737` | `0.5064` | `0.7628` | `0.05 / 0.09` | `0.027 / 0.356` | `0.0190` | `0.0103` | **`5.44`** | `0.5541` |
| **Exp 2 (`100`)** | **NEW `best_validated.pt`** | **40** | **`0.2257`** | **`0.6085`** | **`0.8398`** | **`0.13 / 0.20`** | **`0.157 / 0.467`** | `0.5882` | `0.5334` | **`0.36`** | `0.5568` |
| Exp 3 (`200`) | ORIG `best.pt` | 12 | `0.0039` | `0.4980` | `0.4995` | `0.05 / 0.05` | `1.000 / 1.000`* | **`0.0000`** | **`0.0000`** | `0.00` | `0.5606` |
| **Exp 3 (`200`)** | **NEW `best_validated.pt`** | **5** | **`0.3559`** | **`0.5999`** | **`0.8710`** | **`0.12 / 0.19`** | **`0.183 / 0.631`** | `0.7674` | `0.5558` | `0.54` | `0.5569` |

*\*Artifact of `>= 0.0` degenerate tie on collapsed Exp 3 `best.pt`.*

- **Preservation Verified (SHA-256 unchanged):**
  - `draem_structure_guided_train_50`: `best.pt` unchanged (`True`), `latest.pt` unchanged (`True`), `best_validated.pt` saved (`True`).
  - `draem_structure_guided_train_100`: `best.pt` unchanged (`True`), `latest.pt` unchanged (`True`), `best_validated.pt` saved (`True`).
  - `draem_structure_guided_train_200`: `best.pt` unchanged (`True`), `latest.pt` unchanged (`True`), `best_validated.pt` saved (`True`).
- **Heatmaps generated & inspected:**
  - Exp 1: [best_validated_synthetic_val_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/draem_structure_guided_train_50/best_validated_synthetic_val_heatmaps.png)
  - Exp 2: [best_validated_synthetic_val_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/draem_structure_guided_train_100/best_validated_synthetic_val_heatmaps.png)
  - Exp 3: [original_best_synthetic_val_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/draem_structure_guided_train_200/original_best_synthetic_val_heatmaps.png) vs [best_validated_synthetic_val_heatmaps.png](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/diagnostics/checkpoint_selection/draem_structure_guided_train_200/best_validated_synthetic_val_heatmaps.png)
  - Visual check: All three `best_validated.pt` models clearly localize synthetic defects (e.g. `irregular_poly` spikes to `0.72–0.88`, `transducer_damage` lights up clearly in Exp 3 Ep 5 at `0.6512`), and the `5.44×` bottom-edge artifact in Exp 2's original `best.pt` is gone (`0.36×`). However, clean-background foam remains tinted cyan (`~0.20–0.25`) and normal crystal/transducers remain orange-red (`~0.57–0.65`), explaining the modest image-level AUROC (`0.60–0.63`).

---

## 5. Scientific Limitations of Synthetic Validation

1. **In-distribution bias:** `structure_guided` validation AP (`0.38–0.69`) is `5×–6×` higher than `random_v2` AP (`0.07–0.13`) because the model was trained on `structure_guided` defects AND those defects fall on high-contrast PCB components rather than uniform foam. Macro-averaging 50/50 mitigates this partially, **not completely**.
2. **Synthetic ≠ Real defects:** High synthetic pixel AP does not guarantee real VisA `pcb1` defect recall (`melt`, `missing`, `bent`, `scratch`). Real performance must only be measured once on the frozen held-out test set after methodology is finalized.
3. **Checkpoint-selection ceiling:** In Exp 3 only `1 / 8` checkpoints passed eligibility, and it was **Epoch 5** — early enough that `BatchNorm2d` had not yet drifted. Selecting Epoch 5 out of 40 is a rescue, not a healthy training curve.

---

## 6. Recommended Path Forward (Retraining Impact Analysis)

**Do NOT change `src/models/draem.py` or `FocalLoss` silently.** Before launching Exp 4 (`804`), Random DRAEM (`50/100/200/804`), or PatchCore, choose one clean path:

- **Option A — Keep training unchanged, switch ONLY checkpoint selection to `src/evaluation/select_checkpoint.py`:**
  - *Pros:* Zero retraining of Exp 1–3 required.
  - *Cons:* Very high risk that `804`-image and Random DRAEM runs also suffer `BatchNorm2d` drift (`6–7/8` checkpoints failing eligibility) and poor image-level separation (`~0.60`).
- **Option B (RECOMMENDED) — Fix stability once & retrain DRAEM runs consistently (keeping PatchCore untouched):**
  1. Stabilize `DiscriminativeSubNetwork` normalization (e.g., recalibrate `BatchNorm2d` running stats on training set before validation/saving **or** lower BN momentum / replace BN in discriminative head with `GroupNorm`, plus gradient clipping `max_norm=1.0`).
  2. Address `SSIM` recon plateau (`~0.52–0.57`) and class imbalance (test 1 quick controlled diagnostic on `train_50` only: e.g. `100` epochs or higher `alpha`/Dice+Focal term on validation **without touching test**).
  3. Keep `src/evaluation/select_checkpoint.py` + `visa_pcb1_synthetic_val_v1` as the frozen checkpoint selector for ALL DRAEM experiments (`SG 50/100/200/804` and `Random 50/100/200/804`).
  - *Retraining required for fair comparison:* Yes — all DRAEM experiments (`SG 50/100/200/804` + `Random 50/100/200/804`, ~`2–3 hours` total on RTX 3050). PatchCore is completely independent and unaffected.

---

## 7. Exact Modified / Added Files

- **Added (reusable selector, zero changes to model/loss/splits):** [src/evaluation/select_checkpoint.py](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/src/evaluation/select_checkpoint.py)
- **Added (diagnostics & frozen benchmark):** `results/diagnostics/checkpoint_selection/` (`FROZEN_SELECTION_PROTOCOL.json`, `original_checkpoint_hashes.json`, `phase2_root_cause.json`, `retrospective_summary.json`, `synthetic_val_benchmark/`, and per-experiment `selection_results.json` + heatmap PNGs)
- **Added (new checkpoints, originals untouched):** `best_validated.pt` inside `draem_structure_guided_train_{50,100,200}/`
- **Untouched:** `src/models/draem.py`, `src/models/draem_dataset.py`, `src/training/train_draem.py`, `configs/*.yaml`, `manifests/*.csv`, all original `best.pt` and `latest.pt` files, and `manifests/test.csv`.

---

**Stopped as instructed.** Awaiting your decision between Option A and Option B before launching any further training.
