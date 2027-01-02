# DRAEM V2 Frozen Official Methodology

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Frozen Date:** 2026-12-31  
**Applies To:** All 8 official DRAEM V2 runs — Structure-Guided (`50, 100, 200, 804`) and Random (`50, 100, 200, 804`).  
**Held-Out Test Dataset (`manifests/test.csv`):** Remains completely isolated until all models are trained, selected, and frozen.

---

## 1. Frozen Training Configuration (Approved `C1` FP32 Policy)

| Parameter | Frozen Value |
| --- | --- |
| Trainer | `src/training/train_draem_v2.py` (`draem_v2_fp32`) |
| Architecture | Original `DRAEM` (`ReconstructiveSubNetwork` + `DiscriminativeSubNetwork`, `BatchNorm2d`, `base_width_recon=64`, `base_width_disc=64`, `28.35M` params) |
| Configs | `configs/draem_structure_guided_v2_fp32.yaml` / `configs/draem_random_v2_fp32.yaml` *(intended sole difference: `synthetic_mode`)* |
| Precision | **Pure FP32** (`use_amp: false`, no `GradScaler`) |
| FP32 / TF32 Flags | `cuda_matmul_allow_tf32=False`, `cudnn_allow_tf32=True`, `float32_matmul_precision="highest"`, `cudnn_deterministic=False`, `cudnn_benchmark=False` |
| Physical Batch Size / Grad Accum | `batch_size=4`, `grad_accum_steps=2` (exact sample-weighted accumulation, incl. incomplete final group) |
| Effective Batch Size | **`8`** |
| Gradient Clipping | **Disabled** (`grad_clip_norm: null`) |
| Epochs / Resolution | `40` epochs / `256 × 256` RGB |
| Orientation Augmentation | `random_flip_180: true` |
| DataLoader Workers | `0` (Windows spawn-safe; worker-independent RNG) |
| Optimizer / Scheduler | `Adam(lr=1e-4)`, `MultiStepLR(milestones=[28, 36], gamma=0.2)` |
| Loss Weights / Focal Params | `L2=1.0`, `SSIM=1.0`, `Focal=1.0`, `focal_alpha=0.25`, `focal_gamma=2.0` |
| Seed | `42` (fresh initialization for every run; zero weight reuse) |
| Periodic Checkpoints | Every `5` epochs (`epoch_005.pt` .. `epoch_040.pt`) + `latest.pt` (raw, untouched) |

---

## 2. Frozen BatchNorm Recalibration & 16-Candidate Selection Policy

Frozen **before** launching any official V2 training run and applied identically to all 8 DRAEM V2 runs:

1. **Frozen Synthetic Validation Benchmark:** `results/diagnostics/checkpoint_selection/synthetic_val_benchmark/` (`visa_pcb1_synthetic_val_v1`: `100` clean + `100` `random_v2` + `100` `structure_guided`, built strictly from `manifests/val.csv`).
2. **Candidate Space (`16` candidates per run):**
   - `8` **raw** periodic checkpoints: `epoch_005.pt, epoch_010.pt, ..., epoch_040.pt` (`variant="raw"`).
   - `8` **training-only BN-recalibrated copies**: exact same checkpoints evaluated on a **deep copy** after `recalibrate_bn_training_only(passes=2, base_epoch_offset=10000, batch_size=4, shuffle=False)` using **exact cumulative moving average (`momentum=None`)** strictly over that run's own `train_manifest`. Learnable parameters (`weight`, `bias`) are verified byte-identical (`torch.equal`). Zero validation or test images touch BN statistics. Raw checkpoints on disk are never mutated.
3. **Unchanged Eligibility Gates (`FROZEN_SELECTION_PROTOCOL.json`):**
   - Finite outputs (`0` NaN/Inf in recon loss, anomaly maps, image scores, logits).
   - `clean_score_std > 1e-4` AND `clean_map_pixel_std > 1e-4`.
   - `clean_exact_zero_prob_frac < 0.90` AND `syn_map_max_median > 1e-3`.
   - Valid clean threshold calibration: `image_threshold > 0`, `pixel_threshold > 0`, `clean_score_p95 > clean_score_p0`, `clean_eq_img_thr_frac <= 0.20`.
   - Above-chance discrimination: `macro_image_auroc >= 0.55` AND `macro_pixel_auroc >= 0.55`.
4. **Primary Metric & Deterministic Tie-Breakers (in exact order):**
   1. `macro_pixel_ap` = `0.5 * (pixel_ap_random_v2 + pixel_ap_structure_guided)` *(higher wins)*
   2. `macro_image_auroc` = `0.5 * (image_auroc_random_v2 + image_auroc_structure_guided)` *(higher wins)*
   3. `epoch` *(lower / earlier epoch wins)*
   4. `variant` (**`raw` preferred over `bn_recal`**)
5. **Saved Official Checkpoint:** Saved separately as `best_validated.pt` with embedded `selection_protocol`, `selection_source_checkpoint`, `selection_variant`, and `selection_metrics`.
6. **Validation-Only Threshold Calibration:** `image_threshold` at clean `val.csv` `q=0.95`, `pixel_threshold` at clean `val.csv` `q=0.995` (`>=` operator, ties explicitly counted, degenerate calibration rejected).

---

## 3. Exact SHA-256 Integrity Checksums

| File | SHA-256 |
| --- | --- |
| `src/training/train_draem_v2.py` | `3d335f16329aa53c52508fb5bb443381eebd7227c7779b79dbf9d3ba0c349104` |
| `src/models/draem.py` | `4f3371ce671c919a0f6a90dc3d67b94d050a647f3c6ef31e1160e9d13178b958` |
| `src/models/draem_dataset.py` | `bea3ad0b5931855c2c995606dd7363390361329fda6f041af47c7e3040b607ce` |
| `src/evaluation/select_checkpoint.py` | `cd3ac20d9d48dc8844b672468d98c03427f0e6220de6c7b4dd8d7a35130879c0` |
| `configs/draem_structure_guided_v2_fp32.yaml` | `4bbd170c6e452e4b9fb58d9b77386d9f84da952b2d36ec394cfe79af7494ae61` |
| `configs/draem_random_v2_fp32.yaml` | `f4c0cc6ce9abb7726f56eabea3246f3dc6bc629197394ffdd9f67e37606bb7f6` |
| `manifests/train_50.csv` | `0f12a5cfb1344fdba05d5d90d9934e19bcaf0fe56cacb6a4c328604aaaef2f7b` |
| `manifests/train_100.csv` | `e54b83717456881b01f6a3aa5c234351e4647ca738b9848d308b2a704816cdfd` |
| `manifests/train_200.csv` | `59859c25ae4f61759f1d558a668f9534b3578bd470d1eeb4d750d39bdc35dfdd` |
| `manifests/train_full.csv` | `3d34b119d595d73fd5d7ce147ac6072210933ae3971309d7abbb5ebe3460085e` |
| `manifests/val.csv` | `6c8286ab015410f031b89107565810767dfba3a6e5107b78dc964995bdb2402b` |
| `results/diagnostics/checkpoint_selection/synthetic_val_benchmark/manifest.csv` | `df9702180b82ed5f1fa318e6fc98d91ba7c942053c01d3f540151cf8310864b3` |
| `results/diagnostics/checkpoint_selection/FROZEN_SELECTION_PROTOCOL.json` | `91741c09402ff243cd852a638dac5408607c11a54bdf48b88dcaccfdcfa07ae4` |

*(Note: `C1` diagnostic metadata matched the frozen config identically, but V2 Experiment 1 is executed as a fresh official run into `results/models/draem_structure_guided_v2_fp32_train_50/` to maintain strict separation between diagnostic and official artifacts and record full per-epoch validation/GPU/RAM telemetry. `C1` remains preserved separately for reproducibility comparison.)*
