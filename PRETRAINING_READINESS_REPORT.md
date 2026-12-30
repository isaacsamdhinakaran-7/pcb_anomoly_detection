# Pre-Training Readiness Report — PCB Anomaly Detection (DRAEM & PatchCore)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-29  
**Pre-training scope:** Code fixes, safety guards, evaluation methodology corrections, orientation investigation, Colab notebook hardening, and local unit verification. No GPU training was executed, and no experimental results were fabricated.

---

## Final Verdict

**READY WITH MINOR LIMITATIONS**

All identified pre-training bugs, resume hazards, AMP numerical-stability risks, and test-leakage threshold issues are fixed and verified via local unit tests (`ALL_PRETRAINING_UNIT_TESTS_PASSED`, `COMPILE_EXIT=0`). The sole remaining limitation before full training is that **`torch`, `torchvision`, and `pyyaml` are not installed in local `.venv`**, so the first live PyTorch forward/backward pass will run on Google Colab T4 GPU (recommended: run a 1-epoch smoke test before 40-epoch runs).

---

## 1. Modified Files & Exact Corrections

| File | Changes Made | Why |
| --- | --- | --- |
| `src/training/train_draem.py` | Updated `best_val_loss` **before** saving `latest.pt`, `best.pt`, and `epoch_XXX.pt`; added `scaler_state_dict` save/restore; added full checkpoint `metadata` block (including SHA-256 hashes of train/val manifests); added strict `validate_resume_compatibility()`; persisted actual `--train-manifest` in `resolved_config.yaml`; added `--output-dir` CLI override; computed L2/val loss in FP32. | Fixes stale `best_val_loss` in `latest.pt`, guarantees clean AMP resume, prevents silently resuming across different manifests/seeds/configs. |
| `src/models/draem.py` | Computed `SSIMLoss` and `FocalLoss` in FP32 (`.float()`). | Prevents CUDA AMP FP16 NaN/underflow on tiny (`0.2%` median) PCB defects. |
| `src/models/draem_dataset.py` | Raised `cache_structures` threshold from `400` to `1000`. | Caches PCB structures once even on `train_full.csv` (804 images) for faster Colab epochs. |
| `src/models/patchcore.py` | Added CPU fallback for greedy coreset when `full_count > 300_000` (with `torch.cuda.empty_cache()`); stored `metadata` in `memory_bank.pt`; validated `backbone_name` and `layers` on `load_bank()`. | Prevents T4 VRAM OOM on `train_full.csv` and blocks loading incompatible memory banks. |
| `src/training/run_patchcore.py` | Added `--output-dir` override, `resolved_config.yaml` with actual manifest, and SHA-256 `metadata` saved into `memory_bank.pt`. | Ensures reproducible, manifest-isolated PatchCore experiments. |
| `src/evaluation/evaluate_models.py` | Removed test-set threshold fitting; added `calibrate_thresholds_from_validation()` (uses normal-only quantiles `img_q=0.95, px_q=0.995` for `manifests/val.csv`, or optimal F1 if a labeled val manifest is supplied); strictly separated `validation_calibration` and `test_evaluation` JSON blocks; enforced `(mask > 0)` binarization; added image & pixel **Confusion Matrices** (`{tn, fp, fn, tp}` + PNG plot); added **`compute_aupro()` (`AUPRO@0.30`)** via `scipy.ndimage.label`; added checkpoint `model_type` check & manifest-tagged output filenames. | Eliminates test-set leakage from threshold selection, handles VisA instance-ID masks `[0..4]`, adds standard MVTec/VisA localization metrics. |
| `src/synthetic/generate_dataset.py` | Added `--sample-strategy {sequential,shuffled,balanced_orientation}` while keeping `sequential` as default (preserving byte-exact reproducibility of existing batches). | Enables reproducible 50/50 `pins_top` / `pins_bottom` sampling without altering original dataset files or existing generated outputs. |
| `notebooks/01_DRAEM_Random_Colab.ipynb` | Manifest-isolated `OUTPUT_DIR = results/models/{EXP_NAME}_{MANIFEST_STEM}`, passes `--output-dir`, `--val-manifest`, `--test-manifest`, prints separated val/test JSON, displays confusion matrix & heatmaps. | Prevents accidental cross-manifest resume on Colab. |
| `notebooks/02_DRAEM_Structure_Guided_Colab.ipynb` | Same isolation, validation separation, and reporting upgrades for Experiment B. | Exact fair comparison with Experiment A. |
| `notebooks/03_PatchCore_Baseline_Colab.ipynb` | Manifest-isolated `OUTPUT_DIR`, passes `--output-dir`, `--val-manifest`, `--test-manifest`, displays confusion matrix & heatmaps. | Keeps PatchCore baselines separated per data budget. |
| `notebooks/04_Compare_Results_Colab.ipynb` | Updated to read new `test_evaluation` / `validation_calibration` schema, display `AUPRO@0.30`, `Px Dice`, val threshold, latency, and model size. | Matches upgraded evaluator output. |

*(Preserved untouched: all files under `dataset/VisA/pcb1/`, `manifests/`, `configs/`, `synthetic_defects/random_v2/`, `synthetic_defects/structure_guided/`, `results/audit/`, and existing root inspection scripts.)*

---

## 2. Task 4 Finding — Why the 40-Sample Structure-Guided Batch Was All `pins_top`

Measured directly across normal manifests (zero anomaly data touched):

| Manifest | Total Orientation Split | First 40 Alphabetical Rows |
| --- | --- | --- |
| `manifests/train_50.csv` | `top=40, bottom=10` | `top=30, bottom=10` |
| `manifests/train_100.csv` | `top=77, bottom=23` | **`top=40, bottom=0`** |
| `manifests/train_200.csv` | `top=154, bottom=46` | **`top=40, bottom=0`** |

- **Root cause:** VisA `pcb1` normal images are ordered with `pins_top` first (`0000..~0789`) and `pins_bottom` last (`~0790..1003`). `create_splits.py` sorts manifests alphabetically, and `generate_dataset.py` previously used sequential indexing (`i % n`), so the first 40 rows of `train_100.csv` happened to all be `pins_top`.
- **Not an ROI detector bug:** The detector correctly identified all `23` `pins_bottom` images in `train_100.csv` and achieved `95%` 4-pin / `100%` 2-transducer / `99%` crystal detection across 200 sampled images spanning both orientations.
- **Fix added & verified:** `--sample-strategy balanced_orientation` interleaves `pins_top` and `pins_bottom` reproducibly (unit test returned exact **`8 top / 8 bottom`** on 16 samples from `train_100.csv` with identical indices on repeat runs).
- **Training note:** During DRAEM training, `random_flip_180: true` rotates 50% of training pairs by 180°, so both orientations are always balanced automatically.

---

## 3. Model & Config Review (Task 5)

| Check | Random DRAEM (`draem_random.yaml`) | Structure-Guided DRAEM (`draem_structure_guided.yaml`) | PatchCore (`patchcore.yaml`) |
| --- | --- | --- | --- |
| Tensor shape consistency | `[B,3,256,256]` → recon `[B,3,256,256]` + `cat([recon,x])` `[B,6,256,256]` → logits `[B,2,256,256]` | Identical | `wide_resnet50_2` `layer2+layer3` → `[B,1536,32,32]` → upsampled `[B,256,256]` |
| Loss / scoring precision | L2 + SSIM + Focal computed in FP32 (AMP-safe) | Identical | L2 kNN + Gaussian filter (`sigma=4.0`) |
| Normal-only training enforced | Yes (`DRAEMTrainDataset` raises on `is_anomaly > 0`) | Yes | Yes (`forbid_anomalies=True`) |
| Independent configs & outputs | `results/models/draem_random_<manifest>/` | `results/models/draem_structure_guided_<manifest>/` | `results/models/patchcore_baseline_<manifest>/` |
| Orientation bias mitigation | `random_flip_180: true` | `random_flip_180: true` | `augment_bank_with_180: true` |
| Mask alignment & binarization | `INTER_NEAREST` + `(mask > 0)` | `INTER_NEAREST` + `(mask > 0)` | Eval uses `(mask > 0)` |
| Checkpoint metadata & guard | Full config + SHA-256 manifest hashes, strict resume guard | Identical | Full config + SHA-256 + backbone/layers check |

---

## 4. Verification Results Executed Locally

1. **Python syntax compilation:** `.\.venv\Scripts\python.exe -m compileall -q src` → **`COMPILE_EXIT=0`** (0 syntax errors).
2. **Checkpoint metadata & resume safety (`TEST 1`):**
   - Matching metadata passes validation.
   - Changing `train_manifest` (`train_100.csv` → `train_50.csv`) raises `ValueError` citing `train_manifest` & `train_manifest_sha256`.
   - Changing `synthetic_mode` raises `ValueError`.
   - Legacy checkpoint missing `metadata` raises `ValueError`.
   - Verified `best_val_loss = val_metric` strictly precedes `save_checkpoint(out_dir / "latest.pt", ...)`.
3. **Evaluator threshold separation, `mask > 0`, Confusion Matrix & AUPRO (`TEST 2` & `TEST 3`):**
   - Normal-only validation calibration uses empirical quantiles (`img_q=0.95`, `px_q=0.995`) with `num_val_anomaly == 0`.
   - Labeled validation path uses validation-only max-F1.
   - VisA-style instance-ID masks (`[0, 2, 4]`) correctly binarize with `mask > 0`.
   - Perfect maps yield `image_auroc=1.0`, `pixel_auroc=1.0`, `pixel_aupro_30=1.0`, `iou=1.0`, `dice=1.0`, `CM={'tn': 2, 'fp': 0, 'fn': 0, 'tp': 2}`.
   - Inverted maps yield `pixel_aupro_30=0.0`.
4. **Balanced orientation sampler (`TEST 4`):** Exact `8 top / 8 bottom` split on `train_100.csv`, byte-deterministic across repeated runs with seed `42`.
5. **Colab notebook JSON & isolation (`TEST 5`):** All 4 notebooks (`01`: 13 cells, `02`: 13 cells, `03`: 13 cells, `04`: 4 cells) valid `nbformat 4.5` with manifest-isolated `OUTPUT_DIR`, `--val-manifest`, and `AUPRO@0.30` comparison.
6. **Preservation check (`TEST 6`):** Existing `40` `random_v2` images, `40` `structure_guided` images, and all `7` manifest CSVs remain intact.

---

## 5. Remaining Limitations Before Final Results

1. **No local PyTorch runtime check:** `torch`, `torchvision`, and `pyyaml` are absent from local `.venv`. First execution of `train_draem.py`, `run_patchcore.py`, and `evaluate_models.py` will happen on Colab — **run a 1-epoch smoke test first** (`EPOCHS = 1` in cell 3) before launching 40-epoch runs.
2. **Normal-only validation quantile trade-off:** Because `manifests/val.csv` contains 100 normal images only (standard VisA 1-class protocol), val-calibrated thresholds control false-positive rate (e.g., `~5%` normal image FPR at `q=0.95`). AUROC and `AUPRO@0.30` are threshold-free primary ranking metrics.
3. **External DTD textures not yet wired:** DRAEM currently uses self-contained procedural + cross-image textures (zero external downloads). Optional DTD texture ablation can be added later.
4. **No trained checkpoints, backend, or React frontend yet:** Still pending Colab GPU training runs (Phases 3–5 execution) and application layers (Phases 6–8).
5. **Empty `main.py/` directory:** Still present in project root from initial folder setup (left untouched per instructions; remove when creating the backend).
