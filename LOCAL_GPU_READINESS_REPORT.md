# Local GPU Readiness Report — HP Victus (RTX 3050 6GB Laptop GPU)

**Project:** Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM  
**Date:** 2026-12-30  
**Machine:** HP Victus — AMD Ryzen 7 7445HS, NVIDIA GeForce RTX 3050 6GB Laptop GPU, 16 GB RAM, Windows 11  
**Environment:** Fresh Python `3.12.10` virtual environment (`.venv/`)  
**Raw Verification Data:** [results/smoke_tests/local_gpu_verification.json](file:///c:/Users/Karthik%20R/OneDrive/Desktop/Deep%20Learning/pcb_anomoly_detection/results/smoke_tests/local_gpu_verification.json)

---

## Final Verdict

**READY FOR LOCAL GPU TRAINING**

All preparation tasks, dependency checks (`pip check`), CUDA/AMP verification, all 6 existing unit verification tests, independent batch-size VRAM/throughput benchmarks for both DRAEM variants, all 3 isolated 50-image smoke tests, and checkpoint save/load/resume/incompatibility-rejection tests **PASSED** with zero errors and zero NaN/Inf losses.

---

## 1. Environment & CUDA Verification

| Component | Verified Value |
| --- | --- |
| Python | `3.12.10` (`.venv\Scripts\python.exe`) |
| PyTorch | `2.14.1+cu126` (CUDA-enabled, preserved after `requirements.txt`) |
| TorchVision | `0.29.1+cu126` |
| CUDA Runtime / Driver | `12.6` / Driver `610.91` |
| cuDNN | `91002` |
| GPU Device | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (Compute Capability `8.6`, `20` SMs) |
| Dedicated VRAM | `6,143.5 MiB` (`6.00 GiB`), `6,001.0 MiB` free at idle |
| Precision Support | AMP FP16 verified (`amp_fp16_ok: true`); BF16 supported (`bf16_supported: true`) |
| Key Dependencies | `opencv-python 5.1.0.95`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `tqdm 4.70.2`, `pyyaml 6.0.5`, `numpy 2.5.5`, `pillow 13.0.0` |
| `pip check` | `No broken requirements found.` |
| Pretrained Backbone Cache | `wide_resnet50_2-95faca4d.pth` (`132 MB`) cached locally |

*(Minor non-blocking sandbox warning during unit tests: default `%LOCALAPPDATA%\matplotlib` was unwritable in the sandbox, so matplotlib created a temp cache directory automatically.)*

---

## 2. Dataset Integrity & Path Fixes

### Verified VisA `pcb1` Layout & Splits
Dataset location on this machine: `dataset/Visa_20220922/pcb1/`  
Files on disk: `1,004` normal images, `100` anomaly images, `100` anomaly masks, `image_anno.csv` (`1,104` rows, exact set match with `manifests/all_splits.csv`).

| Manifest | Total | Normal | Real Anomaly | Missing Images | Missing Masks |
| --- | ---: | ---: | ---: | ---: | ---: |
| `manifests/train_50.csv` | 50 | 50 | 0 | 0 | 0 |
| `manifests/train_100.csv` | 100 | 100 | 0 | 0 | 0 |
| `manifests/train_200.csv` | 200 | 200 | 0 | 0 | 0 |
| `manifests/train_full.csv` | 804 | 804 | 0 | 0 | 0 |
| `manifests/val.csv` | 100 | 100 | 0 | 0 | 0 |
| `manifests/test.csv` | 200 | 100 | 100 | 0 | 0 |
| `manifests/all_splits.csv` | 1,104 | 1,004 | 100 | 0 | 0 |

- **Leakage checks:** `train_full ∩ val = 0`, `train_full ∩ test = 0`, `val ∩ test = 0`.
- **Nested subset checks:** `train_50 ⊂ train_100 ⊂ train_200 ⊂ train_full` = `True`.
- **Existing synthetic batches preserved:** `40` `random_v2` images, `40` `structure_guided` images, `7` manifest CSVs.

### Machine-Specific Path Corrections Made
No Dell Latitude absolute paths (`C:\Users\...`) existed in `src/` or `configs/`. The only path mismatch was `dataset/VisA` vs the actual folder `dataset/Visa_20220922`. Updated **without modifying dataset files or methodology**:
- `configs/draem_random.yaml` (`visa_root: dataset/Visa_20220922`)
- `configs/draem_structure_guided.yaml` (`visa_root: dataset/Visa_20220922`)
- `configs/patchcore.yaml` (`visa_root: dataset/Visa_20220922`)
- `src/data/audit_dataset.py` (default `--visa-root`)
- `src/data/create_splits.py` (default `--visa-root`)
- `src/synthetic/generate_dataset.py` (default `--visa-root`)

*(Google Colab notebooks under `notebooks/` retain `/content/drive/MyDrive/PCB_Anomaly_Detection` for Colab use.)*

---

## 3. Unit Verification Suite Results

| Test | Result | Details |
| --- | --- | --- |
| `test0_compileall_src` | **PASS** | `python -m compileall -q src` exited `0` |
| `test1_metadata_resume_guard` | **PASS** | Valid metadata accepted; manifest mismatch, mode mismatch, and missing metadata rejected with `ValueError` |
| `test2_3_evaluator_aupro_cm` | **PASS** | Normal-only quantile calibration, labeled max-F1 path, `(mask > 0)` binarization on `[0, 2, 4]`, `AUPRO@0.30`, and Confusion Matrices verified |
| `test4_balanced_sampler` | **PASS** | Exact `8 top / 8 bottom` split on `train_100.csv`, deterministic across runs |
| `test5_notebooks_valid` | **PASS** | All 4 notebooks valid `nbformat 4` (`13, 13, 13, 4` cells) |
| `test6_preservation` | **PASS** | `40` `random_v2`, `40` `structure_guided`, `7` manifest CSVs intact |

---

## 4. DRAEM VRAM & Throughput Batch-Size Benchmarks (`256×256`, `28.35M` Params)

Protocol: real DataLoader batches from `manifests/train_50.csv`, actual forward + backward + `Adam` + `GradScaler` steps, `3` warm-up steps + `8` timed steps, `torch.cuda.synchronize()` before/after timed steps, full cleanup between runs.

### Structure-Guided DRAEM (`draem_structure_guided.yaml`)

| Mode | Batch Size | Peak Alloc (MiB) | Peak Reserved (MiB) | `nvidia-smi` Used (MiB) | VRAM % | Compute (img/s) | E2E (img/s) | AMP Skipped Steps | Final Grad Scale | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMP FP16 | 1 | 772.8 | 808.0 | 915.0 | 13.2% | 9.63 | 7.74 | 2 | 16,384 | 0 |
| AMP FP16 | 2 | 1,150.3 | 1,184.0 | 1,291.0 | 19.3% | 11.64 | 8.49 | 3 | 8,192 | 0 |
| AMP FP16 | 4 | 1,902.1 | 1,990.0 | 2,097.0 | 32.4% | 13.02 | 9.46 | 4 | 4,096 | 0 |
| **AMP FP16** | **8** | **3,392.1** | **3,484.0** | **3,591.0** | **56.7%** | **13.76** | **9.74** | 3 | 8,192 | **0** |
| AMP FP16 | 16 | 6,365.8 | 6,642.0 | 5,983.0 | 108.1% | 2.96 | 2.72 | 5 | 2,048 | 0 |
| FP32 | 2 | 1,673.9 | 1,772.0 | 1,883.0 | 28.8% | 7.37 | 6.26 | 0 | 1.0 | 0 |
| FP32 | 4 | 2,990.1 | 3,196.0 | 3,307.0 | 52.0% | 8.04 | 6.47 | 0 | 1.0 | 0 |

### Random DRAEM (`draem_random.yaml`)

| Mode | Batch Size | Peak Alloc (MiB) | Peak Reserved (MiB) | `nvidia-smi` Used (MiB) | VRAM % | Compute (img/s) | E2E (img/s) | AMP Skipped Steps | Final Grad Scale | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMP FP16 | 1 | 772.8 | 808.0 | 919.0 | 13.2% | 9.67 | 7.43 | 2 | 16,384 | 0 |
| AMP FP16 | 2 | 1,150.3 | 1,184.0 | 1,295.0 | 19.3% | 11.53 | 8.10 | 2 | 16,384 | 0 |
| AMP FP16 | 4 | 1,902.1 | 1,990.0 | 2,101.0 | 32.4% | 13.07 | 9.16 | 4 | 4,096 | 0 |
| **AMP FP16** | **8** | **3,392.1** | **3,484.0** | **3,595.0** | **56.7%** | **13.73** | **9.31** | 3 | 8,192 | **0** |
| AMP FP16 | 16 | 6,365.8 | 6,642.0 | 5,985.0 | 108.1% | 2.98 | 2.67 | 6 | 1,024 | 0 |
| FP32 | 2 | 1,673.9 | 1,772.0 | 1,883.0 | 28.8% | 7.37 | 5.69 | 0 | 1.0 | 0 |
| FP32 | 4 | 2,990.1 | 3,196.0 | 3,307.0 | 52.0% | 8.03 | 6.34 | 0 | 1.0 | 0 |

### Recommended Fair Safe Batch Size: **`8` (AMP FP16)**
- Matches the original config (`batch_size: 8`) identically across both DRAEM variants.
- Uses **`3,484 MiB` peak reserved (`56.7%`)** during training steps and **`3,766 MiB` (`61.3%`)** during a full epoch + validation (`2,125 MiB` free on `nvidia-smi` after smoke test).
- **`BS=16` is UNSAFE** on 6 GB VRAM — it spilled into Windows shared system RAM (`6,642 MiB` reserved, `108.1%`) and degraded throughput by `3.6×` (`2.72 img/s`).
- **AMP note:** During the first 11 steps, PyTorch's default `GradScaler(init_scale=65536)` backed off automatically to `4,096–16,384` (2–4 skipped steps during warmup, `0` NaN/Inf). This is normal AMP dynamic scaling warmup and will be monitored throughout the 40-epoch run.

---

## 5. Isolated 50-Image Smoke Tests & Checkpoint Resume Test

All smoke artifacts are strictly isolated under `results/smoke_tests/`.

| Model / Test | Batch Size | Wall Time | Train Time / Val | Peak Alloc (MiB) | Peak Reserved (MiB) | Artifact Size | Result |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **Structure-Guided DRAEM** (50 imgs, ep 1) | 8 | `17.34 s` | `15.21 s` (incl. cache + 100-img val + ckpt) | `3,392.1` | `3,766.0` | `324.68 MB` | **PASS** (`train=0.66006`, `val_comb=1.06661`, `fp=0.46133`) |
| **SG DRAEM Resume** (ep 1 → ep 2) | 8 | `16.82 s` | Steady-state full epoch + val + ckpt | — | — | `324.68 MB` | **PASS** (`train=0.61204`, `val_comb=1.02829`, `fp=0.42307`) |
| **Incompatible Manifest Resume Block** | — | — | `train_50.csv` → `train_100.csv` | — | — | — | **PASS** (`ValueError` raised) |
| **Random DRAEM** (50 imgs, ep 1) | 8 | `16.48 s` | `14.55 s` (incl. cache + 100-img val + ckpt) | `3,392.1` | `3,766.0` | `324.68 MB` | **PASS** (`train=0.65916`, `val_comb=1.06816`, `fp=0.46291`) |
| **PatchCore** (`wide_resnet50_2`, 50 imgs + 180° aug) | 8 | `49.52 s` | `fit=47.68 s`; `val batch4=396.75 ms` | `1,059.2` | `1,428.0` | `60.0 MB` (`memory_bank.pt`) | **PASS** (`102,400` patches → `10,240` coreset, `1536`-d, `32×32`, reload OK) |

- PatchCore `nvidia-smi`: `131 MiB` before → `533 MiB` after (`5,469 MiB` free), temperature `60 °C`.
- All 9 checkpoint keys verified: `best_val_loss`, `config`, `epoch`, `history`, `metadata`, `model_state_dict`, `optimizer_state_dict`, `scaler_state_dict`, `scheduler_state_dict`.
- Note on Windows `num_workers`: smoke tests used `num_workers=0` to avoid duplicating the in-RAM structure cache across Windows `spawn` workers.

---

## 6. Estimated Full Training Durations (RTX 3050 6GB, AMP FP16, `BS=8`)

| Experiment | Training Split | Epochs | Est. Time / Epoch | Est. Total Duration | Disk (if `save_every=5` / `1`) |
| --- | --- | ---: | ---: | ---: | --- |
| DRAEM (SG or Random) | `train_50.csv` (50) | 40 | `~15–17 s` (incl. 100-img val) | **`~10–12 min`** | `~3.2 GB` / `~13.6 GB` |
| DRAEM (SG or Random) | `train_100.csv` (100) | 40 | `~21–24 s` | `~14–16 min` | `~3.2 GB` (`save_every=5`) |
| DRAEM (SG or Random) | `train_200.csv` (200) | 40 | `~32–36 s` | `~22–24 min` | `~3.2 GB` (`save_every=5`) |
| DRAEM (SG or Random) | `train_full.csv` (804) | 40 | `~95–110 s` | `~65–75 min` | `~3.2 GB` (`save_every=5`) |
| PatchCore Fit | `train_50.csv` (50) | 1 pass | — | `~50 s` | `~60 MB` |

*(Free disk space on `C:` is `>365 GB`, so even `save_every=1` for Experiment 1 easily fits.)*

---

## 7. Exact Commands for Sequential Local Training

```powershell
# Module 1, Exp 1: Structure-Guided DRAEM (50 normal images, 40 epochs)
.\.venv\Scripts\python.exe -m src.training.train_draem `
  --config configs/draem_structure_guided.yaml `
  --train-manifest manifests/train_50.csv `
  --epochs 40 `
  --output-dir results/models/draem_structure_guided_train_50

# Random DRAEM (50 normal images, 40 epochs) — run separately later
.\.venv\Scripts\python.exe -m src.training.train_draem `
  --config configs/draem_random.yaml `
  --train-manifest manifests/train_50.csv `
  --epochs 40 `
  --output-dir results/models/draem_random_train_50

# PatchCore Baseline (50 normal images) — run separately later
.\.venv\Scripts\python.exe -m src.training.run_patchcore `
  --config configs/patchcore.yaml `
  --train-manifest manifests/train_50.csv `
  --output-dir results/models/patchcore_baseline_train_50
```
