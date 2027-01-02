# Session Progress — PCB Anomaly Detection (DRAEM V2 & PatchCore)

**Last Updated:** 2027-01-01 09:47 IST  
**Active Verified Workspace (Outside OneDrive):** `C:\DeepLearning\pcb_anomoly_detection`  
**Original OneDrive Source (Preserved Intact — Do NOT Delete Without Approval):** `C:\Users\Karthik R\OneDrive\Desktop\Deep Learning\pcb_anomoly_detection`  
**Hardware:** HP Victus — AMD Ryzen 7 7445HS (`12` logical CPUs), NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,143.5 MiB` VRAM, CC `8.6`), 16 GB RAM (`15.23 GB` usable), Windows 11, Python `3.12.10` (`.venv/`)  
**Status:** **`12 / 12` OFFICIAL CONFIGURATIONS COMPLETED | SAFE MIGRATION COMPLETE | `READY FOR ONEDRIVE CLEANUP`**  
**Held-Out Test Dataset (`manifests/test.csv`):** **COMPLETELY UNTOUCHED**

---

## 1. Migration Verification Summary (`C:\DeepLearning\pcb_anomoly_detection`)

- **Complete project copied (excl. `.venv`):** **`2,395 / 2,395` files, `63,030,623,406` bytes exact (`58.702 GB`)**, `0` missing / `0` extra / `0` mismatches.
- **Fresh OneDrive-free `.venv`:** Python `3.12.10`, `torch 2.14.1+cu126`, `cuda 12.6`, `torchvision 0.29.1+cu126`, `33 / 33` packages identical, `pip check` clean, **`0` OneDrive references** in `pyvenv.cfg` / `activate` (`4.571 GB`).
- **Total migrated workspace size:** **`63.273 GB`** | **Remaining `C:\` free space:** **`239.62 GB / 475.76 GB`**.
- **Checksums & frozen hashes:** **`26 / 26`** frozen/streaming hashes OK (`13/13` DRAEM V2, `11/11` PatchCore, `2/2` streaming); **`102 / 102`** source-vs-destination artifact SHA-256 checksums matched (`0` mismatches).
- **12-model CUDA clean-val smoke tests:** **`12 / 12` PASSED** (`22.06 s`, finite `[2,256,256]` maps, all clean scores below calibrated thresholds; zero `manifests/test.csv` reads).
- **OneDrive original:** **COMPLETELY PRESERVED** — awaiting explicit user approval before any deletion.
- **Full report:** [PROJECT_MIGRATION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/PROJECT_MIGRATION_REPORT.md)

---

## 2. Final Official Training Progress (`12 / 12` Completed)

| Module | Method | Completed | Pure Build Time | Status |
| --- | --- | :---: | ---: | --- |
| **Module 1** | Structure-Guided DRAEM V2 (Pure FP32, `BS=4×2=8`, `40` ep) | **`4 / 4`** (`50, 100, 200, 804`) | `2h24m54s` (`8,694.17 s`) | **PASS** (`64/64` elig, `0` NaN/Inf) |
| **Module 2** | Random DRAEM V2 (Pure FP32, `BS=4×2=8`, `40` ep) | **`4 / 4`** (`50, 100, 200, 804`) | `2h28m35s` (`8,915.25 s`) | **PASS** (`64/64` elig, `0` NaN/Inf) |
| **Module 3** | PatchCore Baseline (`wide_resnet50_2`, `layer2+layer3`, `ratio=0.10`) | **`4 / 4`** (`50, 100, 200, 804`) | `27m49s` (`1,669.22 s`) | **PASS** (`0` NaN/Inf, exact reload) |
| **Total** | **All Official Training Configurations** | **`12 / 12`** | **`5h21m19s` (`19,278.64 s`)** | **`READY FOR MODEL HANDOVER`** |

### Verified Handover Summary (`visa_pcb1_synthetic_val_v1` — Synthetic Val Only)

| # | Model | Output Dir | Selected / Coreset | Macro Px AP | Macro Img AUROC | Macro Px AUROC | Img Rec | Px Rec | Latency (CUDA) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SG DRAEM V2 `50` | `results/models/draem_structure_guided_v2_fp32_train_50/` | Ep `40` `bn_recal` (`324.69 MB`) | `0.7844` | `0.9046` | `0.9539` | `0.7500` | `0.8644` | `43.59 ms` |
| 2 | SG DRAEM V2 `100` | `results/models/draem_structure_guided_v2_fp32_train_100/` | Ep `40` `bn_recal` (`324.69 MB`) | `0.8417` | `0.9247` | `0.9526` | `0.8550` | `0.8982` | `40.48 ms` |
| 3 | SG DRAEM V2 `200` | `results/models/draem_structure_guided_v2_fp32_train_200/` | Ep `35` `bn_recal` (`324.69 MB`) | `0.8476` | `0.9451` | `0.9584` | `0.8200` | `0.9019` | `40.18 ms` |
| 4 | SG DRAEM V2 `804` | `results/models/draem_structure_guided_v2_fp32_train_full/` | Ep `35` `raw` (`324.69 MB`) | `0.8967` | `0.9717` | `0.9690` | `0.9400` | `0.9329` | `39.95 ms` |
| 5 | Random DRAEM V2 `50` | `results/models/draem_random_v2_fp32_train_50/` | Ep `40` `bn_recal` (`324.69 MB`) | `0.7898` | `0.8488` | `0.9657` | `0.6150` | `0.8556` | `40.51 ms` |
| 6 | Random DRAEM V2 `100` | `results/models/draem_random_v2_fp32_train_100/` | Ep `35` `bn_recal` (`324.69 MB`) | `0.8238` | `0.8910` | `0.9863` | `0.6600` | `0.8959` | `40.08 ms` |
| 7 | Random DRAEM V2 `200` | `results/models/draem_random_v2_fp32_train_200/` | Ep `35` `bn_recal` (`324.69 MB`) | `0.8692` | `0.9189` | `0.9896` | `0.7200` | `0.9301` | `43.82 ms` |
| 8 | Random DRAEM V2 `804` | `results/models/draem_random_v2_fp32_train_full/` | Ep `40` `raw` (`324.69 MB`) | `0.9391` | `0.9615` | `0.9990` | `0.8400` | `0.9818` | `40.51 ms` |
| 9 | PatchCore `50` | `results/models/patchcore_train_50/` | `10,240×1,536` (`60 / 191.82 MB`) | `0.6594` | `0.8779` | `0.9836` | `0.7300` | `0.9051` | `31.34 ms` |
| 10 | PatchCore `100` | `results/models/patchcore_train_100/` | `20,480×1,536` (`120 / 251.82 MB`) | `0.6617` | `0.8987` | `0.9862` | `0.7350` | `0.9175` | `48.97 ms` |
| 11 | PatchCore `200` | `results/models/patchcore_train_200/` | `40,960×1,536` (`240 / 371.82 MB`) | `0.6632` | `0.9151` | `0.9878` | `0.7700` | `0.9251` | `93.61 ms` |
| 12 | PatchCore `804` | `results/models/patchcore_train_full/` | `164,659×1,536` (`964.8 / 1,096.62 MB`) | `0.6683` | `0.9369` | `0.9903` | `0.8250` | `0.9451` | `370.93 ms` |

---

## 3. Master Reports & Visuals (In Both Locations)

- [PROJECT_MIGRATION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/PROJECT_MIGRATION_REPORT.md)
- [OFFICIAL_TRAINING_COMPLETION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/OFFICIAL_TRAINING_COMPLETION_REPORT.md)
- [MODULE_3_COMPLETION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/MODULE_3_COMPLETION_REPORT.md) | [MODULE_3_EXPERIMENT_4_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/MODULE_3_EXPERIMENT_4_REPORT.md) | [PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/PATCHCORE_STREAMING_OPTIMIZATION_REPORT.md)
- [MODULE_2_V2_COMPLETION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/MODULE_2_V2_COMPLETION_REPORT.md) | [MODULE_1_V2_COMPLETION_REPORT.md](file:///C:/DeepLearning/pcb_anomoly_detection/MODULE_1_V2_COMPLETION_REPORT.md)
- Charts: [all12_official_models_comparison.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/models/all12_official_models_comparison.png) | [module3_patchcore_scaling_comparison.png](file:///C:/DeepLearning/pcb_anomoly_detection/results/models/module3_patchcore_scaling_comparison.png)

---

## 4. Next Steps (User / Dell Latitude 7430 Team)

1. Open **`C:\DeepLearning\pcb_anomoly_detection`** in Antigravity and verify the workspace opens cleanly.
2. Back up `C:\DeepLearning\pcb_anomoly_detection` (and `C:\Users\Karthik R\.cache\torch\hub\checkpoints\wide_resnet50_2-95faca4d.pth`, `131.82 MB`) independently.
3. Explicitly approve cleanup before deleting the original `C:\Users\Karthik R\OneDrive\Desktop\Deep Learning\pcb_anomoly_detection` folder.
4. Dell Latitude 7430 owner executes the single frozen real-defect evaluation on `manifests/test.csv` (**ImageNet norm for PatchCore; `[0, 1]` unnormalized RGB for DRAEM V2**) and builds Flask/React app.
