# Structure-Guided Synthetic-Defect Generation for Low-Data PCB Anomaly Detection Using DRAEM

A reproducible college PBL research project comparing three unsupervised/self-supervised PCB anomaly detection pipelines on **VisA `pcb1` (HC-SR04 Ultrasonic Sensor PCB)**:

1. **Experiment A:** Improved Random Synthetic-Defect Generation (`random_v2`) + **DRAEM**
2. **Experiment B:** PCB-Aware Structure-Guided Synthetic-Defect Generation (`structure_guided`) + **DRAEM**
3. **Experiment C:** **PatchCore** (normal-only baseline, zero synthetic defects)

---

## Key Audit Findings (Phase 1 — Real Dataset Insights)

From auditing all **1,104** images in `dataset/VisA/pcb1` (`results/audit/audit_report.md`):

- **Counts:** `1,004` normal PCB images, `100` real anomalous images, `100` corresponding masks (`0` missing, `0` corrupt, `0` orphans, `0` duplicates).
- **Dimensions & format:** Every image is `1404×1070` RGB JPEG.
- **Mask pixel values:** VisA stores **instance IDs `[0, 1, 2, 3, 4]`** — **NOT** `0/255`. Always binarize with `(mask > 0)`.
- **Tiny real defects:** Median defect area is only **`0.1982%`** of the full image (`min: 0.0766%`, `p90: 2.145%`, `max: 12.73%`).
- **Critical orientation bias discovered:**
  - Normal images (`1,004`): `790` pins **top**, `214` pins **bottom** (~79% upside-down)
  - Anomaly images (`100`): `94` pins **bottom**, `4` pins **top**, `2` ambiguous (94% right-side up)
  - **Mitigation:** Both our structure detector (rotation-invariant) and our training/bank configs (`random_flip_180: true` / `augment_bank_with_180: true`) explicitly neutralize this spurious orientation shortcut!

### Leakage-Free Split Protocol (`manifests/split_summary.json`)

| Split | File | Normal | Real Anomaly | Notes |
| --- | --- | ---: | ---: | --- |
| Full Train | `manifests/train_full.csv` | 804 | 0 | Zero real anomalies |
| Low-Data Train | `manifests/train_{50,100,200}.csv` | 50 / 100 / 200 | 0 | Nested unbiased prefixes of `train_full` |
| Validation | `manifests/val.csv` | 100 | 0 | Monitors recon loss & false-positive rate |
| Held-Out Test | `manifests/test.csv` | 100 | 100 | **Identical 200-image real test set for all 3 models** |

---

## Synthetic Generation Comparison (Phase 2 — 40 Samples / Mode)

| Metric | Random v2 (`random_v2`) | Structure-Guided (`structure_guided`) |
| --- | ---: | ---: |
| Empty Masks | 0 | 0 |
| **Wasted on Empty Foam Background (0% PCB Hit)** | **45.0%** | **0.0%** |
| **Mean PCB Object Hit Ratio** | 39.5% | **93.6%** |
| **Mean Critical ROI Hit (Pins/Pads/Trans/Crystal)** | 25.7% | **67.6%** (2.6× higher) |
| Median Defect Area (% of image) | 0.968% | **0.277%** (real median: `0.198%`) |

*(See `synthetic_defects/visualizations/structure_detection_grid.png`, `random_vs_structure_grid.png`, and `region_hit_comparison.png`.)*

---

## Project Structure

```text
PCB_Anomaly_Detection/
├── configs/
│   ├── draem_random.yaml
│   ├── draem_structure_guided.yaml
│   └── patchcore.yaml
├── manifests/                       # Leakage-free train/val/test + low-data CSV manifests
├── src/
│   ├── data/
│   │   ├── audit_dataset.py         # Full integrity, hash, mask, orientation audit
│   │   └── create_splits.py         # Leakage-free split generator
│   ├── synthetic/
│   │   ├── pcb_structure.py         # Rotation-invariant OpenCV HC-SR04 ROI detector
│   │   ├── defect_generators.py     # Random v2 & Structure-Guided defect primitives
│   │   ├── generate_dataset.py      # Reproducible CLI batch generator + metrics
│   │   └── visualize_comparison.py  # Visual grids & quantitative charts
│   ├── models/
│   │   ├── draem.py                 # Self-contained PyTorch DRAEM + SSIM + Focal loss
│   │   ├── draem_dataset.py         # On-the-fly synthetic trainer & real eval datasets
│   │   └── patchcore.py             # PatchCore backbone + greedy coreset + kNN scoring
│   ├── training/
│   │   ├── train_draem.py           # Reproducible trainer with checkpoints & resume
│   │   └── run_patchcore.py         # Memory-bank builder
│   └── evaluation/
│       └── evaluate_models.py       # Unified AUROC/P/R/F1/IoU/Dice/latency evaluator
├── notebooks/
│   ├── 01_DRAEM_Random_Colab.ipynb
│   ├── 02_DRAEM_Structure_Guided_Colab.ipynb
│   ├── 03_PatchCore_Baseline_Colab.ipynb
│   └── 04_Compare_Results_Colab.ipynb
├── synthetic_defects/               # Generated batches & visualizations
└── results/                         # Audit reports, model checkpoints, metrics & heatmaps
```

---

## Local Commands (Using `.venv`)

```powershell
# Phase 1: Dataset audit & leakage-free manifests
.\.venv\Scripts\python.exe -m src.data.audit_dataset
.\.venv\Scripts\python.exe -m src.data.create_splits

# Phase 2: Synthetic batches & comparison grids
.\.venv\Scripts\python.exe -m src.synthetic.generate_dataset --manifest manifests/train_100.csv --mode both --num-samples 40 --seed 42
.\.venv\Scripts\python.exe -m src.synthetic.visualize_comparison --count 6
```

*(No heavy GPU training is run locally — upload once to Google Drive and execute the notebooks in `notebooks/` on a free Colab T4 GPU.)*

---

## Google Colab Workflow (One-Time Upload)

1. Upload this project folder (excluding `.venv/`) to Google Drive at:
   `MyDrive/PCB_Anomaly_Detection/`
2. Open any notebook in `notebooks/` in Google Colab → **Runtime → Change runtime type → T4 GPU**.
3. Run cells top-to-bottom:
   - `01_DRAEM_Random_Colab.ipynb` → trains & evaluates Experiment A (`best.pt`, `latest.pt`, metrics, heatmaps)
   - `02_DRAEM_Structure_Guided_Colab.ipynb` → trains & evaluates Experiment B
   - `03_PatchCore_Baseline_Colab.ipynb` → builds PatchCore memory bank & evaluates Experiment C
   - `04_Compare_Results_Colab.ipynb` → loads all real JSON results and renders the side-by-side comparison table & charts!
4. If Colab disconnects, simply re-run the notebook — training automatically **resumes from `latest.pt` on Drive**.
5. For the low-data ablation study, change `--train-manifest` to `manifests/train_50.csv`, `manifests/train_100.csv`, `manifests/train_200.csv`, or `manifests/train_full.csv`.

---

## Milestone Status (~70% Complete)

- [x] **Phase 1 — Dataset Pipeline:** Full audit, orientation bias discovery, mask ID discovery, leakage-free splits & low-data subsets
- [x] **Phase 2 — Synthetic Defect Generation:** Rotation-invariant OpenCV PCB detector, improved Random v2, PCB-aware Structure-Guided generator, reproducible batch CLI, visualization grids & quantitative placement analysis
- [x] **Phase 3 — Model Implementation:** Self-contained DRAEM + SSIM/Focal loss, PatchCore baseline, 3 independent YAML configs, checkpoint/resume trainer, unified dataset loaders
- [x] **Phase 4 — Google Colab Notebooks:** 4 ready-to-run Colab notebooks with Drive mounting, GPU check, resume support & zero repeated uploads
- [x] **Phase 5 — Evaluation Framework:** Unified real-test evaluator (AUROC, Precision, Recall, F1, IoU, Dice, latency, model size, heatmaps)
- [ ] **Remaining (~30%):** Execute full GPU training runs on Colab T4, run low-data ablation (`50 / 100 / 200 / 804`), compare actual metrics, add DTD external textures ablation if desired, and compile final PBL report/slides.
