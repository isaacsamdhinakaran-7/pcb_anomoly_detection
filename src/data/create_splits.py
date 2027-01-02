"""Phase 1: Create leakage-free train / val / test and low-data manifests for VisA pcb1.

Protocol (aligned with VisA 1-class unsupervised anomaly detection benchmark):
- Real anomalous images (100) + masks (100) are placed EXCLUSIVELY in `test`.
- From 1,004 normal images (shuffled with fixed seed 42):
    * 100 normal images -> `test` (balanced 200-image real test set: 100 normal + 100 anomaly)
    * 100 normal images -> `val`  (normal-only validation set; zero test leakage)
    * 804 normal images -> `train_full`
- Nested low-data training subsets drawn ONLY from `train_full`:
    * `train_50.csv`  (50 normal images)
    * `train_100.csv` (100 normal images)
    * `train_200.csv` (200 normal images)
    * `train_full.csv` (804 normal images)
- Also saves `split_summary.json` and verifies zero overlap across train/val/test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def create_splits(
    visa_root: Path,
    out_dir: Path,
    seed: int = 42,
    test_normal_count: int = 100,
    val_normal_count: int = 100,
    low_data_sizes: tuple[int, ...] = (50, 100, 200),
) -> dict:
    csv_path = visa_root / "pcb1" / "image_anno.csv"
    df = pd.read_csv(csv_path)
    df["mask"] = df["mask"].fillna("")
    df["is_anomaly"] = (df["label"] != "normal").astype(int)
    df["image"] = df["image"].astype(str).str.replace("\\", "/", regex=False)
    df["mask"] = df["mask"].astype(str).str.replace("\\", "/", regex=False)

    normal_df = df[df["is_anomaly"] == 0].copy().reset_index(drop=True)
    anomaly_df = df[df["is_anomaly"] == 1].copy().reset_index(drop=True)

    if len(normal_df) < test_normal_count + val_normal_count + max(low_data_sizes):
        raise ValueError("Not enough normal images for requested split sizes.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(normal_df))
    normal_shuffled = normal_df.iloc[perm].reset_index(drop=True)

    test_normal = normal_shuffled.iloc[:test_normal_count].copy()
    val_normal = normal_shuffled.iloc[test_normal_count:test_normal_count + val_normal_count].copy()
    train_full = normal_shuffled.iloc[test_normal_count + val_normal_count:].copy()

    test_normal["split"] = "test"
    val_normal["split"] = "val"
    train_full["split"] = "train"
    anomaly_test = anomaly_df.copy()
    anomaly_test["split"] = "test"

    test_df = pd.concat([test_normal, anomaly_test], ignore_index=True)

    # Sort deterministically by path inside each split for tidy manifests
    train_full = train_full.reset_index(drop=True)
    val_normal = val_normal.sort_values("image").reset_index(drop=True)
    test_df = test_df.sort_values(["is_anomaly", "image"]).reset_index(drop=True)

    # Strict leakage assertions
    train_set = set(train_full["image"])
    val_set = set(val_normal["image"])
    test_set = set(test_df["image"])
    anomaly_set = set(anomaly_df["image"])

    assert len(train_set & val_set) == 0, "LEAKAGE: train and val overlap!"
    assert len(train_set & test_set) == 0, "LEAKAGE: train and test overlap!"
    assert len(val_set & test_set) == 0, "LEAKAGE: val and test overlap!"
    assert len(train_set & anomaly_set) == 0, "LEAKAGE: real anomalies inside train!"
    assert len(val_set & anomaly_set) == 0, "LEAKAGE: real anomalies inside val!"
    assert anomaly_set.issubset(test_set), "ERROR: not all real anomalies are in test!"

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["image", "label", "is_anomaly", "mask", "split"]

    # Save main splits (train_full keeps shuffled order so nested prefixes are unbiased!)
    train_full_sorted = train_full.sort_values("image").reset_index(drop=True)
    train_full_sorted[cols].to_csv(out_dir / "train_full.csv", index=False)
    val_normal[cols].to_csv(out_dir / "val.csv", index=False)
    test_df[cols].to_csv(out_dir / "test.csv", index=False)

    # Save nested low-data training subsets (all strictly normal, zero overlap with val/test)
    low_data_info = {}
    for k in low_data_sizes:
        sub = train_full.iloc[:k].sort_values("image").reset_index(drop=True)
        assert len(set(sub["image"]) & test_set) == 0
        assert len(set(sub["image"]) & val_set) == 0
        assert int(sub["is_anomaly"].sum()) == 0
        sub_path = out_dir / f"train_{k}.csv"
        sub[cols].to_csv(sub_path, index=False)
        low_data_info[f"train_{k}"] = int(len(sub))

    # Also record a combined master manifest for convenience
    master = pd.concat([train_full_sorted, val_normal, test_df], ignore_index=True)
    assert len(master) == len(df), "Master manifest row count mismatch!"
    master[cols].to_csv(out_dir / "all_splits.csv", index=False)

    # Count defect types present in test
    test_defect_dist = anomaly_test["label"].value_counts().to_dict()

    summary = {
        "dataset": "VisA/pcb1",
        "seed": seed,
        "protocol": "VisA 1-class unsupervised anomaly detection (balanced 200-image real test set + dedicated normal val split)",
        "counts": {
            "train_full_normal": int(len(train_full_sorted)),
            "val_normal": int(len(val_normal)),
            "test_normal": int(len(test_normal)),
            "test_anomaly": int(len(anomaly_test)),
            "test_total": int(len(test_df)),
            "low_data_subsets": low_data_info,
        },
        "leakage_checks": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
            "anomalies_in_train": 0,
            "anomalies_in_val": 0,
            "all_anomalies_in_test": True,
        },
        "test_defect_label_distribution": test_defect_dist,
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free VisA pcb1 manifests.")
    parser.add_argument("--visa-root", type=Path, default=Path("dataset/Visa_20220922"))
    parser.add_argument("--out-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-normal", type=int, default=100)
    parser.add_argument("--val-normal", type=int, default=100)
    args = parser.parse_args()

    summary = create_splits(
        visa_root=args.visa_root,
        out_dir=args.out_dir,
        seed=args.seed,
        test_normal_count=args.test_normal,
        val_normal_count=args.val_normal,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
