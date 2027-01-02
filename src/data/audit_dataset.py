"""Phase 1: Comprehensive audit of VisA pcb1 dataset.

Checks:
- CSV schema and row counts
- Image and ground-truth mask file existence and 1-to-1 correspondence
- Unlisted orphan files on disk
- Image dimensions, channels, formats, and color modes
- Mask unique pixel values, binary consistency, defect area ratios
- Exact MD5 hash duplicates across normal/anomaly sets
- Label distribution (including multi-label combinations)
- Orientation distribution heuristic (header pins at top vs bottom)
- Saves JSON summary + human-readable Markdown report + real sample grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def detect_pin_side_quick(img_rgb: np.ndarray) -> str:
    """Quick heuristic to check whether header pins point up or down."""
    h, w = img_rgb.shape[:2]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    # Blue solder mask
    blue = cv2.inRange(hsv, np.array([85, 60, 40]), np.array([135, 255, 255]))
    ys, _ = np.where(blue > 0)
    if len(ys) < 1000:
        return "unknown"
    y_min, y_max = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
    x1, x2 = int(w * 0.35), int(w * 0.65)
    # Compare bright metallic pin pixels just above vs just below the blue board
    top_strip = img_rgb[max(0, y_min - int(h * 0.14)):max(0, y_min - 5), x1:x2]
    bot_strip = img_rgb[min(h, y_max + 5):min(h, y_max + int(h * 0.14)), x1:x2]
    top_bright = int(np.sum(top_strip.mean(axis=2) > 135)) if top_strip.size else 0
    bot_bright = int(np.sum(bot_strip.mean(axis=2) > 135)) if bot_strip.size else 0
    if top_bright > bot_bright * 1.3:
        return "pins_top"
    if bot_bright > top_bright * 1.3:
        return "pins_bottom"
    return "ambiguous"


def save_overview_grid(df: pd.DataFrame, visa_root: Path, out_path: Path) -> None:
    """Save a 2x4 grid showing normal samples and each real defect type + mask overlay."""
    samples: list[tuple[str, pd.Series]] = []

    normal_rows = df[df["label"] == "normal"]
    if len(normal_rows) >= 2:
        samples.append(("Normal (sample 1)", normal_rows.iloc[0]))
        samples.append(("Normal (sample 2)", normal_rows.iloc[len(normal_rows) // 2]))

    for defect in ["bent", "melt", "missing", "scratch"]:
        sub = df[df["label"] == defect]
        if len(sub) > 0:
            samples.append((f"Real: {defect}", sub.iloc[0]))

    multi = df[(df["label"] != "normal") & (df["label"].str.contains(","))]
    if len(multi) >= 2:
        samples.append((f"Multi: {multi.iloc[0]['label']}", multi.iloc[0]))
        samples.append((f"Multi: {multi.iloc[1]['label']}", multi.iloc[1]))

    cols = 4
    rows = max(1, int(np.ceil(len(samples) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for ax, (title, row) in zip(axes, samples):
        img_bgr = cv2.imread(str(visa_root / row["image"]))
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if row["label"] != "normal" and isinstance(row["mask"], str) and row["mask"]:
            mask = cv2.imread(str(visa_root / row["mask"]), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.shape == img.shape[:2]:
                overlay = img.copy()
                overlay[mask > 0] = (0.45 * overlay[mask > 0] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
                # Dilate contour for clear visual visibility
                cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, cnts, -1, (255, 255, 0), 3)
                img = overlay
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle("VisA pcb1 (HC-SR04) — Dataset Audit Overview (Real Defect Masks Highlighted)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_audit(visa_root: Path, out_dir: Path, check_hashes: bool = True) -> dict:
    csv_path = visa_root / "pcb1" / "image_anno.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["mask"] = df["mask"].fillna("")

    missing_images = []
    missing_masks = []
    corrupt_images = []
    corrupt_masks = []
    mismatched_dims = []
    empty_anomaly_masks = []
    unexpected_normal_masks = []

    image_dims = Counter()
    image_modes = Counter()
    image_formats = Counter()
    mask_dims = Counter()
    mask_values_union = set()
    defect_area_ratios = []
    orientation_counts = {"normal": Counter(), "anomaly": Counter()}
    hash_to_paths: dict[str, list[str]] = {}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Auditing VisA pcb1"):
        rel_img = str(row["image"])
        label = str(row["label"])
        rel_mask = str(row["mask"]).strip()
        is_normal = label == "normal"

        img_path = visa_root / rel_img
        if not img_path.exists():
            missing_images.append(rel_img)
            continue

        try:
            with Image.open(img_path) as im:
                image_dims[f"{im.width}x{im.height}"] += 1
                image_modes[im.mode] += 1
                image_formats[str(im.format)] += 1
                iw, ih = im.width, im.height
        except Exception as exc:
            corrupt_images.append({"path": rel_img, "error": str(exc)})
            continue

        if check_hashes:
            digest = md5_file(img_path)
            hash_to_paths.setdefault(digest, []).append(rel_img)

        # Quick orientation sample check (every image is fast when resized)
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (375, 282))
            side = detect_pin_side_quick(small)
            orientation_counts["normal" if is_normal else "anomaly"][side] += 1

        if is_normal:
            if rel_mask:
                unexpected_normal_masks.append({"image": rel_img, "mask": rel_mask})
        else:
            if not rel_mask:
                missing_masks.append(rel_img)
                continue
            mask_path = visa_root / rel_mask
            if not mask_path.exists():
                missing_masks.append(rel_mask)
                continue
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                corrupt_masks.append(rel_mask)
                continue
            mh, mw = mask.shape[:2]
            mask_dims[f"{mw}x{mh}"] += 1
            if (mw, mh) != (iw, ih):
                mismatched_dims.append({"image": rel_img, "img_dim": f"{iw}x{ih}", "mask_dim": f"{mw}x{mh}"})
            uniq = [int(v) for v in np.unique(mask)]
            mask_values_union.update(uniq)
            pos_pixels = int(np.sum(mask > 0))
            if pos_pixels == 0:
                empty_anomaly_masks.append(rel_mask)
            else:
                defect_area_ratios.append(pos_pixels / float(mw * mh))

    # Check orphan files on disk
    csv_images = set(df["image"].astype(str).str.replace("\\", "/", regex=False))
    csv_masks = set(m.replace("\\", "/") for m in df["mask"].astype(str) if m.strip())

    disk_normal = sorted((visa_root / "pcb1/Data/Images/Normal").glob("*"))
    disk_anomaly = sorted((visa_root / "pcb1/Data/Images/Anomaly").glob("*"))
    disk_masks = sorted((visa_root / "pcb1/Data/Masks/Anomaly").glob("*"))

    disk_img_rel = {p.relative_to(visa_root).as_posix() for p in disk_normal + disk_anomaly if p.is_file()}
    disk_mask_rel = {p.relative_to(visa_root).as_posix() for p in disk_masks if p.is_file()}

    orphan_images = sorted(disk_img_rel - csv_images)
    orphan_masks = sorted(disk_mask_rel - csv_masks)

    duplicate_groups = [paths for paths in hash_to_paths.values() if len(paths) > 1]
    cross_class_duplicates = [
        g for g in duplicate_groups
        if any("/Normal/" in p for p in g) and any("/Anomaly/" in p for p in g)
    ]

    label_counts = df["label"].value_counts().to_dict()
    normal_count = int((df["label"] == "normal").sum())
    anomaly_count = int((df["label"] != "normal").sum())

    # Atomic single-defect tag counts (since some rows are multi-label like "melt,scratch")
    atomic_defect_counts = Counter()
    for lbl in df[df["label"] != "normal"]["label"]:
        for part in str(lbl).split(","):
            atomic_defect_counts[part.strip()] += 1

    area_stats = {}
    if defect_area_ratios:
        arr = np.array(defect_area_ratios) * 100.0  # percent of full image
        area_stats = {
            "min_pct": round(float(arr.min()), 4),
            "median_pct": round(float(np.median(arr)), 4),
            "mean_pct": round(float(arr.mean()), 4),
            "p90_pct": round(float(np.percentile(arr, 90)), 4),
            "max_pct": round(float(arr.max()), 4),
        }

    summary = {
        "dataset": "VisA/pcb1",
        "csv_path": csv_path.as_posix(),
        "total_rows": int(len(df)),
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "disk_counts": {
            "normal_images": len(disk_normal),
            "anomaly_images": len(disk_anomaly),
            "anomaly_masks": len(disk_masks),
        },
        "integrity": {
            "missing_images": missing_images,
            "missing_masks": missing_masks,
            "corrupt_images": corrupt_images,
            "corrupt_masks": corrupt_masks,
            "mismatched_dims": mismatched_dims,
            "empty_anomaly_masks": empty_anomaly_masks,
            "unexpected_normal_masks": unexpected_normal_masks,
            "orphan_images": orphan_images,
            "orphan_masks": orphan_masks,
            "duplicate_groups_count": len(duplicate_groups),
            "cross_class_duplicates_count": len(cross_class_duplicates),
            "duplicate_groups_sample": duplicate_groups[:10],
        },
        "image_properties": {
            "dimensions": dict(image_dims),
            "modes": dict(image_modes),
            "formats": dict(image_formats),
        },
        "mask_properties": {
            "dimensions": dict(mask_dims),
            "unique_pixel_values_union": sorted(mask_values_union),
            "defect_area_percent_stats": area_stats,
        },
        "label_distribution": label_counts,
        "atomic_defect_tag_counts": dict(atomic_defect_counts),
        "orientation_heuristic": {
            "normal": dict(orientation_counts["normal"]),
            "anomaly": dict(orientation_counts["anomaly"]),
        },
        "audit_passed": (
            len(missing_images) == 0
            and len(missing_masks) == 0
            and len(corrupt_images) == 0
            and len(corrupt_masks) == 0
            and len(mismatched_dims) == 0
            and len(empty_anomaly_masks) == 0
            and len(unexpected_normal_masks) == 0
            and len(orphan_images) == 0
            and len(orphan_masks) == 0
            and len(cross_class_duplicates) == 0
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "audit_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save overview visualization
    grid_path = out_dir / "dataset_overview_grid.png"
    save_overview_grid(df, visa_root, grid_path)

    # Save concise Markdown report
    md_lines = [
        "# VisA `pcb1` Dataset Audit Report",
        "",
        f"- **Status:** {'PASS' if summary['audit_passed'] else 'ISSUES FOUND'}",
        f"- **Total CSV rows:** {summary['total_rows']} ({normal_count} normal, {anomaly_count} anomaly)",
        f"- **Disk files:** {len(disk_normal)} normal imgs, {len(disk_anomaly)} anomaly imgs, {len(disk_masks)} anomaly masks",
        f"- **Image formats:** {summary['image_properties']['formats']}",
        f"- **Image modes:** {summary['image_properties']['modes']}",
        f"- **Image dimensions:** {summary['image_properties']['dimensions']}",
        f"- **Mask dimensions:** {summary['mask_properties']['dimensions']}",
        f"- **Mask pixel values:** {summary['mask_properties']['unique_pixel_values_union']}",
        f"- **Defect area (% of image):** {area_stats}",
        "",
        "## Integrity Checks",
        f"- Missing images: {len(missing_images)}",
        f"- Missing masks: {len(missing_masks)}",
        f"- Corrupt images/masks: {len(corrupt_images)} / {len(corrupt_masks)}",
        f"- Dimension mismatches: {len(mismatched_dims)}",
        f"- Empty anomaly masks: {len(empty_anomaly_masks)}",
        f"- Orphan images/masks: {len(orphan_images)} / {len(orphan_masks)}",
        f"- Exact duplicate groups: {len(duplicate_groups)} (cross-class: {len(cross_class_duplicates)})",
        "",
        "## Orientation Heuristic (Header Pins Position)",
        f"- Normal images: {summary['orientation_heuristic']['normal']}",
        f"- Anomaly images: {summary['orientation_heuristic']['anomaly']}",
        "",
        "## Atomic Defect Tag Counts (Multi-label Included)",
    ]
    for k, v in sorted(atomic_defect_counts.items()):
        md_lines.append(f"- `{k}`: {v}")
    md_lines += ["", "## Full Label Combination Distribution"]
    for k, v in sorted(label_counts.items(), key=lambda x: (-x[1], x[0])):
        md_lines.append(f"- `{k}`: {v}")

    (out_dir / "audit_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit VisA pcb1 dataset integrity and statistics.")
    parser.add_argument("--visa-root", type=Path, default=Path("dataset/Visa_20220922"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/audit"))
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()

    summary = run_audit(args.visa_root, args.out_dir, check_hashes=not args.skip_hashes)
    print(json.dumps({
        "audit_passed": summary["audit_passed"],
        "total_rows": summary["total_rows"],
        "normal_count": summary["normal_count"],
        "anomaly_count": summary["anomaly_count"],
        "dimensions": summary["image_properties"]["dimensions"],
        "mask_values": summary["mask_properties"]["unique_pixel_values_union"],
        "defect_area_percent_stats": summary["mask_properties"]["defect_area_percent_stats"],
        "orientation_heuristic": summary["orientation_heuristic"],
        "duplicate_groups_count": summary["integrity"]["duplicate_groups_count"],
        "cross_class_duplicates_count": summary["integrity"]["cross_class_duplicates_count"],
        "outputs": [str(args.out_dir / "audit_summary.json"), str(args.out_dir / "audit_report.md"), str(args.out_dir / "dataset_overview_grid.png")],
    }, indent=2))


if __name__ == "__main__":
    main()
