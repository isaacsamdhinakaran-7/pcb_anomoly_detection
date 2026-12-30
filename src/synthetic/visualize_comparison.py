"""Phase 2: Generate visual comparison grids & quantitative quality charts.

Outputs under `synthetic_defects/visualizations/`:
1. `structure_detection_grid.png` — Raw normal PCBs (both orientations!) vs color-coded detected structures.
2. `random_vs_structure_grid.png` — Side-by-side synthetic image + mask overlay for Random v2 vs Structure-Guided.
3. `region_hit_comparison.png` — Bar chart comparing PCB Hit Ratio, Critical ROI Hit Ratio, and Defect Area distribution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _overlay_mask(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img_rgb.copy()
    pos = mask > 0
    out[pos] = (0.40 * out[pos] + 0.60 * np.array([255, 45, 45])).astype(np.uint8)
    cnts, _ = cv2.findContours(pos.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 2)
    return out


def make_structure_grid(struct_dir: Path, out_path: Path, count: int = 8) -> None:
    roi_files = sorted((struct_dir / "rois").glob("roi_*.png"))[:count]
    if not roi_files:
        return
    cols = 4
    rows = int(np.ceil(len(roi_files) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    meta = pd.read_csv(struct_dir / "metadata.csv", dtype={"sample_id": str}).set_index("sample_id")
    for ax, rp in zip(axes, roi_files):
        sid = rp.stem.replace("roi_", "")
        img = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        if sid in meta.index:
            r = meta.loc[sid]
            ax.set_title(
                f"#{sid} | {r['pin_side_detected']} | pins={r['num_pins_detected']} trans={r['num_transducers_detected']} xtal={r['crystal_found']}",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.axis("off")

    plt.suptitle(
        "PCB Structure Detector (OpenCV, Normal Images Only) — Cyan=Surface, Green=Transducers, Magenta=Pins, Orange=Pads, Yellow=Crystal",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_side_by_side_grid(rand_dir: Path, struct_dir: Path, out_path: Path, count: int = 6) -> None:
    rmeta = pd.read_csv(rand_dir / "metadata.csv", dtype={"sample_id": str})
    smeta = pd.read_csv(struct_dir / "metadata.csv", dtype={"sample_id": str})
    n = min(count, len(rmeta), len(smeta))

    # Pick diverse structure-guided defect types for informative inspection
    selected_s = []
    seen_types = set()
    for idx, row in smeta.iterrows():
        if row["defect_type"] not in seen_types:
            selected_s.append(idx)
            seen_types.add(row["defect_type"])
        if len(selected_s) >= n:
            break
    while len(selected_s) < n:
        cand = len(selected_s)
        if cand not in selected_s:
            selected_s.append(cand)

    fig, axes = plt.subplots(n, 4, figsize=(16, 3.0 * n))
    if n == 1:
        axes = axes[None, :]

    col_titles = ["Random v2 — Synthetic", "Random v2 — Mask Overlay", "Structure-Guided — Synthetic", "Structure-Guided — Mask Overlay"]
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=10.5, fontweight="bold", pad=10)

    for i in range(n):
        rr = rmeta.iloc[i]
        sr = smeta.iloc[selected_s[i]]

        r_img = cv2.cvtColor(cv2.imread(str(rand_dir / "images" / f"syn_{rr['sample_id']}.png")), cv2.COLOR_BGR2RGB)
        r_msk = cv2.imread(str(rand_dir / "masks" / f"mask_{rr['sample_id']}.png"), cv2.IMREAD_GRAYSCALE)
        s_img = cv2.cvtColor(cv2.imread(str(struct_dir / "images" / f"syn_{sr['sample_id']}.png")), cv2.COLOR_BGR2RGB)
        s_msk = cv2.imread(str(struct_dir / "masks" / f"mask_{sr['sample_id']}.png"), cv2.IMREAD_GRAYSCALE)

        axes[i, 0].imshow(r_img)
        axes[i, 0].set_ylabel(f"Sample {i + 1}", fontsize=10, fontweight="bold")
        axes[i, 1].imshow(_overlay_mask(r_img, r_msk))
        axes[i, 1].set_xlabel(f"{rr['defect_type']} | PCB hit: {rr['pcb_hit_ratio']*100:.0f}% | Area: {rr['mask_area_pct']:.2f}%", fontsize=8.5)
        axes[i, 2].imshow(s_img)
        axes[i, 3].imshow(_overlay_mask(s_img, s_msk))
        axes[i, 3].set_xlabel(f"{sr['defect_type']} | PCB hit: {sr['pcb_hit_ratio']*100:.0f}% | Area: {sr['mask_area_pct']:.2f}%", fontsize=8.5)

        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.suptitle("Random v2 vs PCB-Aware Structure-Guided Synthetic Defect Samples", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_metrics_chart(rand_dir: Path, struct_dir: Path, out_path: Path) -> None:
    rm = pd.read_csv(rand_dir / "metadata.csv")
    sm = pd.read_csv(struct_dir / "metadata.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Mean PCB hit & Critical ROI hit
    labels = ["PCB Object Hit (%)", "Critical ROI Hit (%)", "≥80% On-PCB Samples (%)"]
    r_vals = [
        rm["pcb_hit_ratio"].mean() * 100.0,
        rm["critical_hit_ratio"].mean() * 100.0,
        (rm["pcb_hit_ratio"] >= 0.80).mean() * 100.0,
    ]
    s_vals = [
        sm["pcb_hit_ratio"].mean() * 100.0,
        sm["critical_hit_ratio"].mean() * 100.0,
        (sm["pcb_hit_ratio"] >= 0.80).mean() * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, r_vals, w, label="Random v2", color="#64748b")
    b2 = axes[0].bar(x + w / 2, s_vals, w, label="Structure-Guided", color="#0ea5e9")
    axes[0].set_ylim(0, 115)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=10)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Spatial Placement Quality", fontweight="bold")
    axes[0].legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # 2. Defect mask area distribution (% of image)
    axes[1].hist(rm["mask_area_pct"], bins=15, alpha=0.65, label="Random v2", color="#64748b")
    axes[1].hist(sm["mask_area_pct"], bins=15, alpha=0.70, label="Structure-Guided", color="#0ea5e9")
    axes[1].axvline(0.20, color="#dc2626", linestyle="--", linewidth=1.5, label="Real median (0.20%)")
    axes[1].set_xlabel("Defect Mask Area (% of image)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Mask Area Distribution", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    # 3. Structure-Guided defect type balance
    vc = sm["defect_type"].value_counts().sort_values()
    axes[2].barh(vc.index, vc.values, color="#0284c7")
    axes[2].set_xlabel("Sample Count")
    axes[2].set_title("Structure-Guided Defect Types", fontweight="bold")
    for idx, val in enumerate(vc.values):
        axes[2].text(val + 0.2, idx, str(val), va="center", fontsize=8.5)

    plt.suptitle("Quantitative Comparison: Random v2 vs Structure-Guided Synthesis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create visualization grids comparing synthetic defect generators.")
    parser.add_argument("--out-root", type=Path, default=Path("synthetic_defects"))
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()

    rand_dir = args.out_root / "random_v2"
    struct_dir = args.out_root / "structure_guided"
    vis_dir = args.out_root / "visualizations"

    make_structure_grid(struct_dir, vis_dir / "structure_detection_grid.png", count=8)
    make_side_by_side_grid(rand_dir, struct_dir, vis_dir / "random_vs_structure_grid.png", count=args.count)
    make_metrics_chart(rand_dir, struct_dir, vis_dir / "region_hit_comparison.png")
    print(f"Saved visualization grids to {vis_dir}")


if __name__ == "__main__":
    main()
