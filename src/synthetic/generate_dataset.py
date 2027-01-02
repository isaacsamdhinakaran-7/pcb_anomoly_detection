"""Phase 2: Reproducible batch generator for Random vs Structure-Guided synthetic PCB defects.

Generates paired outputs STRICTLY from a normal training manifest (zero real anomaly leakage):
- `synthetic_defects/random_v2/{images,masks,metadata.csv}`
- `synthetic_defects/structure_guided/{images,masks,rois,metadata.csv}`

Also computes objective placement statistics (PCB hit ratio, critical ROI hit ratio,
mask area distribution) and writes `generation_summary.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .defect_generators import generate_random_defect, generate_structure_guided_defect
from .pcb_structure import detect_pcb_structure, render_structure_overlay


def _select_sample_indices(
    visa_root: Path,
    normal_paths: list[str],
    num_samples: int,
    rng: np.random.Generator,
    sample_strategy: str = "sequential",
) -> list[int]:
    """Select normal image indices reproducibly without touching any anomaly data."""
    n = len(normal_paths)
    if sample_strategy == "sequential":
        return [i % n if num_samples <= n else int(rng.integers(0, n)) for i in range(num_samples)]

    if sample_strategy == "shuffled":
        perm = rng.permutation(n).tolist()
        if num_samples <= n:
            return perm[:num_samples]
        return [perm[i % n] for i in range(num_samples)]

    if sample_strategy == "balanced_orientation":
        top_idx, bot_idx = [], []
        for idx, rel in enumerate(normal_paths):
            bgr = cv2.imread(str(visa_root / rel))
            if bgr is None:
                continue
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (256, 192), interpolation=cv2.INTER_AREA)
            side = detect_pcb_structure(small).pin_side
            if side == "bottom":
                bot_idx.append(idx)
            else:
                top_idx.append(idx)
        rng.shuffle(top_idx)
        rng.shuffle(bot_idx)
        if not bot_idx or not top_idx:
            return _select_sample_indices(visa_root, normal_paths, num_samples, rng, "shuffled")
        chosen = []
        ti = bi = 0
        for step in range(num_samples):
            if step % 2 == 0:
                chosen.append(top_idx[ti % len(top_idx)])
                ti += 1
            else:
                chosen.append(bot_idx[bi % len(bot_idx)])
                bi += 1
        return chosen

    raise ValueError(f"Unsupported sample_strategy: {sample_strategy}")


def generate_batch(
    visa_root: Path,
    manifest_path: Path,
    out_root: Path,
    mode: str,
    num_samples: int,
    seed: int = 42,
    save_size: tuple[int, int] | None = (512, 384),
    save_roi_overlays: bool = True,
    sample_strategy: str = "sequential",
) -> dict:
    """Generate a reproducible batch of synthetic PCB defect image-mask pairs."""
    if mode not in {"random_v2", "structure_guided"}:
        raise ValueError(f"Unsupported mode: {mode}")

    df = pd.read_csv(manifest_path)
    if "is_anomaly" in df.columns and int(df["is_anomaly"].sum()) > 0:
        raise ValueError("LEAKAGE BLOCKED: Synthetic generation manifest contains real anomalies!")

    normal_paths = df["image"].astype(str).tolist()
    if len(normal_paths) == 0:
        raise ValueError(f"No normal images found in {manifest_path}")

    mode_dir = out_root / mode
    img_dir = mode_dir / "images"
    mask_dir = mode_dir / "masks"
    roi_dir = mode_dir / "rois"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if mode == "structure_guided" and save_roi_overlays:
        roi_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    selected_indices = _select_sample_indices(visa_root, normal_paths, num_samples, rng, sample_strategy=sample_strategy)
    records = []

    for i in tqdm(range(num_samples), desc=f"Generating {mode}"):
        base_idx = selected_indices[i]
        alt_idx = int(rng.integers(0, len(normal_paths)))
        if alt_idx == base_idx and len(normal_paths) > 1:
            alt_idx = (alt_idx + 1) % len(normal_paths)

        rel_base = normal_paths[base_idx]
        rel_alt = normal_paths[alt_idx]

        base_bgr = cv2.imread(str(visa_root / rel_base))
        alt_bgr = cv2.imread(str(visa_root / rel_alt))
        if base_bgr is None:
            raise FileNotFoundError(f"Could not read image: {visa_root / rel_base}")

        base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
        alt_rgb = cv2.cvtColor(alt_bgr, cv2.COLOR_BGR2RGB) if alt_bgr is not None else None

        if save_size is not None:
            # save_size = (width, height) preserves ~4:3 VisA pcb1 aspect ratio (1404x1070 -> 512x384)
            base_rgb = cv2.resize(base_rgb, save_size, interpolation=cv2.INTER_AREA)
            if alt_rgb is not None:
                alt_rgb = cv2.resize(alt_rgb, save_size, interpolation=cv2.INTER_AREA)

        structure = detect_pcb_structure(base_rgb)

        if mode == "random_v2":
            syn_rgb, mask, meta = generate_random_defect(base_rgb, structure, rng, alt_rgb=alt_rgb)
        else:
            syn_rgb, mask, meta = generate_structure_guided_defect(base_rgb, structure, rng, alt_rgb=alt_rgb)

        stem = f"{i:04d}"
        img_out = img_dir / f"syn_{stem}.png"
        mask_out = mask_dir / f"mask_{stem}.png"
        cv2.imwrite(str(img_out), cv2.cvtColor(syn_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_out), mask)

        if mode == "structure_guided" and save_roi_overlays and i < 24:
            overlay = render_structure_overlay(base_rgb, structure)
            cv2.imwrite(str(roi_dir / f"roi_{stem}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        rec = {
            "sample_id": stem,
            "base_image": rel_base,
            "synthetic_image": img_out.relative_to(out_root.parent).as_posix() if out_root.parent in img_out.parents else img_out.as_posix(),
            "synthetic_mask": mask_out.relative_to(out_root.parent).as_posix() if out_root.parent in mask_out.parents else mask_out.as_posix(),
            "width": int(syn_rgb.shape[1]),
            "height": int(syn_rgb.shape[0]),
            "seed": seed,
            **meta,
        }
        records.append(rec)

    meta_df = pd.DataFrame(records)
    meta_csv = mode_dir / "metadata.csv"
    meta_df.to_csv(meta_csv, index=False)

    summary = {
        "mode": mode,
        "manifest": manifest_path.as_posix(),
        "sample_strategy": sample_strategy,
        "num_samples": int(len(meta_df)),
        "seed": seed,
        "resolution": list(save_size) if save_size is not None else "native",
        "defect_type_counts": meta_df["defect_type"].value_counts().to_dict(),
        "target_region_counts": meta_df["target_region"].value_counts().to_dict(),
        "mean_mask_area_pct": round(float(meta_df["mask_area_pct"].mean()), 4),
        "median_mask_area_pct": round(float(meta_df["mask_area_pct"].median()), 4),
        "mean_pcb_hit_ratio": round(float(meta_df["pcb_hit_ratio"].mean()), 4),
        "pct_samples_mostly_on_pcb_ge_80": round(float((meta_df["pcb_hit_ratio"] >= 0.80).mean() * 100.0), 2),
        "pct_samples_zero_pcb_hit": round(float((meta_df["pcb_hit_ratio"] == 0.0).mean() * 100.0), 2),
        "mean_critical_hit_ratio": round(float(meta_df["critical_hit_ratio"].mean()), 4),
        "empty_masks": int((meta_df["mask_area_px"] == 0).sum()),
    }
    (mode_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic PCB defect datasets.")
    parser.add_argument("--visa-root", type=Path, default=Path("dataset/Visa_20220922"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/train_100.csv"))
    parser.add_argument("--out-root", type=Path, default=Path("synthetic_defects"))
    parser.add_argument("--mode", choices=["random_v2", "structure_guided", "both"], default="both")
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--native-res", action="store_true")
    parser.add_argument(
        "--sample-strategy",
        choices=["sequential", "shuffled", "balanced_orientation"],
        default="sequential",
        help="Sampling strategy over normal images (balanced_orientation interleaves pins_top & pins_bottom).",
    )
    args = parser.parse_args()

    save_size = None if args.native_res else (args.width, args.height)
    modes = ["random_v2", "structure_guided"] if args.mode == "both" else [args.mode]

    results = {}
    for m in modes:
        results[m] = generate_batch(
            visa_root=args.visa_root,
            manifest_path=args.manifest,
            out_root=args.out_root,
            mode=m,
            num_samples=args.num_samples,
            seed=args.seed,
            save_size=save_size,
            sample_strategy=args.sample_strategy,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
