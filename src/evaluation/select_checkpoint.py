"""Reusable frozen synthetic-validation checkpoint selector for DRAEM (Phase 4–6).

Implements `draem_synthetic_val_checkpoint_selection_v1`:
- Uses ONLY the frozen shared synthetic validation benchmark built from `manifests/val.csv`
  (100 clean + 100 random_v2 + 100 structure_guided). ZERO access to `manifests/test.csv`.
- Evaluates common periodic checkpoints (epochs 5, 10, ..., 40) + original `best.pt` separately.
- Computes per-strategy (random_v2 & structure_guided) Image AUROC, Pixel AUROC, Pixel AP,
  and recall at clean-calibrated thresholds (`img_q=0.95`, `px_q=0.995`).
- Enforces strict eligibility gates (rejects NaN/Inf, constant/underflow-collapsed, degenerate
  calibration, or non-discriminative checkpoints).
- Primary selection metric: macro-average Pixel AP across both synthetic strategies.
  Tie-breakers: macro Image AUROC -> earliest epoch.
- Saves selected eligible checkpoint as `best_validated.pt` (NEVER overwrites `best.pt`/`latest.pt`).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.draem import DRAEM, SSIMLoss


class SyntheticValBenchmarkDataset(Dataset):
    def __init__(self, bench_dir: Path):
        self.bench_dir = Path(bench_dir)
        self.df = pd.read_csv(self.bench_dir / "manifest.csv")
        self.df["mask"] = self.df["mask"].fillna("")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        bgr = cv2.imread(str(self.bench_dir / str(row["image"])))
        if bgr is None:
            raise FileNotFoundError(f"Missing benchmark image: {self.bench_dir / str(row['image'])}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        mrel = str(row["mask"]).strip()
        if mrel:
            m = cv2.imread(str(self.bench_dir / mrel), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(f"Missing benchmark mask: {self.bench_dir / mrel}")
            mask = (m > 0).astype(np.uint8)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)

        return {
            "image": img_t,
            "mask": torch.from_numpy(mask).unsqueeze(0),
            "source_type": str(row["source_type"]),
            "is_anomaly": int(row["is_anomaly"]),
            "defect_type": str(row["defect_type"]),
            "sample_id": str(row["sample_id"]),
        }


def _evaluate_checkpoint(
    model: DRAEM,
    loader: DataLoader,
    device: torch.device,
    img_q: float = 0.95,
    px_q: float = 0.995,
) -> tuple[dict, dict]:
    """Run eval-mode inference across all 300 benchmark images and compute full diagnostic metrics."""
    model.eval()
    l2_fn = nn.MSELoss()
    ssim_fn = SSIMLoss()

    sources, labels, scores_l, maps_l, masks_l, logit_diffs_l, exact_zero_clean = [], [], [], [], [], [], []
    clean_recon_l2_sum = 0.0
    clean_recon_ssim_sum = 0.0
    clean_batches = 0
    nan_inf_count = 0
    infer_s = 0.0
    sample_rgbs = {}

    for batch in loader:
        imgs = batch["image"].to(device)
        src = list(batch["source_type"])
        lbl = batch["is_anomaly"].numpy()
        msk = batch["mask"].squeeze(1).numpy()

        t0 = time.perf_counter()
        with torch.no_grad():
            recon, logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)[:, 1]
            # Exact same scoring rule as DRAEM.predict_anomaly_map()
            amaps_t = torch.nn.functional.avg_pool2d(probs.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)
            img_scores_t = amaps_t.flatten(1).max(dim=1).values
            ldiff = (logits[:, 1].float() - logits[:, 0].float())
        torch.cuda.synchronize()
        infer_s += time.perf_counter() - t0

        amaps = amaps_t.cpu().numpy()
        sc = img_scores_t.cpu().numpy()
        ld = ldiff.cpu().numpy()
        pr = probs.cpu().numpy()

        if not (np.isfinite(amaps).all() and np.isfinite(sc).all() and np.isfinite(ld).all()):
            nan_inf_count += 1

        # Clean reconstruction loss
        clean_idx = [i for i, s in enumerate(src) if s == "clean"]
        if clean_idx:
            ci = torch.tensor(clean_idx, device=device)
            l2v = float(l2_fn(recon[ci].float(), imgs[ci].float()).item())
            ssv = float(ssim_fn(recon[ci], imgs[ci]).item())
            if not (np.isfinite(l2v) and np.isfinite(ssv)):
                nan_inf_count += 1
            clean_recon_l2_sum += l2v
            clean_recon_ssim_sum += ssv
            clean_batches += 1
            exact_zero_clean.append(pr[clean_idx] == 0.0)

        for i in range(len(src)):
            sid = str(batch["sample_id"][i])
            if sid in {"clean_0000", "random_v2_0000", "structure_guided_0000", "clean_0078", "random_v2_0078", "structure_guided_0078"}:
                arr = batch["image"][i].permute(1, 2, 0).numpy()
                sample_rgbs[sid] = (np.clip(arr * 255.0, 0, 255).astype(np.uint8), msk[i], amaps[i], float(sc[i]), str(batch["defect_type"][i]))

        sources.extend(src)
        labels.append(lbl)
        scores_l.append(sc)
        maps_l.append(amaps)
        masks_l.append(msk)
        logit_diffs_l.append(ld)

    sources_arr = np.asarray(sources)
    labels_arr = np.concatenate(labels)
    scores_arr = np.concatenate(scores_l)
    maps_arr = np.concatenate(maps_l)
    masks_arr = np.concatenate(masks_l)
    ld_arr = np.concatenate(logit_diffs_l)

    c_mask = sources_arr == "clean"
    r_mask = sources_arr == "random_v2"
    s_mask = sources_arr == "structure_guided"
    syn_mask = r_mask | s_mask

    c_scores = scores_arr[c_mask]
    c_maps = maps_arr[c_mask]
    c_ld = ld_arr[c_mask]
    c_zero_frac = float(np.concatenate(exact_zero_clean).mean()) if exact_zero_clean else 1.0

    # Clean-only threshold calibration (ZERO anomaly data used for thresholds!)
    img_thr = float(np.quantile(c_scores, img_q))
    px_thr = float(np.quantile(c_maps.reshape(-1), px_q))
    c_eq_img_thr_frac = float(np.mean(c_scores == img_thr))
    c_img_fp_rate_ge = float(np.mean(c_scores >= img_thr))
    c_img_fp_rate_gt = float(np.mean(c_scores > img_thr))
    c_px_fp_rate_ge = float(np.mean(c_maps >= px_thr))

    # Border diagnostics on clean maps
    interior = c_maps[:, 8:-8, 8:-8]
    bot_mean = float(c_maps[:, -1, :].mean())
    top_mean = float(c_maps[:, 0, :].mean())
    int_mean = float(interior.mean())
    border_ratio = float(bot_mean / max(int_mean, 1e-8))

    # Per-strategy synthetic metrics (each compared against the identical 100 clean val images)
    strat_metrics = {}
    for name, sm in [("random_v2", r_mask), ("structure_guided", s_mask)]:
        sel = c_mask | sm
        y_img = labels_arr[sel]
        s_img = scores_arr[sel]
        y_px = masks_arr[sel].reshape(-1)
        s_px = maps_arr[sel].reshape(-1)

        if nan_inf_count == 0 and np.unique(y_img).size > 1:
            img_auroc = float(roc_auc_score(y_img, s_img))
            px_auroc = float(roc_auc_score(y_px, s_px))
            px_ap = float(average_precision_score(y_px, s_px))
        else:
            img_auroc = px_auroc = px_ap = float("nan")

        syn_img_rec = float(np.mean(scores_arr[sm] >= img_thr))
        syn_px_pos = maps_arr[sm][masks_arr[sm] > 0]
        syn_px_rec = float(np.mean(syn_px_pos >= px_thr)) if syn_px_pos.size > 0 else 0.0

        strat_metrics[name] = {
            "image_auroc": round(img_auroc, 4) if np.isfinite(img_auroc) else None,
            "pixel_auroc": round(px_auroc, 4) if np.isfinite(px_auroc) else None,
            "pixel_ap": round(px_ap, 4) if np.isfinite(px_ap) else None,
            "image_recall_at_clean_thr": round(syn_img_rec, 4),
            "pixel_recall_at_clean_thr": round(syn_px_rec, 4),
            "syn_score_mean": round(float(scores_arr[sm].mean()), 6),
            "syn_score_median": round(float(np.median(scores_arr[sm])), 6),
        }

    def _safe_macro(key: str):
        v1 = strat_metrics["random_v2"][key]
        v2 = strat_metrics["structure_guided"][key]
        if v1 is None or v2 is None:
            return None
        return round(0.5 * (v1 + v2), 4)

    syn_map_max_median = float(np.median(maps_arr[syn_mask].max(axis=(1, 2))))
    clean_score_std = float(c_scores.std())
    clean_map_std = float(c_maps.std())
    clean_p0 = float(c_scores.min())
    clean_p95 = float(np.percentile(c_scores, 95))

    macro_px_ap = _safe_macro("pixel_ap")
    macro_img_auroc = _safe_macro("image_auroc")
    macro_px_auroc = _safe_macro("pixel_auroc")

    # Strict eligibility gates from FROZEN_SELECTION_PROTOCOL.json
    reasons = []
    if nan_inf_count > 0:
        reasons.append(f"non_finite({nan_inf_count})")
    if clean_score_std <= 1e-4:
        reasons.append(f"constant_clean_scores(std={clean_score_std:.2e})")
    if clean_map_std <= 1e-4:
        reasons.append(f"constant_clean_maps(std={clean_map_std:.2e})")
    if c_zero_frac >= 0.90:
        reasons.append(f"exact_zero_underflow({c_zero_frac:.4f})")
    if syn_map_max_median <= 1e-3:
        reasons.append(f"dead_syn_response(med_max={syn_map_max_median:.2e})")
    if img_thr <= 0.0 or px_thr <= 0.0 or clean_p95 <= clean_p0:
        reasons.append(f"degenerate_calibration(img_thr={img_thr:.6f},px_thr={px_thr:.6f})")
    if c_eq_img_thr_frac > 0.20:
        reasons.append(f"excessive_score_ties_at_thr({c_eq_img_thr_frac:.2f})")
    if macro_img_auroc is None or macro_img_auroc < 0.55:
        reasons.append(f"non_discriminative_img_auroc({macro_img_auroc})")
    if macro_px_auroc is None or macro_px_auroc < 0.55:
        reasons.append(f"non_discriminative_px_auroc({macro_px_auroc})")

    metrics = {
        "eligible": len(reasons) == 0,
        "rejection_reasons": reasons,
        "macro_pixel_ap": macro_px_ap,
        "macro_image_auroc": macro_img_auroc,
        "macro_pixel_auroc": macro_px_auroc,
        "macro_image_recall_at_clean_thr": _safe_macro("image_recall_at_clean_thr"),
        "macro_pixel_recall_at_clean_thr": _safe_macro("pixel_recall_at_clean_thr"),
        "random_v2": strat_metrics["random_v2"],
        "structure_guided": strat_metrics["structure_guided"],
        "clean_calibration": {
            "image_threshold": round(img_thr, 6),
            "pixel_threshold": round(px_thr, 6),
            "score_min": round(clean_p0, 6),
            "score_mean": round(float(c_scores.mean()), 6),
            "score_std": round(clean_score_std, 6),
            "score_p50": round(float(np.median(c_scores)), 6),
            "score_p95": round(clean_p95, 6),
            "score_max": round(float(c_scores.max()), 6),
            "map_pixel_std": round(clean_map_std, 6),
            "img_fp_rate_ge": round(c_img_fp_rate_ge, 4),
            "img_fp_rate_gt": round(c_img_fp_rate_gt, 4),
            "img_eq_thr_frac": round(c_eq_img_thr_frac, 4),
            "px_fp_rate_ge": round(c_px_fp_rate_ge, 4),
        },
        "diagnostics": {
            "clean_recon_l2": round(clean_recon_l2_sum / max(1, clean_batches), 5),
            "clean_recon_ssim": round(clean_recon_ssim_sum / max(1, clean_batches), 5),
            "clean_logit_diff_min": round(float(c_ld.min()), 2),
            "clean_logit_diff_mean": round(float(c_ld.mean()), 2),
            "clean_logit_diff_max": round(float(c_ld.max()), 2),
            "clean_exact_zero_prob_frac": round(c_zero_frac, 6),
            "syn_map_max_median": round(syn_map_max_median, 6),
            "bottom_row_mean": round(bot_mean, 6),
            "top_row_mean": round(top_mean, 6),
            "interior_mean": round(int_mean, 6),
            "bottom_to_interior_ratio": round(border_ratio, 2),
            "nan_inf_count": nan_inf_count,
            "mean_inference_ms_per_image": round(1000.0 * infer_s / len(sources_arr), 2),
        },
    }
    return metrics, sample_rgbs


def _save_comparison_heatmaps(
    sample_rgbs: dict,
    out_path: Path,
    title: str,
) -> None:
    keys = ["clean_0000", "random_v2_0000", "structure_guided_0000", "clean_0078", "random_v2_0078", "structure_guided_0078"]
    present = [k for k in keys if k in sample_rgbs]
    if not present:
        return
    all_maps = np.concatenate([sample_rgbs[k][2].ravel() for k in present])
    vmax = max(float(np.percentile(all_maps, 99.7)), 1e-4)

    fig, axes = plt.subplots(len(present), 4, figsize=(14, 2.9 * len(present)))
    if len(present) == 1:
        axes = axes[None, :]
    for j, h in enumerate(["Input PCB (val)", "Synthetic GT Mask", "Pred Heatmap", "Overlay"]):
        axes[0, j].set_title(h, fontsize=10.5, fontweight="bold")

    for i, k in enumerate(present):
        rgb, gt, amap, sc, dt = sample_rgbs[k]
        pm = np.clip(amap / vmax, 0.0, 1.0)
        heat = cv2.cvtColor(cv2.applyColorMap((pm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_ylabel(f"{k}\n({dt})\nscore={sc:.4f}", fontsize=8.0, fontweight="bold")
        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].imshow(pm, cmap="jet", vmin=0, vmax=1)
        axes[i, 3].imshow(overlay)
        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.suptitle(f"{title} (vmax={vmax:.4f})", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def select_for_experiment(
    exp_dir: Path,
    bench_dir: Path,
    diag_out_dir: Path,
    save_selected: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SyntheticValBenchmarkDataset(bench_dir)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    cfg = yaml.safe_load((exp_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    model = DRAEM(
        base_width_recon=int(cfg["model"]["base_width_recon"]),
        base_width_disc=int(cfg["model"]["base_width_disc"]),
    ).to(device)

    common_names = [f"epoch_{e:03d}.pt" for e in range(5, 45, 5)]
    candidates = [n for n in common_names if (exp_dir / n).is_file()]
    eval_list = candidates + (["best.pt"] if (exp_dir / "best.pt").is_file() else [])

    exp_diag_dir = diag_out_dir / exp_dir.name
    exp_diag_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    samples_cache = {}
    print(f"\n=== EVALUATING {exp_dir.name} ({len(candidates)} periodic + best.pt) ===", flush=True)
    for name in eval_list:
        ck_path = exp_dir / name
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        ep = int(ck["epoch"]) + 1
        metrics, s_rgbs = _evaluate_checkpoint(model, loader, device)
        metrics["checkpoint"] = name
        metrics["epoch"] = ep
        metrics["is_original_best_only"] = (name == "best.pt")
        results[name] = metrics
        samples_cache[name] = s_rgbs

        status = "ELIGIBLE" if metrics["eligible"] else f"REJECT({';'.join(metrics['rejection_reasons'])})"
        print(
            f"  {name:12s} (ep {ep:02d}) | macro_px_AP={str(metrics['macro_pixel_ap']):>6s} | macro_img_AUROC={str(metrics['macro_image_auroc']):>6s} "
            f"| r_pxAP={str(metrics['random_v2']['pixel_ap']):>6s} sg_pxAP={str(metrics['structure_guided']['pixel_ap']):>6s} "
            f"| clean_mean={metrics['clean_calibration']['score_mean']:.4f} zero={metrics['diagnostics']['clean_exact_zero_prob_frac']:.4f} "
            f"| {status}",
            flush=True,
        )

    # Apply frozen selection rule strictly over common periodic checkpoints!
    eligible = [results[n] for n in candidates if results[n]["eligible"]]
    if eligible:
        eligible.sort(
            key=lambda m: (
                -float(m["macro_pixel_ap"]),
                -float(m["macro_image_auroc"]),
                int(m["epoch"]),
            )
        )
        winner = eligible[0]
        selected_name = winner["checkpoint"]
    else:
        winner = None
        selected_name = None

    # Save diagnostic heatmap grids for original best.pt and newly selected checkpoint
    if "best.pt" in samples_cache:
        _save_comparison_heatmaps(
            samples_cache["best.pt"],
            exp_diag_dir / "original_best_synthetic_val_heatmaps.png",
            f"{exp_dir.name} — ORIGINAL best.pt (Ep {results['best.pt']['epoch']})",
        )
    if selected_name is not None:
        _save_comparison_heatmaps(
            samples_cache[selected_name],
            exp_diag_dir / "best_validated_synthetic_val_heatmaps.png",
            f"{exp_dir.name} — SELECTED best_validated.pt ({selected_name}, Ep {winner['epoch']})",
        )

    # Save newly selected checkpoint separately as best_validated.pt (NEVER overwrite best.pt / latest.pt!)
    saved_path = None
    if save_selected and selected_name is not None:
        ck_src = torch.load(exp_dir / selected_name, map_location="cpu", weights_only=False)
        ck_out = copy.deepcopy(ck_src)
        ck_out["selection_protocol"] = "draem_synthetic_val_checkpoint_selection_v1"
        ck_out["selection_source_checkpoint"] = selected_name
        ck_out["selection_metrics"] = winner
        saved_path = exp_dir / "best_validated.pt"
        torch.save(ck_out, saved_path)

        # Verify reloaded inference matches cleanly
        reloaded = torch.load(saved_path, map_location=device, weights_only=False)
        model.load_state_dict(reloaded["model_state_dict"])
        model.eval()
        with torch.no_grad():
            dummy_batch = next(iter(loader))["image"].to(device)
            am, sc = model.predict_anomaly_map(dummy_batch)
            assert torch.isfinite(am).all().item() and torch.isfinite(sc).all().item()

    summary = {
        "experiment": exp_dir.name,
        "protocol": "draem_synthetic_val_checkpoint_selection_v1",
        "benchmark_dir": str(bench_dir),
        "held_out_test_used": False,
        "original_best": results.get("best.pt"),
        "eligible_count": len(eligible),
        "total_periodic_candidates": len(candidates),
        "selected_checkpoint": selected_name,
        "selected_epoch": winner["epoch"] if winner else None,
        "selected_metrics": winner,
        "saved_best_validated_path": str(saved_path) if saved_path else None,
        "all_evaluations": results,
    }
    (exp_diag_dir / "selection_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Select best non-degenerate DRAEM checkpoint on frozen synthetic val benchmark.")
    parser.add_argument("--exp-dirs", nargs="+", required=True)
    parser.add_argument("--bench-dir", type=Path, default=Path("results/diagnostics/checkpoint_selection/synthetic_val_benchmark"))
    parser.add_argument("--diag-out-dir", type=Path, default=Path("results/diagnostics/checkpoint_selection"))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    all_summaries = {}
    for ed in args.exp_dirs:
        p = Path(ed)
        s = select_for_experiment(p, args.bench_dir, args.diag_out_dir, save_selected=not args.no_save)
        all_summaries[p.name] = {
            "eligible_count": s["eligible_count"],
            "original_best_epoch": s["original_best"]["epoch"] if s["original_best"] else None,
            "original_best_eligible": s["original_best"]["eligible"] if s["original_best"] else None,
            "original_best_macro_px_ap": s["original_best"]["macro_pixel_ap"] if s["original_best"] else None,
            "selected_checkpoint": s["selected_checkpoint"],
            "selected_epoch": s["selected_epoch"],
            "selected_macro_px_ap": s["selected_metrics"]["macro_pixel_ap"] if s["selected_metrics"] else None,
            "selected_macro_img_auroc": s["selected_metrics"]["macro_image_auroc"] if s["selected_metrics"] else None,
            "saved_best_validated_path": s["saved_best_validated_path"],
        }

    (args.diag_out_dir / "retrospective_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print("\n=== RETROSPECTIVE SUMMARY ===")
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
