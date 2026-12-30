"""Phase 5: Unified evaluator for DRAEM (Random), DRAEM (Structure-Guided), and PatchCore.

Key scientific safeguards:
- Validation-only threshold selection (ZERO test leakage!):
    * If `val_manifest` is normal-only (default `manifests/val.csv`), thresholds are calibrated
      from empirical quantiles of normal validation scores (`img_q=0.95`, `px_q=0.995`).
    * If `val_manifest` contains BOTH normal and anomalous images, thresholds maximize F1
      strictly on the validation split.
    * Test labels (`manifests/test.csv`) NEVER influence threshold selection.
- Ground-truth masks are ALWAYS binarized with `(mask > 0)` (VisA uses instance IDs `[0..4]`).
- Reports BOTH image-level and pixel-level AUROC, Precision, Recall, F1, IoU, Dice,
  Confusion Matrices (counts + saved PNG), and AUPRO@0.30 (Per-Region Overlap).
- Keeps `validation_calibration` and `test_evaluation` strictly separate in output JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.ndimage import label as cc_label
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.draem import DRAEM
from ..models.draem_dataset import PCBManifestDataset
from ..models.patchcore import PatchCore


def _binary_classification_stats(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    yt = (y_true > 0).astype(np.uint8)
    yp = (y_score >= threshold).astype(np.uint8)

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = tp / float(tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    dice = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def calibrate_thresholds_from_validation(
    val_labels: np.ndarray,
    val_scores: np.ndarray,
    val_masks: np.ndarray,
    val_maps: np.ndarray,
    img_quantile: float = 0.95,
    px_quantile: float = 0.995,
) -> dict:
    """Select image & pixel thresholds STRICTLY from validation data (never touches test set)."""
    has_both_classes = len(np.unique(val_labels)) > 1

    if has_both_classes:
        # Labeled validation split: choose optimal F1 strictly on validation
        p, r, thr = precision_recall_curve(val_labels, val_scores)
        f1 = (2 * p * r) / (p + r + 1e-8)
        best_i = int(np.argmax(f1[:-1])) if len(thr) > 0 else 0
        img_threshold = float(thr[best_i]) if len(thr) > 0 else 0.5

        ym = (val_masks.reshape(-1) > 0).astype(np.uint8)
        ys = val_maps.reshape(-1).astype(np.float32)
        pp, pr, pthr = precision_recall_curve(ym, ys)
        pf1 = (2 * pp * pr) / (pp + pr + 1e-8)
        pbest_i = int(np.argmax(pf1[:-1])) if len(pthr) > 0 else 0
        px_threshold = float(pthr[pbest_i]) if len(pthr) > 0 else 0.5
        method = "labeled_validation_max_f1"
    else:
        # Normal-only validation split (standard VisA 1-class setup): empirical normal quantiles
        img_threshold = float(np.quantile(val_scores, img_quantile))
        px_threshold = float(np.quantile(val_maps.reshape(-1), px_quantile))
        method = f"normal_only_validation_quantile(img_q={img_quantile},px_q={px_quantile})"

    val_normal_fp_rate = float(np.mean(val_scores[val_labels == 0] >= img_threshold)) if np.any(val_labels == 0) else None
    val_px_fp_rate = float(np.mean(val_maps[val_labels == 0] >= px_threshold)) if np.any(val_labels == 0) else None

    return {
        "method": method,
        "num_val_images": int(len(val_labels)),
        "num_val_normal": int((val_labels == 0).sum()),
        "num_val_anomaly": int((val_labels == 1).sum()),
        "image_threshold": round(img_threshold, 6),
        "pixel_threshold": round(px_threshold, 6),
        "val_normal_score_mean": round(float(val_scores[val_labels == 0].mean()), 6) if np.any(val_labels == 0) else None,
        "val_normal_score_std": round(float(val_scores[val_labels == 0].std()), 6) if np.any(val_labels == 0) else None,
        "val_normal_score_max": round(float(val_scores[val_labels == 0].max()), 6) if np.any(val_labels == 0) else None,
        "val_image_fp_rate_at_threshold": round(val_normal_fp_rate, 4) if val_normal_fp_rate is not None else None,
        "val_pixel_fp_rate_at_threshold": round(val_px_fp_rate, 4) if val_px_fp_rate is not None else None,
    }


def compute_aupro(
    px_masks: np.ndarray,
    px_maps: np.ndarray,
    fpr_limit: float = 0.30,
    num_thresholds: int = 80,
) -> float | None:
    """Compute Area Under the Per-Region Overlap (PRO) curve up to `fpr_limit`.

    Standard anomaly localization metric (MVTec AD / VisA) weighting small and large defect
    regions equally using connected components of `(gt_mask > 0)`.
    """
    gt_bin = (px_masks > 0).astype(np.uint8)
    neg_mask = gt_bin == 0
    num_neg = int(neg_mask.sum())
    if num_neg == 0 or int(gt_bin.sum()) == 0:
        return None

    # Pre-label connected defect regions per anomalous image
    regions = []  # list of (img_idx, region_bool_mask, region_area)
    for idx in range(gt_bin.shape[0]):
        if gt_bin[idx].sum() == 0:
            continue
        labeled, n_comp = cc_label(gt_bin[idx])
        for cid in range(1, n_comp + 1):
            rm = labeled == cid
            area = int(rm.sum())
            if area > 0:
                regions.append((idx, rm, float(area)))

    if not regions:
        return None

    min_s = float(px_maps.min())
    max_s = float(px_maps.max())
    if max_s <= min_s:
        return 0.0

    # Sweep thresholds high -> low so FPR increases from 0 -> 1
    thresholds = np.linspace(max_s, min_s, num_thresholds)
    neg_scores = px_maps[neg_mask]

    fprs = []
    pros = []
    for thr in thresholds:
        pred = px_maps >= thr
        fpr = float(np.sum(neg_scores >= thr)) / float(num_neg)
        overlaps = [float(np.sum(pred[img_idx][rm])) / area for img_idx, rm, area in regions]
        pro = float(np.mean(overlaps))
        fprs.append(fpr)
        pros.append(pro)
        if fpr >= fpr_limit:
            break

    fprs_arr = np.asarray(fprs, dtype=np.float64)
    pros_arr = np.asarray(pros, dtype=np.float64)

    # Ensure strictly covering [0, fpr_limit]
    if fprs_arr[0] > 0.0:
        fprs_arr = np.insert(fprs_arr, 0, 0.0)
        pros_arr = np.insert(pros_arr, 0, 0.0)
    if fprs_arr[-1] > fpr_limit:
        interp_pro = float(np.interp(fpr_limit, fprs_arr, pros_arr))
        keep = fprs_arr < fpr_limit
        fprs_arr = np.append(fprs_arr[keep], fpr_limit)
        pros_arr = np.append(pros_arr[keep], interp_pro)

    order = np.argsort(fprs_arr)
    area = float(np.trapezoid(pros_arr[order], fprs_arr[order]))
    return round(area / fpr_limit, 4)


def compute_test_metrics(
    img_labels: np.ndarray,
    img_scores: np.ndarray,
    px_masks: np.ndarray,
    px_maps: np.ndarray,
    image_threshold: float,
    pixel_threshold: float,
    compute_pro: bool = True,
) -> dict:
    """Compute held-out test metrics strictly using externally calibrated validation thresholds."""
    y_img = (img_labels > 0).astype(np.uint8)
    y_px = (px_masks > 0).astype(np.uint8)

    img_auroc = float(roc_auc_score(y_img, img_scores)) if len(np.unique(y_img)) > 1 else None
    px_auroc = float(roc_auc_score(y_px.reshape(-1), px_maps.reshape(-1))) if len(np.unique(y_px)) > 1 else None

    img_stats = _binary_classification_stats(y_img, img_scores, threshold=image_threshold)
    px_stats = _binary_classification_stats(y_px.reshape(-1), px_maps.reshape(-1), threshold=pixel_threshold)
    aupro_30 = compute_aupro(y_px, px_maps, fpr_limit=0.30) if compute_pro else None

    return {
        "image_auroc": round(img_auroc, 4) if img_auroc is not None else None,
        "image_precision": img_stats["precision"],
        "image_recall": img_stats["recall"],
        "image_f1": img_stats["f1"],
        "image_threshold_used": img_stats["threshold"],
        "image_confusion_matrix": img_stats["confusion_matrix"],
        "pixel_auroc": round(px_auroc, 4) if px_auroc is not None else None,
        "pixel_aupro_30": aupro_30,
        "pixel_precision": px_stats["precision"],
        "pixel_recall": px_stats["recall"],
        "pixel_f1": px_stats["f1"],
        "pixel_iou": px_stats["iou"],
        "pixel_dice": px_stats["dice"],
        "pixel_threshold_used": px_stats["threshold"],
        "pixel_confusion_matrix": px_stats["confusion_matrix"],
    }


def _save_confusion_matrices(img_cm: dict, px_cm: dict, out_path: Path, model_title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    specs = [
        (axes[0], img_cm, "Image-Level Confusion Matrix (counts)", "d"),
        (axes[1], px_cm, "Pixel-Level Confusion Matrix (counts)", "d"),
    ]
    for ax, cm, title, _ in specs:
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        row_norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Anomaly"])
        ax.set_yticklabels(["True Normal", "True Anomaly"])
        ax.set_title(title, fontsize=11, fontweight="bold")
        for r in range(2):
            for c in range(2):
                txt_color = "white" if row_norm[r, c] > 0.55 else "black"
                ax.text(
                    c, r, f"{mat[r, c]:,}\n({row_norm[r, c] * 100:.1f}%)",
                    ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold",
                )

    plt.suptitle(f"{model_title} — Test Confusion Matrices (Val-Calibrated Thresholds)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_heatmap_grid(
    images_rgb: list[np.ndarray],
    gt_masks: list[np.ndarray],
    pred_maps: list[np.ndarray],
    titles: list[str],
    out_path: Path,
    model_title: str,
) -> None:
    n = len(images_rgb)
    if n == 0:
        return
    vmax = float(max(np.percentile(np.concatenate([m.ravel() for m in pred_maps]), 99.5), 1e-5))

    fig, axes = plt.subplots(n, 4, figsize=(14, 3.0 * n))
    if n == 1:
        axes = axes[None, :]
    headers = ["Input PCB", "Real GT Mask", "Predicted Heatmap", "Heatmap Overlay"]
    for j, h in enumerate(headers):
        axes[0, j].set_title(h, fontsize=10.5, fontweight="bold")

    for i in range(n):
        img = images_rgb[i]
        gt = (gt_masks[i] > 0).astype(np.uint8)
        pm = np.clip(pred_maps[i] / vmax, 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((pm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        overlay = (0.55 * img + 0.45 * heat_rgb).astype(np.uint8)

        axes[i, 0].imshow(img)
        axes[i, 0].set_ylabel(titles[i], fontsize=9, fontweight="bold")
        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].imshow(pm, cmap="jet", vmin=0, vmax=1)
        axes[i, 3].imshow(overlay)
        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    plt.suptitle(f"{model_title} — Held-Out Real Test Heatmaps", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _run_inference(model, loader, is_patchcore: bool, device: torch.device, desc: str, collect_vis: bool = False, max_vis: int = 6):
    all_labels, all_scores = [], []
    all_masks, all_maps = [], []
    vis_imgs, vis_gts, vis_maps, vis_titles = [], [], [], []
    seen_types = set()
    total_infer_s = 0.0
    total_imgs = 0

    for batch in tqdm(loader, desc=desc):
        imgs = batch["image"]
        masks = (batch["mask"].squeeze(1).numpy() > 0).astype(np.uint8)
        labels = batch["label"].numpy()
        defect_types = batch["defect_type"]

        t0 = time.perf_counter()
        if is_patchcore:
            amaps, scores = model.predict_batch(imgs, device=device)
        else:
            with torch.no_grad():
                amaps_t, scores_t = model.predict_anomaly_map(imgs.to(device))
            amaps = amaps_t.cpu().numpy()
            scores = scores_t.cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_s += time.perf_counter() - t0
        total_imgs += len(labels)

        all_labels.append(labels)
        all_scores.append(scores)
        all_masks.append(masks)
        all_maps.append(amaps)

        if collect_vis and len(vis_imgs) < max_vis:
            for i in range(len(labels)):
                dt = str(defect_types[i])
                if dt not in seen_types and len(vis_imgs) < max_vis:
                    seen_types.add(dt)
                    arr = imgs[i].permute(1, 2, 0).numpy()
                    if is_patchcore:
                        arr = arr * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                    rgb = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                    vis_imgs.append(rgb)
                    vis_gts.append(masks[i])
                    vis_maps.append(amaps[i])
                    vis_titles.append(f"{dt} (score={scores[i]:.3f})")

    return (
        np.concatenate(all_labels),
        np.concatenate(all_scores),
        np.concatenate(all_masks),
        np.concatenate(all_maps),
        total_infer_s,
        total_imgs,
        (vis_imgs, vis_gts, vis_maps, vis_titles),
    )


def evaluate_model(
    model_type: str,
    config_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    val_manifest_override: Path | None = None,
    test_manifest_override: Path | None = None,
    val_img_quantile: float = 0.95,
    val_px_quantile: float = 0.995,
    max_vis_samples: int = 6,
) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    img_size = tuple(data_cfg["img_size"])
    val_manifest = Path(val_manifest_override or data_cfg["val_manifest"])
    test_manifest = Path(test_manifest_override or data_cfg["test_manifest"])
    visa_root = Path(data_cfg["visa_root"])

    is_patchcore = model_type == "patchcore"
    val_ds = PCBManifestDataset(visa_root=visa_root, manifest_path=val_manifest, img_size=img_size, normalize_imagenet=is_patchcore)
    test_ds = PCBManifestDataset(visa_root=visa_root, manifest_path=test_manifest, img_size=img_size, normalize_imagenet=is_patchcore)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    ckpt_meta = {}
    if is_patchcore:
        mcfg = cfg["model"]
        model = PatchCore(
            backbone_name=mcfg["backbone"],
            layers=tuple(mcfg["layers"]),
            coreset_sampling_ratio=float(mcfg["coreset_sampling_ratio"]),
            num_neighbors=int(mcfg["num_neighbors"]),
            gaussian_sigma=float(mcfg["gaussian_sigma"]),
        )
        ckpt_meta = model.load_bank(checkpoint_path)
        model.to(device).eval()
    else:
        mcfg = cfg["model"]
        model = DRAEM(
            base_width_recon=int(mcfg["base_width_recon"]),
            base_width_disc=int(mcfg["base_width_disc"]),
        ).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        ckpt_meta = ckpt.get("metadata", {})
        if ckpt_meta.get("model_type") and ckpt_meta["model_type"] != "draem":
            raise ValueError(f"Checkpoint model_type mismatch: {ckpt_meta['model_type']} != draem")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

    model_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2)

    # Step 1: Calibrate thresholds STRICTLY on validation split (zero test leakage)
    v_labels, v_scores, v_masks, v_maps, _, _, _ = _run_inference(
        model, val_loader, is_patchcore, device, desc=f"Validating {cfg['experiment_name']}", collect_vis=False
    )
    val_calibration = calibrate_thresholds_from_validation(
        v_labels, v_scores, v_masks, v_maps, img_quantile=val_img_quantile, px_quantile=val_px_quantile
    )

    # Step 2: Evaluate held-out test set ONCE using fixed validation thresholds
    t_labels, t_scores, t_masks, t_maps, total_infer_s, total_imgs, vis_bundle = _run_inference(
        model, test_loader, is_patchcore, device, desc=f"Testing {cfg['experiment_name']}", collect_vis=True, max_vis=max_vis_samples
    )
    test_metrics = compute_test_metrics(
        t_labels, t_scores, t_masks, t_maps,
        image_threshold=val_calibration["image_threshold"],
        pixel_threshold=val_calibration["pixel_threshold"],
        compute_pro=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = str(cfg["experiment_name"])
    if ckpt_meta.get("train_manifest"):
        stem = Path(ckpt_meta["train_manifest"]).stem
        run_tag = f"{cfg['experiment_name']}_{stem}"

    heatmap_path = out_dir / f"{run_tag}_heatmaps.png"
    cm_path = out_dir / f"{run_tag}_confusion_matrix.png"
    metrics_path = out_dir / f"{run_tag}_metrics.json"

    _save_heatmap_grid(*vis_bundle, heatmap_path, model_title=run_tag)
    _save_confusion_matrices(
        test_metrics["image_confusion_matrix"],
        test_metrics["pixel_confusion_matrix"],
        cm_path,
        model_title=run_tag,
    )

    result = {
        "experiment_name": cfg["experiment_name"],
        "run_tag": run_tag,
        "model_type": model_type,
        "checkpoint": str(checkpoint_path),
        "checkpoint_metadata": ckpt_meta,
        "val_manifest": str(val_manifest),
        "test_manifest": str(test_manifest),
        "num_test_images": int(total_imgs),
        "num_test_normal": int((t_labels == 0).sum()),
        "num_test_anomaly": int((t_labels == 1).sum()),
        "model_size_mb": model_size_mb,
        "mean_inference_ms_per_image": round(1000.0 * total_infer_s / max(1, total_imgs), 2),
        "device": str(device),
        "validation_calibration": val_calibration,
        "test_evaluation": test_metrics,
        "artifacts": {
            "heatmap_grid": str(heatmap_path),
            "confusion_matrix": str(cm_path),
        },
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DRAEM or PatchCore with validation-calibrated thresholds.")
    parser.add_argument("--model-type", choices=["draem", "patchcore"], required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--val-img-quantile", type=float, default=0.95)
    parser.add_argument("--val-px-quantile", type=float, default=0.995)
    args = parser.parse_args()

    res = evaluate_model(
        model_type=args.model_type,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        val_manifest_override=args.val_manifest,
        test_manifest_override=args.test_manifest,
        val_img_quantile=args.val_img_quantile,
        val_px_quantile=args.val_px_quantile,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
