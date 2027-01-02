"""Official streaming PatchCore runner (Option A) for Module 3.

Uses the separate two-pass streaming GPU-projected greedy k-center helper in
`src/models/patchcore_streaming.py` while keeping `src/models/patchcore.py`,
`src/training/run_patchcore.py`, `configs/patchcore.yaml`, and all frozen files
COMPLETELY UNTOUCHED.

Features:
- Exact mathematical parity verified against `patchcore_train_50` (10,240/10,240 exact byte-set match)
  and `patchcore_train_100` (20,480/20,480 exact byte-set match) with 0.0 val score/map/threshold diff.
- No `torch.cat` raw-bank duplication in CPU RAM and no full N x N distance matrix.
- Records full provenance: helper/runner SHA-256, `distance_mode`, pass-1/pass-2/coreset timing,
  RAM/RSS/VRAM/temperature monitoring, disk reload verification, clean normal-only `val.csv`
  calibration (`q=0.95`, `q=0.995`), `visa_pcb1_synthetic_val_v1` evaluation, and heatmaps.
- Zero access to `manifests/test.csv`.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import subprocess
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
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.select_checkpoint import SyntheticValBenchmarkDataset
from src.models.draem_dataset import IMAGENET_MEAN, IMAGENET_STD, PCBManifestDataset
from src.models.patchcore import PatchCore
from src.models.patchcore_streaming import VALID_DISTANCE_MODES, fit_patchcore_streaming

BENCH_DIR = Path("results/diagnostics/checkpoint_selection/synthetic_val_benchmark")
BACKBONE_CACHE_PATH = Path.home() / ".cache/torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def query_ram() -> dict:
    try:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        rss_mb = -1.0
        peak_rss_mb = -1.0
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                rss_mb = round(pmc.WorkingSetSize / (1024 ** 2), 1)
                peak_rss_mb = round(pmc.PeakWorkingSetSize / (1024 ** 2), 1)
        except Exception:
            pass
        return {
            "ram_used_gb": round((st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3), 2),
            "ram_avail_gb": round(st.ullAvailPhys / (1024 ** 3), 2),
            "ram_total_gb": round(st.ullTotalPhys / (1024 ** 3), 2),
            "process_rss_mb": rss_mb,
            "process_peak_rss_mb": peak_rss_mb,
        }
    except Exception:
        return {
            "ram_used_gb": -1.0,
            "ram_avail_gb": -1.0,
            "ram_total_gb": 16.0,
            "process_rss_mb": -1.0,
            "process_peak_rss_mb": -1.0,
        }


def query_gpu() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return {
            "gpu_util_pct": float(p[0]),
            "mem_used_mib": float(p[1]),
            "mem_total_mib": float(p[2]),
            "temp_c": float(p[3]),
        }
    except Exception:
        return {"gpu_util_pct": -1.0, "mem_used_mib": -1.0, "mem_total_mib": 6144.0, "temp_c": -1.0}


def _fast_exact_ap_and_auroc(y_true_bin: np.ndarray, y_score: np.ndarray, device: torch.device) -> tuple[float, float]:
    with torch.no_grad():
        yt = torch.from_numpy(y_true_bin.astype(np.uint8)).to(device)
        ys = torch.from_numpy(y_score.astype(np.float32)).to(device)
        order = torch.argsort(ys, descending=True)
        yt_s = yt[order].double()
        n_pos = yt_s.sum()
        n_neg = yt_s.numel() - n_pos
        if n_pos.item() == 0 or n_neg.item() == 0:
            return float("nan"), float("nan")
        tp = torch.cumsum(yt_s, dim=0)
        fp = torch.cumsum(1.0 - yt_s, dim=0)
        ap = ((tp / (tp + fp)) * yt_s).sum() / n_pos
        auroc = torch.trapezoid(tp / n_pos, fp / n_neg)
        return float(auroc.item()), float(ap.item())


def save_heatmaps(sample_vis: dict, out_path: Path, title: str) -> None:
    keys = [
        "clean_0000", "random_v2_0000", "structure_guided_0000",
        "clean_0078", "random_v2_0078", "structure_guided_0078",
    ]
    present = [k for k in keys if k in sample_vis]
    all_maps = np.concatenate([sample_vis[k][2].ravel() for k in present])
    vmin = float(np.percentile(all_maps, 1.0))
    vmax = max(float(np.percentile(all_maps, 99.7)), vmin + 1e-4)

    fig, axes = plt.subplots(len(present), 4, figsize=(14, 2.9 * len(present)))
    for j, h in enumerate(["Input PCB (val)", "Synthetic GT Mask", "Pred L2 Heatmap", "Overlay"]):
        axes[0, j].set_title(h, fontsize=10.5, fontweight="bold")
    for i, k in enumerate(present):
        rgb, gt, amap, sc, dt = sample_vis[k]
        pm = np.clip((amap - vmin) / (vmax - vmin), 0.0, 1.0)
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

    plt.suptitle(f"{title} (vmin={vmin:.2f}, vmax={vmax:.2f})", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Official streaming PatchCore baseline runner (Option A).")
    parser.add_argument("--config", type=Path, default=Path("configs/patchcore.yaml"))
    parser.add_argument("--train-manifest", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--distance-mode", type=str, default="sqnorm_gemm", choices=VALID_DISTANCE_MODES)
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    cfg = copy.deepcopy(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    train_manifest = Path(args.train_manifest)
    val_manifest = Path(cfg["data"]["val_manifest"])
    out_dir = Path(args.output_dir)
    if (out_dir / "memory_bank.pt").exists():
        raise FileExistsError(f"Refusing to overwrite existing PatchCore memory bank in {out_dir}")

    helper_path = REPO_ROOT / "src/models/patchcore_streaming.py"
    runner_path = Path(__file__).resolve()
    helper_sha256 = _sha256_file(helper_path)
    runner_sha256 = _sha256_file(runner_path)
    backbone_mb = round(BACKBONE_CACHE_PATH.stat().st_size / (1024 ** 2), 2) if BACKBONE_CACHE_PATH.exists() else 0.0

    cfg["data"]["train_manifest"] = train_manifest.as_posix()
    cfg["output_dir"] = out_dir.as_posix()
    cfg["streaming_option_a"] = {
        "helper": "src/models/patchcore_streaming.py",
        "helper_sha256": helper_sha256,
        "runner": "src/training/run_patchcore_streaming.py",
        "runner_sha256": runner_sha256,
        "distance_mode": args.distance_mode,
        "proj_dim": 128,
        "coreset_device": "cuda:0",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for streaming PatchCore runner."
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    title = args.title or f"Module 3 — PatchCore ({train_manifest.stem})"

    print("=" * 88)
    print(f"OFFICIAL STREAMING PATCHCORE RUN (Option A): {title}")
    print(f"Device: {torch.cuda.get_device_name(0)} | Backbone: {model_cfg['backbone']} | Layers: {model_cfg['layers']}")
    print(f"Distance mode: {args.distance_mode} | Coreset ratio: {model_cfg['coreset_sampling_ratio']} | Seed: {cfg['seed']}")
    print(f"Train: {train_manifest} | Val: {val_manifest} | Test: UNTOUCHED | Out: {out_dir}")
    print(f"Helper SHA-256: {helper_sha256}")
    print(f"Runner SHA-256: {runner_sha256}")
    print("=" * 88, flush=True)

    t_total0 = time.perf_counter()

    # PHASE 1: Streaming memory-bank construction
    train_ds = PCBManifestDataset(
        visa_root=Path(data_cfg["visa_root"]),
        manifest_path=train_manifest,
        img_size=tuple(data_cfg["img_size"]),
        normalize_imagenet=True,
        forbid_anomalies=True,
    )
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=False, num_workers=0)

    model = PatchCore(
        backbone_name=model_cfg["backbone"],
        layers=tuple(model_cfg["layers"]),
        coreset_sampling_ratio=float(model_cfg["coreset_sampling_ratio"]),
        num_neighbors=int(model_cfg["num_neighbors"]),
        gaussian_sigma=float(model_cfg["gaussian_sigma"]),
        seed=int(cfg["seed"]),
    )

    torch.cuda.reset_peak_memory_stats()
    max_temp_c = -1.0
    max_smi_mib = -1.0
    max_ram_gb = -1.0
    max_rss_mb = -1.0

    def _sample_hw() -> tuple[dict, dict]:
        nonlocal max_temp_c, max_smi_mib, max_ram_gb, max_rss_mb
        g = query_gpu()
        r = query_ram()
        max_temp_c = max(max_temp_c, g["temp_c"])
        max_smi_mib = max(max_smi_mib, g["mem_used_mib"])
        max_ram_gb = max(max_ram_gb, r["ram_used_gb"])
        max_rss_mb = max(max_rss_mb, r["process_rss_mb"], r["process_peak_rss_mb"])
        return g, r

    _sample_hw()

    def _progress_cb(done: int, total: int, elapsed_s: float) -> None:
        g, r = _sample_hw()
        rate = 1000.0 * elapsed_s / max(1, done - 1)
        eta_s = (total - done) * rate / 1000.0
        print(
            f"  [coreset {args.distance_mode}] {done}/{total} ({100.0*done/total:5.1f}%) | "
            f"elapsed={elapsed_s:6.1f}s | {rate:.3f} ms/iter | ETA={eta_s:5.1f}s | "
            f"GPU={g['gpu_util_pct']:.0f}% {g['mem_used_mib']:.0f}MiB {g['temp_c']:.0f}C | "
            f"RAM={r['ram_used_gb']:.2f}/{r['ram_total_gb']:.2f}GB RSS={r['process_rss_mb']:.0f}MiB",
            flush=True,
        )

    t_fit0 = time.perf_counter()
    stats = fit_patchcore_streaming(
        model,
        train_loader,
        device=device,
        augment_180=bool(data_cfg.get("augment_bank_with_180", True)),
        proj_dim=128,
        distance_mode=args.distance_mode,
        verify_pass2_repro=True,
        progress_cb=_progress_cb,
        progress_every=args.progress_every,
    )
    torch.cuda.synchronize()
    fit_seconds = round(time.perf_counter() - t_fit0, 2)
    _sample_hw()

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)

    bank = model.memory_bank
    assert bank is not None and bank.numel() > 0, "Empty PatchCore memory bank!"
    bank_nan_inf = int((~torch.isfinite(bank)).sum().item())
    assert bank_nan_inf == 0, f"Non-finite embeddings in memory bank: {bank_nan_inf}"
    reduction_pct = round(100.0 * (1.0 - stats["coreset_patches"] / max(1, stats["full_bank_patches"])), 2)

    selected_idx_list = stats.pop("selected_idx")
    metadata = {
        "model_type": "patchcore",
        "experiment_name": str(cfg["experiment_name"]),
        "train_manifest": train_manifest.as_posix(),
        "train_manifest_sha256": _sha256_file(train_manifest),
        "val_manifest": val_manifest.as_posix(),
        "val_manifest_sha256": _sha256_file(val_manifest),
        "img_size": [int(v) for v in data_cfg["img_size"]],
        "augment_bank_with_180": bool(data_cfg.get("augment_bank_with_180", True)),
        "backbone": str(model_cfg["backbone"]),
        "layers": list(model_cfg["layers"]),
        "coreset_sampling_ratio": float(model_cfg["coreset_sampling_ratio"]),
        "num_neighbors": int(model_cfg["num_neighbors"]),
        "gaussian_sigma": float(model_cfg["gaussian_sigma"]),
        "seed": int(cfg["seed"]),
        "fit_implementation": "streaming_two_pass_gpu_projected_option_a",
        "distance_mode": args.distance_mode,
        "streaming_helper_sha256": helper_sha256,
        "streaming_runner_sha256": runner_sha256,
        "initial_idx": int(stats["initial_idx"]),
        "pass2_repro_max_proj_diff": float(stats["pass2_repro_max_proj_diff"]),
        "scoring_note": "Actual src/models/patchcore.py uses 1-NN exact L2 distance (topk_d[:, 0]), bilinear upsample, gaussian_filter(sigma), max image score.",
    }
    bank_path = out_dir / "memory_bank.pt"
    model.save_bank(bank_path, metadata=metadata)
    bank_mb = round(bank_path.stat().st_size / (1024 ** 2), 2)
    deployed_mb = round(bank_mb + backbone_mb, 2)

    # Save exact selected index provenance separately to keep memory_bank.pt lightweight
    np.save(out_dir / "selected_coreset_indices.npy", np.asarray(selected_idx_list, dtype=np.int64))
    bank_saved_clone = bank.clone()

    # PHASE 2: Disk reload verification & clean normal-only validation calibration
    del model
    torch.cuda.empty_cache()
    model = PatchCore(
        backbone_name=model_cfg["backbone"],
        layers=tuple(model_cfg["layers"]),
        coreset_sampling_ratio=float(model_cfg["coreset_sampling_ratio"]),
        num_neighbors=int(model_cfg["num_neighbors"]),
        gaussian_sigma=float(model_cfg["gaussian_sigma"]),
        seed=int(cfg["seed"]),
    ).to(device)
    reloaded_meta = model.load_bank(bank_path)
    assert reloaded_meta.get("train_manifest") == train_manifest.as_posix()
    assert model.memory_bank is not None and torch.equal(model.memory_bank, bank_saved_clone), (
        "Disk reload mismatch against in-memory bank!"
    )
    reload_exact = True
    del bank_saved_clone
    model.backbone.eval()

    fit_summary = {
        "model_type": "patchcore",
        "experiment_name": cfg["experiment_name"],
        "backbone": model_cfg["backbone"],
        "layers": list(model_cfg["layers"]),
        "train_manifest": train_manifest.as_posix(),
        "val_manifest": val_manifest.as_posix(),
        "device": str(device),
        "fit_implementation": "streaming_two_pass_gpu_projected_option_a",
        "distance_mode": args.distance_mode,
        "streaming_helper_sha256": helper_sha256,
        "streaming_runner_sha256": runner_sha256,
        "train_images": len(train_ds),
        "augment_bank_with_180": bool(data_cfg.get("augment_bank_with_180", True)),
        "effective_views": len(train_ds) * (2 if data_cfg.get("augment_bank_with_180", True) else 1),
        "coreset_sampling_ratio": float(model_cfg["coreset_sampling_ratio"]),
        "coreset_device": "cuda:0",
        "reduction_pct": reduction_pct,
        "fit_seconds": fit_seconds,
        "bank_size_mb": bank_mb,
        "backbone_cache_mb": backbone_mb,
        "total_deployed_footprint_mb": deployed_mb,
        "bank_nan_inf_count": bank_nan_inf,
        "bank_dtype": str(model.memory_bank.dtype),
        "disk_reload_exact_equal": reload_exact,
        "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_resv,
        "peak_nvidia_smi_mib": max_smi_mib,
        "max_gpu_temp_c": max_temp_c,
        "peak_ram_used_gb": max_ram_gb,
        "peak_process_rss_mb": max_rss_mb,
        "held_out_test_touched": False,
        "output_dir": out_dir.as_posix(),
        "bank_path": bank_path.as_posix(),
        **stats,
    }
    (out_dir / "fit_summary.json").write_text(json.dumps(fit_summary, indent=2), encoding="utf-8")
    print("FIT SUMMARY:", json.dumps(fit_summary, indent=2), flush=True)

    # Clean normal-only validation calibration (manifests/val.csv)
    val_ds = PCBManifestDataset(
        visa_root=Path(data_cfg["visa_root"]),
        manifest_path=val_manifest,
        img_size=tuple(data_cfg["img_size"]),
        normalize_imagenet=True,
        forbid_anomalies=True,
    )
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

    torch.cuda.reset_peak_memory_stats()
    v_paths, v_scores_l, v_maps_l = [], [], []
    infer_s = 0.0
    for vb in val_loader:
        imgs = vb["image"]
        torch.cuda.synchronize()
        t_i0 = time.perf_counter()
        am, sc = model.predict_batch(imgs, device=device)
        torch.cuda.synchronize()
        infer_s += time.perf_counter() - t_i0
        assert np.isfinite(am).all() and np.isfinite(sc).all()
        v_paths.extend(list(vb["path"]))
        v_scores_l.append(sc)
        v_maps_l.append(am)

    v_scores = np.concatenate(v_scores_l)
    v_maps = np.concatenate(v_maps_l)
    img_thr = float(np.quantile(v_scores, 0.95))
    px_thr = float(np.quantile(v_maps.reshape(-1), 0.995))
    assert img_thr > 0.0 and px_thr > 0.0 and v_scores.std() > 1e-6

    cal = {
        "image_threshold": round(img_thr, 6),
        "pixel_threshold": round(px_thr, 6),
        "score_min": round(float(v_scores.min()), 6),
        "score_mean": round(float(v_scores.mean()), 6),
        "score_std": round(float(v_scores.std()), 6),
        "score_p50": round(float(np.median(v_scores)), 6),
        "score_p95": round(float(np.percentile(v_scores, 95)), 6),
        "score_p99": round(float(np.percentile(v_scores, 99)), 6),
        "score_max": round(float(v_scores.max()), 6),
        "img_fp_rate_ge": round(float(np.mean(v_scores >= img_thr)), 4),
        "img_fp_rate_gt": round(float(np.mean(v_scores > img_thr)), 4),
        "img_eq_thr_count": int(np.sum(v_scores == img_thr)),
        "px_fp_rate_ge": round(float(np.mean(v_maps >= px_thr)), 4),
        "anomaly_map_shape": [int(v_maps.shape[1]), int(v_maps.shape[2])],
        "method": "normal_only_validation_quantile(img_q=0.95,px_q=0.995)",
        "score_scale": "unbounded_l2_distance_1nn",
        "mean_inference_ms_per_image": round(1000.0 * infer_s / len(v_paths), 2),
        "val_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "val_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        "held_out_test_touched": False,
    }
    (out_dir / "validation_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    pd.DataFrame({
        "image": v_paths,
        "label": "normal",
        "anomaly_score": np.round(v_scores, 6),
        "above_img_threshold": (v_scores >= img_thr).astype(int),
        "map_mean": np.round(v_maps.mean(axis=(1, 2)), 6),
        "map_p99": np.round(np.percentile(v_maps, 99, axis=(1, 2)), 6),
        "map_max": np.round(v_maps.max(axis=(1, 2)), 6),
    }).sort_values("anomaly_score", ascending=False).to_csv(out_dir / "validation_scores.csv", index=False)
    print("CALIBRATION:", json.dumps(cal, indent=2), flush=True)

    # PHASE 3: Shared frozen synthetic validation benchmark (ImageNet normalized!)
    bench_ds = SyntheticValBenchmarkDataset(BENCH_DIR)
    bench_loader = DataLoader(bench_ds, batch_size=8, shuffle=False, num_workers=0)
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    vis_ids = {
        "clean_0000", "random_v2_0000", "structure_guided_0000",
        "clean_0078", "random_v2_0078", "structure_guided_0078",
    }

    sources, labels, scores_l, maps_l, masks_l = [], [], [], [], []
    sample_vis = {}
    nan_inf = 0
    bench_infer_s = 0.0

    for batch in bench_loader:
        raw_imgs = batch["image"]
        norm_imgs = (raw_imgs - mean_t) / std_t
        src = list(batch["source_type"])
        lbl = batch["is_anomaly"].numpy()
        msk = batch["mask"].squeeze(1).numpy()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        am, sc = model.predict_batch(norm_imgs, device=device)
        torch.cuda.synchronize()
        bench_infer_s += time.perf_counter() - t0

        if not (np.isfinite(am).all() and np.isfinite(sc).all()):
            nan_inf += 1
        for i in range(len(src)):
            sid = str(batch["sample_id"][i])
            if sid in vis_ids:
                arr = raw_imgs[i].permute(1, 2, 0).numpy()
                sample_vis[sid] = (
                    np.clip(arr * 255.0, 0, 255).astype(np.uint8),
                    msk[i],
                    am[i],
                    float(sc[i]),
                    str(batch["defect_type"][i]),
                )
        sources.extend(src)
        labels.append(lbl)
        scores_l.append(sc)
        maps_l.append(am)
        masks_l.append(msk)

    sources_arr = np.asarray(sources)
    labels_arr = np.concatenate(labels)
    scores_arr = np.concatenate(scores_l)
    maps_arr = np.concatenate(maps_l)
    masks_arr = np.concatenate(masks_l)
    c_mask = sources_arr == "clean"
    r_mask = sources_arr == "random_v2"
    s_mask = sources_arr == "structure_guided"

    strat = {}
    for name, sm in [("random_v2", r_mask), ("structure_guided", s_mask)]:
        sel = c_mask | sm
        img_auroc = float(roc_auc_score(labels_arr[sel], scores_arr[sel]))
        px_auroc, px_ap = _fast_exact_ap_and_auroc(masks_arr[sel].reshape(-1), maps_arr[sel].reshape(-1), device)
        syn_pos = maps_arr[sm][masks_arr[sm] > 0]
        strat[name] = {
            "image_auroc": round(img_auroc, 4),
            "pixel_auroc": round(px_auroc, 4),
            "pixel_ap": round(px_ap, 4),
            "image_recall_at_clean_thr": round(float(np.mean(scores_arr[sm] >= img_thr)), 4),
            "pixel_recall_at_clean_thr": round(float(np.mean(syn_pos >= px_thr)) if syn_pos.size else 0.0, 4),
            "syn_score_mean": round(float(scores_arr[sm].mean()), 4),
            "syn_score_median": round(float(np.median(scores_arr[sm])), 4),
        }

    def _macro(k: str) -> float:
        return round(0.5 * (strat["random_v2"][k] + strat["structure_guided"][k]), 4)

    total_seconds = round(time.perf_counter() - t_total0, 2)
    bench_res = {
        "benchmark": "visa_pcb1_synthetic_val_v1",
        "model_type": "patchcore",
        "fit_implementation": "streaming_two_pass_gpu_projected_option_a",
        "distance_mode": args.distance_mode,
        "train_manifest": train_manifest.as_posix(),
        "macro_image_auroc": _macro("image_auroc"),
        "macro_pixel_auroc": _macro("pixel_auroc"),
        "macro_pixel_ap": _macro("pixel_ap"),
        "macro_image_recall": _macro("image_recall_at_clean_thr"),
        "macro_pixel_recall": _macro("pixel_recall_at_clean_thr"),
        "random_v2": strat["random_v2"],
        "structure_guided": strat["structure_guided"],
        "clean_check_score_mean": round(float(scores_arr[c_mask].mean()), 6),
        "nan_inf_count": nan_inf,
        "mean_inference_ms_per_image": round(1000.0 * bench_infer_s / len(sources_arr), 2),
        "total_experiment_seconds": total_seconds,
        "held_out_test_touched": False,
    }
    (out_dir / "synthetic_val_results.json").write_text(json.dumps(bench_res, indent=2), encoding="utf-8")
    save_heatmaps(sample_vis, out_dir / "validation_heatmaps.png", f"{title} — memory_bank.pt (L2 1-NN, {args.distance_mode})")
    print("SYNTHETIC VAL RESULTS:", json.dumps(bench_res, indent=2), flush=True)
    print(f"TOTAL EXPERIMENT TIME: {total_seconds:.2f} s ({total_seconds/60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
