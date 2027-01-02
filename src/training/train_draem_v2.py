"""Versioned DRAEM V2 Trainer — Pure FP32, exact sample-weighted gradient accumulation,
optional post-accumulation gradient clipping, and deterministic training-only BN recalibration.

Original src/training/train_draem.py (V1 AMP) is preserved completely untouched.
All V2 runs use fresh isolated output directories and embed full reproducibility metadata.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from ..models.draem import DRAEM, FocalLoss, SSIMLoss
from ..models.draem_dataset import DRAEMTrainDataset, PCBManifestDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def get_precision_flags() -> dict:
    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def build_v2_metadata(cfg: dict, train_manifest: Path, val_manifest: Path) -> dict:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    bs = int(train_cfg["batch_size"])
    accum = int(train_cfg.get("grad_accum_steps", 1))
    return {
        "trainer_version": "draem_v2_fp32",
        "model_type": "draem",
        "experiment_name": str(cfg["experiment_name"]),
        "synthetic_mode": str(cfg["synthetic_mode"]),
        "train_manifest": train_manifest.as_posix(),
        "train_manifest_sha256": _sha256_file(train_manifest) if train_manifest.exists() else "",
        "val_manifest": val_manifest.as_posix(),
        "val_manifest_sha256": _sha256_file(val_manifest) if val_manifest.exists() else "",
        "img_size": [int(v) for v in data_cfg["img_size"]],
        "random_flip_180": bool(data_cfg.get("random_flip_180", True)),
        "seed": int(cfg["seed"]),
        "base_width_recon": int(model_cfg["base_width_recon"]),
        "base_width_disc": int(model_cfg["base_width_disc"]),
        "use_amp": bool(train_cfg.get("use_amp", False)),
        "batch_size": bs,
        "grad_accum_steps": accum,
        "effective_batch_size": bs * accum,
        "grad_clip_norm": train_cfg.get("grad_clip_norm", None),
        "learning_rate": float(train_cfg["learning_rate"]),
        "lr_milestones": [int(m) for m in train_cfg.get("lr_milestones", [28, 36])],
        "lr_gamma": float(train_cfg.get("lr_gamma", 0.2)),
        "l2_weight": float(train_cfg["l2_weight"]),
        "ssim_weight": float(train_cfg["ssim_weight"]),
        "focal_weight": float(train_cfg["focal_weight"]),
        "focal_alpha": float(train_cfg.get("focal_alpha", 0.25)),
        "focal_gamma": float(train_cfg.get("focal_gamma", 2.0)),
        "bn_recal_passes": int(train_cfg.get("bn_recal_passes", 0)),
        "precision_flags": get_precision_flags(),
    }


def validate_v2_resume(ckpt: dict, expected_meta: dict, resume_path: Path) -> None:
    saved_meta = ckpt.get("metadata")
    if saved_meta is None:
        raise ValueError(f"Resume blocked: {resume_path} has no metadata block.")
    keys = [
        "trainer_version", "model_type", "experiment_name", "synthetic_mode",
        "train_manifest", "train_manifest_sha256", "val_manifest", "val_manifest_sha256",
        "img_size", "random_flip_180", "seed", "base_width_recon", "base_width_disc",
        "use_amp", "batch_size", "grad_accum_steps", "effective_batch_size", "grad_clip_norm",
        "learning_rate", "lr_milestones", "lr_gamma", "l2_weight", "ssim_weight",
        "focal_weight", "focal_alpha", "focal_gamma",
    ]
    mismatches = [
        f"  - {k}: ckpt={saved_meta.get(k)!r} != current={expected_meta.get(k)!r}"
        for k in keys if saved_meta.get(k) != expected_meta.get(k)
    ]
    if mismatches:
        raise ValueError(f"V2 resume blocked ({resume_path}):\n" + "\n".join(mismatches))


def save_v2_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
    cfg: dict,
    metadata: dict,
    history: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": None,
            "config": cfg,
            "metadata": metadata,
            "history": history,
        },
        path,
    )


def recalibrate_bn_training_only(
    model: DRAEM,
    train_ds: DRAEMTrainDataset,
    batch_size: int,
    device: torch.device,
    passes: int = 2,
    base_epoch_offset: int = 9000,
) -> dict:
    """Exact cumulative-average BatchNorm2d recalibration strictly from training data ONLY.

    Never touches validation or test images. Never updates learnable weights or biases.
    Restores exact original BN momentum and train_ds epoch after completion.
    """
    prev_epoch = train_ds.epoch
    prev_mode = model.training
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    orig_momenta = {}
    bn_layers = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            orig_momenta[name] = m.momentum
            m.momentum = None  # exact cumulative moving average
            bn_layers += 1

    model.train()
    samples_seen = 0
    with torch.no_grad():
        for p in range(passes):
            train_ds.set_epoch(base_epoch_offset + p)
            for batch in loader:
                aug = batch["augmented"].to(device, non_blocking=True)
                _ = model(aug)
                samples_seen += int(aug.shape[0])

    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = orig_momenta[name]

    train_ds.set_epoch(prev_epoch)
    model.train(prev_mode)
    return {
        "bn_layers_recalibrated": bn_layers,
        "passes": passes,
        "base_epoch_offset": base_epoch_offset,
        "train_samples_seen": samples_seen,
        "batch_size": batch_size,
        "source_manifest_only": True,
    }


def train_one_epoch_accum(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    l2_fn: nn.Module,
    ssim_fn: nn.Module,
    focal_fn: nn.Module,
    l2_w: float,
    ssim_w: float,
    focal_w: float,
    grad_accum_steps: int,
    grad_clip_norm: float | None,
    device: torch.device,
) -> dict:
    """Run one pure-FP32 epoch with exact sample-weighted gradient accumulation.

    For incomplete final accumulation groups (e.g. 13 micro-batches with accum=2 -> 6x2 + 1x1),
    we buffer each group's micro-batch tensors or count group size accurately via list slicing,
    weighting every micro-batch loss by `mb_samples / group_total_samples` so the accumulated
    gradient equals the exact unweighted mean over the full group!
    """
    model.train()
    batches = list(loader)  # Lightweight for <= 804 images; guarantees exact final-group sizing!
    n_micro = len(batches)

    tr_l2 = tr_ssim = tr_focal = tr_total = 0.0
    total_samples = 0
    opt_steps = 0
    nan_inf = 0
    grad_norms = []

    for g_start in range(0, n_micro, grad_accum_steps):
        group = batches[g_start:g_start + grad_accum_steps]
        group_samples = sum(int(b["clean"].shape[0]) for b in group)
        optimizer.zero_grad(set_to_none=True)

        for b in group:
            clean = b["clean"].to(device, non_blocking=True)
            aug = b["augmented"].to(device, non_blocking=True)
            mask = b["mask"].to(device, non_blocking=True)
            mb_n = int(clean.shape[0])

            recon, logits = model(aug)
            l_l2 = l2_fn(recon.float(), clean.float())
            l_ssim = ssim_fn(recon, clean)
            l_focal = focal_fn(logits, mask)
            loss = l2_w * l_l2 + ssim_w * l_ssim + focal_w * l_focal

            if not torch.isfinite(loss).item():
                nan_inf += 1

            weight = float(mb_n) / float(group_samples)
            (loss * weight).backward()

            tr_l2 += float(l_l2.item()) * mb_n
            tr_ssim += float(l_ssim.item()) * mb_n
            tr_focal += float(l_focal.item()) * mb_n
            tr_total += float(loss.item()) * mb_n
            total_samples += mb_n

        # Clip ONLY after completing the full accumulation group and strictly BEFORE optimizer.step()
        if grad_clip_norm is not None:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm)).item())
            grad_norms.append(gn)

        optimizer.step()
        opt_steps += 1

    return {
        "train_l2": tr_l2 / max(1, total_samples),
        "train_ssim": tr_ssim / max(1, total_samples),
        "train_focal": tr_focal / max(1, total_samples),
        "train_total": tr_total / max(1, total_samples),
        "optimizer_steps": opt_steps,
        "micro_batches": n_micro,
        "total_samples": total_samples,
        "nan_inf_count": nan_inf,
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4) if grad_norms else None,
        "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else None,
    }


def train_draem_v2(
    cfg: dict,
    resume_path: Path | None = None,
    epochs_override: int | None = None,
    train_manifest_override: str | None = None,
    output_dir_override: str | None = None,
    seed_override: int | None = None,
    grad_clip_override: float | None = None,
    use_grad_clip_override: bool = False,
) -> dict:
    resolved_cfg = copy.deepcopy(cfg)
    data_cfg = resolved_cfg["data"]
    model_cfg = resolved_cfg["model"]
    train_cfg = resolved_cfg["training"]

    if train_manifest_override:
        data_cfg["train_manifest"] = str(train_manifest_override)
    if output_dir_override:
        train_cfg["output_dir"] = str(output_dir_override)
    if seed_override is not None:
        resolved_cfg["seed"] = int(seed_override)
    if use_grad_clip_override:
        train_cfg["grad_clip_norm"] = grad_clip_override

    assert not bool(train_cfg.get("use_amp", False)), "V2 trainer enforces pure FP32 (use_amp=false)."

    seed = int(resolved_cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required."

    train_manifest = Path(data_cfg["train_manifest"])
    val_manifest = Path(data_cfg["val_manifest"])
    visa_root = Path(data_cfg["visa_root"])
    img_size = tuple(data_cfg["img_size"])
    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = build_v2_metadata(resolved_cfg, train_manifest, val_manifest)

    ckpt = None
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        validate_v2_resume(ckpt, metadata, resume_path)

    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    train_ds = DRAEMTrainDataset(
        visa_root=visa_root,
        manifest_path=train_manifest,
        synthetic_mode=resolved_cfg["synthetic_mode"],
        img_size=img_size,
        random_flip_180=bool(data_cfg.get("random_flip_180", True)),
        seed=seed,
    )
    bs = int(train_cfg["batch_size"])
    accum = int(train_cfg.get("grad_accum_steps", 1))
    grad_clip = train_cfg.get("grad_clip_norm", None)
    if grad_clip is not None:
        grad_clip = float(grad_clip)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)

    model = DRAEM(
        base_width_recon=int(model_cfg["base_width_recon"]),
        base_width_disc=int(model_cfg["base_width_disc"]),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(m) for m in train_cfg.get("lr_milestones", [28, 36])],
        gamma=float(train_cfg.get("lr_gamma", 0.2)),
    )
    l2_fn = nn.MSELoss()
    ssim_fn = SSIMLoss()
    focal_fn = FocalLoss(
        gamma=float(train_cfg.get("focal_gamma", 2.0)),
        alpha=float(train_cfg.get("focal_alpha", 0.25)),
    )

    start_epoch = 0
    history: list[dict] = []
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))

    total_epochs = int(epochs_override or train_cfg["epochs"])
    save_every = int(train_cfg.get("save_every", 5))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    print(
        f"[V2 FP32 | {resolved_cfg['experiment_name']}] seed={seed} mode={resolved_cfg['synthetic_mode']} "
        f"manifest={train_manifest.as_posix()} ({len(train_ds)} imgs) bs={bs}x{accum}={bs*accum} clip={grad_clip} epochs={total_epochs}",
        flush=True,
    )

    for epoch in range(start_epoch, total_epochs):
        t_ep0 = time.perf_counter()
        train_ds.set_epoch(epoch)
        stats = train_one_epoch_accum(
            model, train_loader, optimizer, l2_fn, ssim_fn, focal_fn,
            float(train_cfg["l2_weight"]), float(train_cfg["ssim_weight"]), float(train_cfg["focal_weight"]),
            grad_accum_steps=accum, grad_clip_norm=grad_clip, device=device,
        )
        scheduler.step()
        ep_s = round(time.perf_counter() - t_ep0, 2)
        row = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **{k: round(v, 5) if isinstance(v, float) else v for k, v in stats.items()},
            "epoch_seconds": ep_s,
            "vram_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "vram_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        }
        history.append(row)
        print(
            f"  Ep {epoch+1:02d}/{total_epochs} | L2={row['train_l2']:.4f} SSIM={row['train_ssim']:.4f} Focal={row['train_focal']:.4f} "
            f"Total={row['train_total']:.4f} | steps={row['optimizer_steps']} nan={row['nan_inf_count']} "
            f"| gnorm={row['grad_norm_mean']} | {ep_s:.1f}s VRAM={row['vram_peak_reserved_mb']:.0f}MiB",
            flush=True,
        )

        # Save raw checkpoints strictly without modifying weights/BN stats
        save_v2_checkpoint(out_dir / "latest.pt", model, optimizer, scheduler, epoch, float("inf"), resolved_cfg, metadata, history)
        if (epoch + 1) % save_every == 0:
            save_v2_checkpoint(out_dir / f"epoch_{epoch + 1:03d}.pt", model, optimizer, scheduler, epoch, float("inf"), resolved_cfg, metadata, history)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "trainer_version": "draem_v2_fp32",
        "experiment_name": resolved_cfg["experiment_name"],
        "synthetic_mode": resolved_cfg["synthetic_mode"],
        "train_manifest": metadata["train_manifest"],
        "seed": seed,
        "batch_size": bs,
        "grad_accum_steps": accum,
        "effective_batch_size": bs * accum,
        "grad_clip_norm": grad_clip,
        "epochs_completed": len(history),
        "elapsed_seconds": elapsed_s,
        "mean_epoch_seconds": round(elapsed_s / max(1, total_epochs), 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
        "total_nan_inf_count": sum(int(r["nan_inf_count"]) for r in history),
        "precision_flags": metadata["precision_flags"],
        "output_dir": str(out_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DRAEM V2 (Pure FP32 + exact grad accumulation).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = train_draem_v2(
        cfg,
        resume_path=args.resume,
        epochs_override=args.epochs,
        train_manifest_override=args.train_manifest,
        output_dir_override=args.output_dir,
        seed_override=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
