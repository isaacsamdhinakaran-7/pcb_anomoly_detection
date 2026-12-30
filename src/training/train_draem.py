"""Reproducible DRAEM trainer supporting YAML configs, safe resume validation, checkpoints, and AMP."""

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
from tqdm import tqdm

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


def build_checkpoint_metadata(cfg: dict, train_manifest: Path, val_manifest: Path) -> dict:
    """Build deterministic metadata signature used to verify safe checkpoint resumption."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    return {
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
        "batch_size": int(train_cfg["batch_size"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "lr_milestones": [int(m) for m in train_cfg.get("lr_milestones", [28, 36])],
        "lr_gamma": float(train_cfg.get("lr_gamma", 0.2)),
        "l2_weight": float(train_cfg["l2_weight"]),
        "ssim_weight": float(train_cfg["ssim_weight"]),
        "focal_weight": float(train_cfg["focal_weight"]),
        "focal_gamma": float(train_cfg.get("focal_gamma", 2.0)),
    }


def validate_resume_compatibility(ckpt: dict, expected_meta: dict, resume_path: Path) -> None:
    """Raise a clear ValueError if a checkpoint's metadata does not match the active run."""
    saved_meta = ckpt.get("metadata")
    if saved_meta is None:
        raise ValueError(
            f"Resume blocked: checkpoint {resume_path} has no metadata block. "
            "Use a fresh --output-dir or remove the legacy checkpoint before training."
        )

    critical_keys = [
        "model_type",
        "experiment_name",
        "synthetic_mode",
        "train_manifest",
        "train_manifest_sha256",
        "val_manifest",
        "val_manifest_sha256",
        "img_size",
        "random_flip_180",
        "seed",
        "base_width_recon",
        "base_width_disc",
        "batch_size",
        "learning_rate",
        "lr_milestones",
        "lr_gamma",
        "l2_weight",
        "ssim_weight",
        "focal_weight",
        "focal_gamma",
    ]
    mismatches = []
    for key in critical_keys:
        if saved_meta.get(key) != expected_meta.get(key):
            mismatches.append(f"  - {key}: checkpoint={saved_meta.get(key)!r} != current={expected_meta.get(key)!r}")

    if mismatches:
        msg = (
            f"Resume blocked due to incompatible checkpoint metadata in {resume_path}:\n"
            + "\n".join(mismatches)
            + "\nUse a separate --output-dir for different manifests/configs instead of resuming."
        )
        raise ValueError(msg)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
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
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "config": cfg,
            "metadata": metadata,
            "history": history,
        },
        path,
    )


def train_draem(
    cfg: dict,
    resume_path: Path | None = None,
    epochs_override: int | None = None,
    train_manifest_override: str | None = None,
    output_dir_override: str | None = None,
) -> dict:
    resolved_cfg = copy.deepcopy(cfg)
    data_cfg = resolved_cfg["data"]
    model_cfg = resolved_cfg["model"]
    train_cfg = resolved_cfg["training"]

    if train_manifest_override:
        data_cfg["train_manifest"] = str(train_manifest_override)
    if output_dir_override:
        train_cfg["output_dir"] = str(output_dir_override)

    seed = int(resolved_cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_manifest = Path(data_cfg["train_manifest"])
    visa_root = Path(data_cfg["visa_root"])
    val_manifest = Path(data_cfg["val_manifest"])
    img_size = tuple(data_cfg["img_size"])
    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = build_checkpoint_metadata(resolved_cfg, train_manifest, val_manifest)

    # Validate resume compatibility BEFORE modifying files on disk
    ckpt = None
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        validate_resume_compatibility(ckpt, metadata, resume_path)

    # Save exact resolved config for reproducibility
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    train_ds = DRAEMTrainDataset(
        visa_root=visa_root,
        manifest_path=train_manifest,
        synthetic_mode=resolved_cfg["synthetic_mode"],
        img_size=img_size,
        random_flip_180=bool(data_cfg.get("random_flip_180", True)),
        seed=seed,
    )
    # Normal-only validation dataset monitors reconstruction fidelity & false-positive rate
    val_ds = PCBManifestDataset(
        visa_root=visa_root,
        manifest_path=val_manifest,
        img_size=img_size,
        normalize_imagenet=False,
        forbid_anomalies=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 2)) if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    model = DRAEM(
        base_width_recon=int(model_cfg["base_width_recon"]),
        base_width_disc=int(model_cfg["base_width_disc"]),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(train_cfg.get("lr_milestones", [28, 36])),
        gamma=float(train_cfg.get("lr_gamma", 0.2)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    l2_loss_fn = nn.MSELoss()
    ssim_loss_fn = SSIMLoss()
    focal_loss_fn = FocalLoss(gamma=float(train_cfg.get("focal_gamma", 2.0)))

    start_epoch = 0
    best_val_loss = float("inf")
    history: list[dict] = []

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"Safely resumed {resolved_cfg['experiment_name']} from {resume_path} at epoch {start_epoch} (best_val={best_val_loss:.5f})")

    total_epochs = int(epochs_override or train_cfg["epochs"])
    save_every = int(train_cfg.get("save_every", 5))
    t_start = time.time()

    print(
        f"[{resolved_cfg['experiment_name']}] device={device} | mode={resolved_cfg['synthetic_mode']} "
        f"| manifest={train_manifest.as_posix()} ({len(train_ds)} imgs) | val={len(val_ds)} | epochs={total_epochs}"
    )

    if start_epoch >= total_epochs:
        print(f"Checkpoint already reached epoch {start_epoch}/{total_epochs}; nothing to train.")

    for epoch in range(start_epoch, total_epochs):
        train_ds.set_epoch(epoch)
        model.train()

        tr_l2 = tr_ssim = tr_focal = tr_total = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{total_epochs}", leave=False)
        for batch in pbar:
            clean = batch["clean"].to(device, non_blocking=True)
            aug = batch["augmented"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon, logits = model(aug)
                l_l2 = l2_loss_fn(recon.float(), clean.float())
                l_ssim = ssim_loss_fn(recon, clean)
                l_focal = focal_loss_fn(logits, mask)
                loss = (
                    float(train_cfg["l2_weight"]) * l_l2
                    + float(train_cfg["ssim_weight"]) * l_ssim
                    + float(train_cfg["focal_weight"]) * l_focal
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_l2 += float(l_l2.item())
            tr_ssim += float(l_ssim.item())
            tr_focal += float(l_focal.item())
            tr_total += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        nb = max(1, len(train_loader))

        # Validation on normal-only holdout split (zero test leakage)
        model.eval()
        val_l2 = val_ssim = val_fp_prob = 0.0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                recon, logits = model(imgs)
                val_l2 += float(l2_loss_fn(recon.float(), imgs.float()).item())
                val_ssim += float(ssim_loss_fn(recon, imgs).item())
                probs = torch.softmax(logits.float(), dim=1)[:, 1]
                val_fp_prob += float(probs.mean().item())
        vb = max(1, len(val_loader))
        val_metric = (val_l2 / vb) + (val_ssim / vb) + (val_fp_prob / vb)

        # FIX: Update best_val_loss BEFORE saving latest.pt, best.pt, and periodic checkpoints!
        is_best = val_metric < best_val_loss
        if is_best:
            best_val_loss = val_metric

        row = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_total": round(tr_total / nb, 5),
            "train_l2": round(tr_l2 / nb, 5),
            "train_ssim": round(tr_ssim / nb, 5),
            "train_focal": round(tr_focal / nb, 5),
            "val_recon_l2": round(val_l2 / vb, 5),
            "val_recon_ssim": round(val_ssim / vb, 5),
            "val_normal_fp_prob": round(val_fp_prob / vb, 5),
            "val_combined": round(val_metric, 5),
            "best_val_combined": round(best_val_loss, 5),
            "is_best": bool(is_best),
        }
        history.append(row)
        print(
            f"Epoch {epoch + 1:03d}/{total_epochs} | train={row['train_total']:.4f} "
            f"(L2={row['train_l2']:.4f}, SSIM={row['train_ssim']:.4f}, Focal={row['train_focal']:.4f}) "
            f"| val_comb={row['val_combined']:.4f} (best={row['best_val_combined']:.4f}, fp={row['val_normal_fp_prob']:.4f})"
            f"{' *BEST*' if is_best else ''}"
        )

        # Now latest.pt, best.pt, and epoch_XXX.pt all store the exact up-to-date best_val_loss
        save_checkpoint(out_dir / "latest.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, resolved_cfg, metadata, history)
        if is_best:
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, resolved_cfg, metadata, history)
        if (epoch + 1) % save_every == 0:
            save_checkpoint(out_dir / f"epoch_{epoch + 1:03d}.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, resolved_cfg, metadata, history)

        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "experiment_name": resolved_cfg["experiment_name"],
        "synthetic_mode": resolved_cfg["synthetic_mode"],
        "train_manifest": metadata["train_manifest"],
        "device": str(device),
        "epochs_completed": len(history),
        "best_val_combined": round(best_val_loss, 5),
        "elapsed_seconds": elapsed,
        "output_dir": str(out_dir),
        "best_checkpoint": str(out_dir / "best.pt"),
        "latest_checkpoint": str(out_dir / "latest.pt"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DRAEM (Random or Structure-Guided) from YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = train_draem(
        cfg,
        resume_path=args.resume,
        epochs_override=args.epochs,
        train_manifest_override=args.train_manifest,
        output_dir_override=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
