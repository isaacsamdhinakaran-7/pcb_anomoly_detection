"""Fit PatchCore normal-only memory bank and save artifact with metadata for unified evaluation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from ..models.draem_dataset import PCBManifestDataset
from ..models.patchcore import PatchCore


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def run_patchcore_fit(
    cfg: dict,
    train_manifest_override: str | None = None,
    output_dir_override: str | None = None,
) -> dict:
    resolved_cfg = copy.deepcopy(cfg)
    data_cfg = resolved_cfg["data"]
    model_cfg = resolved_cfg["model"]

    if train_manifest_override:
        data_cfg["train_manifest"] = str(train_manifest_override)
    if output_dir_override:
        resolved_cfg["output_dir"] = str(output_dir_override)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(resolved_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    train_manifest = Path(data_cfg["train_manifest"])
    ds = PCBManifestDataset(
        visa_root=Path(data_cfg["visa_root"]),
        manifest_path=train_manifest,
        img_size=tuple(data_cfg["img_size"]),
        normalize_imagenet=True,
        forbid_anomalies=True,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    model = PatchCore(
        backbone_name=model_cfg["backbone"],
        layers=tuple(model_cfg["layers"]),
        coreset_sampling_ratio=float(model_cfg["coreset_sampling_ratio"]),
        num_neighbors=int(model_cfg["num_neighbors"]),
        gaussian_sigma=float(model_cfg["gaussian_sigma"]),
        seed=int(resolved_cfg["seed"]),
    )

    t0 = time.time()
    stats = model.fit(loader, device=device, augment_180=bool(data_cfg.get("augment_bank_with_180", True)))
    elapsed = round(time.time() - t0, 2)

    metadata = {
        "model_type": "patchcore",
        "experiment_name": str(resolved_cfg["experiment_name"]),
        "train_manifest": train_manifest.as_posix(),
        "train_manifest_sha256": _sha256_file(train_manifest) if train_manifest.exists() else "",
        "img_size": [int(v) for v in data_cfg["img_size"]],
        "augment_bank_with_180": bool(data_cfg.get("augment_bank_with_180", True)),
        "backbone": str(model_cfg["backbone"]),
        "layers": list(model_cfg["layers"]),
        "coreset_sampling_ratio": float(model_cfg["coreset_sampling_ratio"]),
        "seed": int(resolved_cfg["seed"]),
    }

    bank_path = out_dir / "memory_bank.pt"
    model.save_bank(bank_path, metadata=metadata)
    bank_mb = round(bank_path.stat().st_size / (1024 * 1024), 2)

    summary = {
        "experiment_name": resolved_cfg["experiment_name"],
        "backbone": model_cfg["backbone"],
        "train_manifest": train_manifest.as_posix(),
        "device": str(device),
        "train_images": len(ds),
        "augment_bank_with_180": bool(data_cfg.get("augment_bank_with_180", True)),
        "fit_seconds": elapsed,
        "output_dir": str(out_dir),
        "bank_path": str(bank_path),
        "bank_size_mb": bank_mb,
        **stats,
    }
    (out_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit PatchCore normal-only memory bank.")
    parser.add_argument("--config", type=Path, default=Path("configs/patchcore.yaml"))
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = run_patchcore_fit(
        cfg,
        train_manifest_override=args.train_manifest,
        output_dir_override=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
