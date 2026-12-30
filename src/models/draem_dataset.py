"""PyTorch datasets for DRAEM (on-the-fly synthetic pairs) and PatchCore / evaluation.

CRITICAL SAFETY:
- Training datasets reject any manifest containing real anomalies (`is_anomaly == 1`).
- Real ground-truth masks in VisA pcb1 use instance IDs `[0, 1, 2, 3, 4]`, so evaluation
  ALWAYS binarizes masks with `(mask > 0)`.
- Random 180-degree rotation augmentation neutralizes the VisA pcb1 normal/anomaly orientation bias.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..synthetic.defect_generators import generate_random_defect, generate_structure_guided_defect
from ..synthetic.pcb_structure import detect_pcb_structure

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(img_rgb: np.ndarray, normalize_imagenet: bool = False) -> torch.Tensor:
    arr = img_rgb.astype(np.float32) / 255.0
    if normalize_imagenet:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class DRAEMTrainDataset(Dataset):
    """Generates `(clean_image, synthetic_image, anomaly_mask)` strictly from normal PCBs."""

    def __init__(
        self,
        visa_root: Path,
        manifest_path: Path,
        synthetic_mode: str = "random_v2",
        img_size: tuple[int, int] = (256, 256),  # (H, W)
        struct_work_size: tuple[int, int] = (512, 384),  # (W, H) for crisp OpenCV detection
        random_flip_180: bool = True,
        seed: int = 42,
        cache_structures: bool = True,
    ):
        if synthetic_mode not in {"random_v2", "structure_guided"}:
            raise ValueError(f"Unsupported synthetic_mode: {synthetic_mode}")

        df = pd.read_csv(manifest_path)
        if "is_anomaly" in df.columns and int(df["is_anomaly"].sum()) > 0:
            raise ValueError(f"LEAKAGE BLOCKED: Training manifest {manifest_path} contains real anomalies!")

        self.visa_root = Path(visa_root)
        self.paths = df["image"].astype(str).tolist()
        self.synthetic_mode = synthetic_mode
        self.img_h, self.img_w = int(img_size[0]), int(img_size[1])
        self.struct_work_size = struct_work_size
        self.random_flip_180 = random_flip_180
        self.base_seed = int(seed)
        self.epoch = 0

        self._rgb_cache: dict[int, np.ndarray] = {}
        self._struct_cache: dict[int, object] = {}

        if cache_structures and len(self.paths) <= 1000:
            for idx, rel in enumerate(self.paths):
                img = self._load_work_rgb(idx)
                self._rgb_cache[idx] = img
                self._struct_cache[idx] = detect_pcb_structure(img)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _load_work_rgb(self, idx: int) -> np.ndarray:
        if idx in self._rgb_cache:
            return self._rgb_cache[idx]
        bgr = cv2.imread(str(self.visa_root / self.paths[idx]))
        if bgr is None:
            raise FileNotFoundError(f"Image not found: {self.visa_root / self.paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, self.struct_work_size, interpolation=cv2.INTER_AREA)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx * 97)
        base_work = self._load_work_rgb(idx)
        alt_idx = int(rng.integers(0, len(self.paths)))
        alt_work = self._load_work_rgb(alt_idx)

        structure = self._struct_cache.get(idx)
        if structure is None:
            structure = detect_pcb_structure(base_work)

        if self.synthetic_mode == "random_v2":
            syn_work, mask_work, _ = generate_random_defect(base_work, structure, rng, alt_rgb=alt_work)
        else:
            syn_work, mask_work, _ = generate_structure_guided_defect(base_work, structure, rng, alt_rgb=alt_work)

        # Resize to model input resolution (W, H)
        base_img = cv2.resize(base_work, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        syn_img = cv2.resize(syn_work, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask_work, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        # Neutralize VisA pcb1 180-deg normal/anomaly orientation bias identically on all tensors
        if self.random_flip_180 and rng.random() < 0.5:
            base_img = cv2.rotate(base_img, cv2.ROTATE_180)
            syn_img = cv2.rotate(syn_img, cv2.ROTATE_180)
            mask = cv2.rotate(mask, cv2.ROTATE_180)

        return {
            "clean": _to_tensor(base_img, normalize_imagenet=False),
            "augmented": _to_tensor(syn_img, normalize_imagenet=False),
            "mask": torch.from_numpy(mask).unsqueeze(0).contiguous(),
            "path": self.paths[idx],
        }


class PCBManifestDataset(Dataset):
    """Loads normal/test PCB images + binarized masks for PatchCore fitting, validation, and testing."""

    def __init__(
        self,
        visa_root: Path,
        manifest_path: Path,
        img_size: tuple[int, int] = (256, 256),
        normalize_imagenet: bool = False,
        forbid_anomalies: bool = False,
    ):
        df = pd.read_csv(manifest_path)
        df["mask"] = df["mask"].fillna("")
        if "is_anomaly" not in df.columns:
            df["is_anomaly"] = (df["label"] != "normal").astype(int)
        if forbid_anomalies and int(df["is_anomaly"].sum()) > 0:
            raise ValueError(f"LEAKAGE BLOCKED: {manifest_path} contains real anomalies!")

        self.visa_root = Path(visa_root)
        self.df = df.reset_index(drop=True)
        self.img_h, self.img_w = int(img_size[0]), int(img_size[1])
        self.normalize_imagenet = normalize_imagenet

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        rel_img = str(row["image"])
        rel_mask = str(row["mask"]).strip()
        is_anom = int(row["is_anomaly"])

        bgr = cv2.imread(str(self.visa_root / rel_img))
        if bgr is None:
            raise FileNotFoundError(f"Image not found: {self.visa_root / rel_img}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)

        if is_anom == 1 and rel_mask:
            raw_mask = cv2.imread(str(self.visa_root / rel_mask), cv2.IMREAD_GRAYSCALE)
            if raw_mask is None:
                raise FileNotFoundError(f"Mask not found: {self.visa_root / rel_mask}")
            raw_mask = cv2.resize(raw_mask, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)
            # CRITICAL: VisA masks use instance IDs [0,1,2,3,4], always binarize with > 0!
            mask = (raw_mask > 0).astype(np.float32)
        else:
            mask = np.zeros((self.img_h, self.img_w), dtype=np.float32)

        return {
            "image": _to_tensor(rgb, normalize_imagenet=self.normalize_imagenet),
            "mask": torch.from_numpy(mask).unsqueeze(0).contiguous(),
            "label": is_anom,
            "defect_type": str(row["label"]),
            "path": rel_img,
        }
