"""Clean PyTorch PatchCore baseline (Roth et al., CVPR 2022) — trained on NORMAL images only.

Key steps:
1. Extract multi-scale mid-level patch features (e.g. WideResNet50 layer2 + layer3) using forward hooks.
2. Locally smooth & aggregate patch embeddings (3x3 avg pool).
3. Build memory bank from normal training images (optional 180-deg flip augmentation for VisA pcb1).
4. Reduce bank size with greedy k-center coreset subsampling.
5. Score test images via k-nearest-neighbor distance in L2 space + Gaussian spatial smoothing.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PatchCore(nn.Module):
    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        layers: tuple[str, ...] = ("layer2", "layer3"),
        coreset_sampling_ratio: float = 0.10,
        num_neighbors: int = 9,
        gaussian_sigma: float = 4.0,
        seed: int = 42,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.layers = tuple(layers)
        self.coreset_sampling_ratio = float(coreset_sampling_ratio)
        self.num_neighbors = int(num_neighbors)
        self.gaussian_sigma = float(gaussian_sigma)
        self.seed = int(seed)

        self.backbone = self._build_backbone(backbone_name)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self._features: dict[str, torch.Tensor] = {}
        for layer_name in self.layers:
            module = getattr(self.backbone, layer_name)
            module.register_forward_hook(self._make_hook(layer_name))

        self.memory_bank: torch.Tensor | None = None
        self.feature_map_size: tuple[int, int] | None = None

    def _build_backbone(self, name: str) -> nn.Module:
        if name == "wide_resnet50_2":
            return models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        if name == "resnet18":
            return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        if name == "resnet50":
            return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        raise ValueError(f"Unsupported backbone: {name}")

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self._features[name] = out
        return hook

    @torch.no_grad()
    def extract_patch_embeddings(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract locally-aware multi-scale patch descriptors. Returns `[B*H*W, C]` and `(H, W)`."""
        self._features.clear()
        _ = self.backbone(x)

        feat_list = [self._features[k] for k in self.layers]
        # Smooth each layer locally (PatchCore Eq. 1)
        target_h, target_w = feat_list[0].shape[-2:]
        aligned = []
        for f in feat_list:
            f_pool = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)
            if f_pool.shape[-2:] != (target_h, target_w):
                f_pool = F.interpolate(f_pool, size=(target_h, target_w), mode="bilinear", align_corners=False)
            aligned.append(f_pool)

        combined = torch.cat(aligned, dim=1)  # [B, C, H, W]
        b, c, h, w = combined.shape
        patches = combined.permute(0, 2, 3, 1).reshape(b * h * w, c)
        return patches, (h, w)

    @torch.no_grad()
    def _greedy_coreset(self, bank: torch.Tensor, target_size: int) -> torch.Tensor:
        """Memory-efficient greedy k-center coreset subsampling on active device."""
        n = bank.shape[0]
        if target_size >= n:
            return bank

        # Optional random projection to 128 dims strictly for fast distance selection
        rng = np.random.default_rng(self.seed)
        if bank.shape[1] > 128:
            proj = torch.from_numpy(rng.standard_normal((bank.shape[1], 128)).astype(np.float32)).to(bank.device)
            proj = proj / np.sqrt(128.0)
            pts = bank @ proj
        else:
            pts = bank

        selected_idx = [int(rng.integers(0, n))]
        min_dists = torch.cdist(pts, pts[selected_idx]).squeeze(1)

        for _ in range(1, target_size):
            next_idx = int(torch.argmax(min_dists).item())
            selected_idx.append(next_idx)
            new_dists = torch.cdist(pts, pts[next_idx:next_idx + 1]).squeeze(1)
            min_dists = torch.minimum(min_dists, new_dists)

        return bank[selected_idx].contiguous()

    @torch.no_grad()
    def fit(self, dataloader, device: torch.device, augment_180: bool = False) -> dict:
        """Build coreset-subsampled PatchCore memory bank from normal images only."""
        self.to(device)
        self.backbone.eval()
        all_patches = []

        for batch in dataloader:
            imgs = batch["image"].to(device)
            patches, hw = self.extract_patch_embeddings(imgs)
            all_patches.append(patches.cpu())
            self.feature_map_size = hw

            if augment_180:
                imgs_rot = torch.rot90(imgs, k=2, dims=(-2, -1))
                patches_rot, _ = self.extract_patch_embeddings(imgs_rot)
                all_patches.append(patches_rot.cpu())

        full_bank = torch.cat(all_patches, dim=0)
        full_count = int(full_bank.shape[0])
        target_count = max(128, int(round(full_count * self.coreset_sampling_ratio)))

        # Run coreset on GPU when memory-safe, otherwise fall back to CPU to prevent T4 OOM on train_full
        if full_count <= 300_000 and device.type == "cuda":
            coreset = self._greedy_coreset(full_bank.to(device), target_count)
            torch.cuda.empty_cache()
        else:
            coreset = self._greedy_coreset(full_bank, target_count)
        self.memory_bank = coreset.cpu()

        return {
            "full_bank_patches": full_count,
            "coreset_patches": int(self.memory_bank.shape[0]),
            "embedding_dim": int(self.memory_bank.shape[1]),
            "feature_map_size": list(self.feature_map_size),
        }

    @torch.no_grad()
    def predict_batch(self, imgs: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        """Score a batch of images. Returns `(anomaly_maps [B,H,W], image_scores [B])`."""
        if self.memory_bank is None or self.feature_map_size is None:
            raise RuntimeError("PatchCore memory bank is empty. Call fit() or load_bank() first.")

        imgs = imgs.to(device)
        b, _, img_h, img_w = imgs.shape
        bank = self.memory_bank.to(device)
        patches, (fh, fw) = self.extract_patch_embeddings(imgs)

        # Compute exact L2 distances in chunks to stay VRAM-safe
        k = min(self.num_neighbors, bank.shape[0])
        min_dists = []
        chunk_size = 512
        for start in range(0, patches.shape[0], chunk_size):
            sub = patches[start:start + chunk_size]
            dists = torch.cdist(sub, bank)
            topk_d, _ = torch.topk(dists, k=k, dim=1, largest=False)
            # PatchCore uses nearest-neighbor distance for map, reweighted kNN for image score
            min_dists.append(topk_d[:, 0])
        patch_scores = torch.cat(min_dists, dim=0).reshape(b, 1, fh, fw)

        upsampled = F.interpolate(patch_scores, size=(img_h, img_w), mode="bilinear", align_corners=False).squeeze(1)
        amaps = upsampled.cpu().numpy()

        img_scores = np.zeros(b, dtype=np.float32)
        for i in range(b):
            if self.gaussian_sigma > 0:
                amaps[i] = gaussian_filter(amaps[i], sigma=self.gaussian_sigma)
            img_scores[i] = float(amaps[i].max())

        return amaps, img_scores

    def save_bank(self, path, metadata: dict | None = None) -> None:
        torch.save(
            {
                "backbone_name": self.backbone_name,
                "layers": self.layers,
                "coreset_sampling_ratio": self.coreset_sampling_ratio,
                "num_neighbors": self.num_neighbors,
                "gaussian_sigma": self.gaussian_sigma,
                "feature_map_size": self.feature_map_size,
                "memory_bank": self.memory_bank,
                "metadata": metadata or {},
            },
            path,
        )

    def load_bank(self, path) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=False)
        saved_backbone = state.get("backbone_name")
        saved_layers = tuple(state.get("layers", ()))
        if saved_backbone and saved_backbone != self.backbone_name:
            raise ValueError(
                f"PatchCore backbone mismatch: bank={saved_backbone!r} != model={self.backbone_name!r}"
            )
        if saved_layers and saved_layers != self.layers:
            raise ValueError(
                f"PatchCore layers mismatch: bank={saved_layers!r} != model={self.layers!r}"
            )
        self.memory_bank = state["memory_bank"]
        self.feature_map_size = tuple(state["feature_map_size"])
        self.num_neighbors = int(state.get("num_neighbors", self.num_neighbors))
        self.gaussian_sigma = float(state.get("gaussian_sigma", self.gaussian_sigma))
        return state.get("metadata", {})
