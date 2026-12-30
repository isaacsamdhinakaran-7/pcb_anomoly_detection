"""Clean, self-contained PyTorch implementation of DRAEM (Zavrtanik et al., ICCV 2021).

Components:
- ReconstructiveSubNetwork: Encoder-Decoder denoising autoencoder trained to reconstruct normal PCB.
- DiscriminativeSubNetwork: UNet segmentation head predicting pixel-wise anomaly mask from concat(input, recon).
- SSIMLoss + FocalLoss: Standard DRAEM training objective (L2 + SSIM + Focal).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ReconstructiveSubNetwork(nn.Module):
    """Autoencoder trained to restore synthetic anomalies back to normal PCB appearance."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_width: int = 64):
        super().__init__()
        self.b1 = EncoderBlock(in_channels, base_width)
        self.b2 = EncoderBlock(base_width, base_width * 2)
        self.b3 = EncoderBlock(base_width * 2, base_width * 4)
        self.b4 = EncoderBlock(base_width * 4, base_width * 8)
        self.bottleneck = EncoderBlock(base_width * 8, base_width * 8)
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True), nn.Conv2d(base_width * 8, base_width * 8, 3, padding=1), nn.BatchNorm2d(base_width * 8), nn.ReLU(inplace=True))
        self.d4 = EncoderBlock(base_width * 8, base_width * 4)

        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True), nn.Conv2d(base_width * 4, base_width * 4, 3, padding=1), nn.BatchNorm2d(base_width * 4), nn.ReLU(inplace=True))
        self.d3 = EncoderBlock(base_width * 4, base_width * 2)

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True), nn.Conv2d(base_width * 2, base_width * 2, 3, padding=1), nn.BatchNorm2d(base_width * 2), nn.ReLU(inplace=True))
        self.d2 = EncoderBlock(base_width * 2, base_width)

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True), nn.Conv2d(base_width, base_width, 3, padding=1), nn.BatchNorm2d(base_width), nn.ReLU(inplace=True))
        self.d1 = EncoderBlock(base_width, base_width)

        self.out_conv = nn.Conv2d(base_width, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.b1(x))
        x = self.pool(self.b2(x))
        x = self.pool(self.b3(x))
        x = self.pool(self.b4(x))
        x = self.bottleneck(x)

        x = self.d4(self.up4(x))
        x = self.d3(self.up3(x))
        x = self.d2(self.up2(x))
        x = self.d1(self.up1(x))
        return torch.sigmoid(self.out_conv(x))


class DiscriminativeSubNetwork(nn.Module):
    """UNet with skip connections predicting 2-class anomaly segmentation logits."""

    def __init__(self, in_channels: int = 6, out_channels: int = 2, base_width: int = 64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = EncoderBlock(in_channels, base_width)
        self.e2 = EncoderBlock(base_width, base_width * 2)
        self.e3 = EncoderBlock(base_width * 2, base_width * 4)
        self.e4 = EncoderBlock(base_width * 4, base_width * 8)
        self.bottleneck = EncoderBlock(base_width * 8, base_width * 8)

        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d4 = EncoderBlock(base_width * 8 + base_width * 8, base_width * 4)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d3 = EncoderBlock(base_width * 4 + base_width * 4, base_width * 2)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d2 = EncoderBlock(base_width * 2 + base_width * 2, base_width)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.d1 = EncoderBlock(base_width + base_width, base_width)

        self.out_conv = nn.Conv2d(base_width, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.bottleneck(self.pool(s4))

        x = self.d4(torch.cat([self.up4(b), s4], dim=1))
        x = self.d3(torch.cat([self.up3(x), s3], dim=1))
        x = self.d2(torch.cat([self.up2(x), s2], dim=1))
        x = self.d1(torch.cat([self.up1(x), s1], dim=1))
        return self.out_conv(x)


class DRAEM(nn.Module):
    """Combined DRAEM model wrapping reconstructive + discriminative subnetworks."""

    def __init__(self, base_width_recon: int = 64, base_width_disc: int = 64):
        super().__init__()
        self.reconstructive = ReconstructiveSubNetwork(3, 3, base_width=base_width_recon)
        self.discriminative = DiscriminativeSubNetwork(6, 2, base_width=base_width_disc)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recon = self.reconstructive(x)
        joined = torch.cat([recon, x], dim=1)
        logits = self.discriminative(joined)
        return recon, logits

    @torch.no_grad()
    def predict_anomaly_map(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(anomaly_map [B,H,W] in [0,1], image_score [B])`."""
        _, logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)[:, 1]  # anomaly class probability
        # Image score: average of top-k pixels (or max after mild smoothing to reduce single-pixel noise)
        smoothed = F.avg_pool2d(probs.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)
        img_scores = smoothed.flatten(1).max(dim=1).values
        return smoothed, img_scores


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss: returns `1 - mean(SSIM)`."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute in FP32 for numerical stability under CUDA AMP mixed precision
        pred_f = pred.float()
        target_f = target.float()
        c = pred_f.shape[1]
        window = _gaussian_window(self.window_size, self.sigma, c, device=pred_f.device)
        pad = self.window_size // 2
        c1, c2 = 0.01 ** 2, 0.03 ** 2

        mu1 = F.conv2d(pred_f, window, padding=pad, groups=c)
        mu2 = F.conv2d(target_f, window, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

        sigma1_sq = F.conv2d(pred_f * pred_f, window, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(target_f * target_f, window, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(pred_f * target_f, window, padding=pad, groups=c) - mu1_mu2

        num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / (den + 1e-8)
        return 1.0 - ssim_map.mean()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss for highly imbalanced tiny PCB defect masks."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        # Compute in FP32 for numerical stability under CUDA AMP mixed precision
        target = target_mask.squeeze(1).long()
        log_probs = F.log_softmax(logits.float(), dim=1)
        probs = torch.exp(log_probs)

        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)

        weight = torch.where(target == 1, 1.0 - self.alpha, self.alpha)
        loss = -weight * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * log_pt
        return loss.mean()
