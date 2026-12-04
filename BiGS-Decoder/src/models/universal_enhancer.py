"""
universal_enhancer.py
=====================
Codec-agnostic, compute-scalable post-decoder enhancer for ANY decoded video stream
(H.264, H.265/HEVC, VP9, AV1, or neural codecs).

Generalizes BiGS-Decoder's two core ideas to universal bitstreams:
  1. FrameSalienceRouter: derives a spatial priority mask directly from decoded
     temporal differences and spatial high-frequency gradients (no codec latents needed).
  2. UniversalAdaptiveEnhancer: channel-sliced residual network (8..32 ch) applied
     selectively to the top-K% salient macro-blocks controlled by continuous q in [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameSalienceRouter:
    """Derives spatial refinement masks from any decoded RGB frame pair."""

    @staticmethod
    def get_mask(
        prev_rgb: torch.Tensor,
        curr_rgb: torch.Tensor,
        ratio: float = 0.5,
        block_size: int = 16,
    ) -> torch.Tensor:
        """
        Compute binary salience mask [B, 1, H, W] from decoded frames.

        Args:
            prev_rgb: [B, 3, H, W] in [0, 1]
            curr_rgb: [B, 3, H, W] in [0, 1]
            ratio: fraction of macro-blocks to refine in [0.0, 1.0]
            block_size: macro-block pooling size (default 16)
        """
        ratio = max(0.0, min(1.0, float(ratio)))
        B, _, H, W = curr_rgb.shape

        if ratio <= 0.0:
            return torch.zeros((B, 1, H, W), device=curr_rgb.device, dtype=curr_rgb.dtype)
        if ratio >= 1.0:
            return torch.ones((B, 1, H, W), device=curr_rgb.device, dtype=curr_rgb.dtype)

        with torch.no_grad():
            # 1. Temporal motion / change energy
            temp_diff = torch.mean(torch.abs(curr_rgb - prev_rgb), dim=1, keepdim=True)

            # 2. Spatial edge / texture energy (finite-difference gradient)
            gray = torch.mean(curr_rgb, dim=1, keepdim=True)
            dx = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0))
            dy = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1))
            spatial_grad = dx + dy

            salience = (temp_diff + 1e-4) * (spatial_grad + 1e-4)

            # 3. Macro-block pooling (fallback to smaller kernel if frame < block_size)
            k_sz = min(block_size, H, W)
            pooled = F.avg_pool2d(salience, kernel_size=k_sz, stride=k_sz)
            flat = pooled.view(B, -1)

            k = max(1, int(flat.shape[1] * ratio))
            threshold = torch.kthvalue(flat, flat.shape[1] - k + 1, dim=1).values.view(B, 1, 1, 1)
            block_mask = (pooled >= threshold).float()

            return F.interpolate(block_mask, size=(H, W), mode="nearest")


class UniversalAdaptiveEnhancer(nn.Module):
    """
    Channel-sliced residual post-processor for any decoded video stream.
    Supports continuous quality q in [0.0, 1.0] -> channels in [8, max_channels].
    """

    def __init__(self, min_channels: int = 8, max_channels: int = 32):
        super().__init__()
        self.min_channels = min_channels
        self.max_channels = max_channels
        self.conv_in = nn.Conv2d(3, max_channels, 3, padding=1)
        self.conv_mid = nn.Conv2d(max_channels, max_channels, 3, padding=1)
        self.conv_out = nn.Conv2d(max_channels, 3, 3, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        # Start as exact identity so untrained usage never degrades any codec
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def quality_to_channels(self, quality: float) -> int:
        q = max(0.0, min(1.0, float(quality)))
        return self.min_channels + int(round(q * (self.max_channels - self.min_channels)))

    def forward(
        self,
        curr_rgb: torch.Tensor,
        prev_rgb: torch.Tensor = None,
        quality: float = 1.0,
        salience_ratio: float = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply compute-scalable enhancement to any decoded RGB frame.

        Returns:
            (enhanced_rgb, salience_mask)
        """
        q = max(0.0, min(1.0, float(quality)))
        ratio = q if salience_ratio is None else max(0.0, min(1.0, float(salience_ratio)))
        if prev_rgb is None:
            prev_rgb = curr_rgb

        mask = FrameSalienceRouter.get_mask(prev_rgb, curr_rgb, ratio=ratio)
        if mask.max() == 0.0:
            return curr_rgb, mask

        ch = self.quality_to_channels(q)

        w1 = self.conv_in.weight[:ch, :, :, :]
        b1 = self.conv_in.bias[:ch]
        h = self.act(F.conv2d(curr_rgb, w1, b1, padding=1))

        w2 = self.conv_mid.weight[:ch, :ch, :, :]
        b2 = self.conv_mid.bias[:ch]
        h = self.act(F.conv2d(h, w2, b2, padding=1))

        w3 = self.conv_out.weight[:, :ch, :, :]
        b3 = self.conv_out.bias
        delta = F.conv2d(h, w3, b3, padding=1)

        out = torch.clamp(curr_rgb + mask * delta, 0.0, 1.0)
        return out, mask
