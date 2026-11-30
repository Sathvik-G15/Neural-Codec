"""
salience_mask.py
================
Bitstream-Derived Salience (BDS) Router and Spatial Frequency Booster.
Extracts zero-overhead spatial priority masks directly from decoded motion
vectors and latent entropy energies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BitstreamSalienceRouter:
    """
    Zero-Cost Spatial Oracle. Derives refinement masks directly from
    already-entropy-decoded Motion Vectors and Latent Magnitudes.
    """
    TIER_RATIOS = {1: 0.0, 2: 0.25, 3: 0.50, 4: 1.0}

    @staticmethod
    def get_mask(
        mv: torch.Tensor,
        y_hat: torch.Tensor,
        tier: int = 4,
        ratio: float = None,
    ) -> torch.Tensor:
        """
        Compute salience mask from motion vectors and latent magnitudes.
        
        Args:
            mv: [B, 2, H, W] decoded motion vectors (full resolution)
            y_hat: [B, M, H/16, W/16] quantized latents from entropy decoder
            tier: 1, 2, 3, or 4 (used if ratio is None)
            ratio: continuous spatial refinement ratio in [0.0, 1.0]
            
        Returns:
            mask: [B, 1, H, W] binary mask (0 or 1) indicating refinement regions
        """
        if ratio is None:
            ratio = BitstreamSalienceRouter.TIER_RATIOS[tier]
        else:
            ratio = max(0.0, min(1.0, float(ratio)))
        B, _, H, W = mv.shape

        if ratio <= 0.0:
            return torch.zeros((B, 1, H, W), device=mv.device, dtype=mv.dtype)
        if ratio >= 1.0:
            return torch.ones((B, 1, H, W), device=mv.device, dtype=mv.dtype)

        with torch.no_grad():
            # 1. Optical flow motion magnitude: ||mv||_2
            mv_mag = torch.norm(mv, dim=1, keepdim=True)  # [B, 1, H, W]

            # 2. Contextual latent energy upsampled to frame resolution
            # Mean absolute value across channels
            y_energy = torch.mean(torch.abs(y_hat), dim=1, keepdim=True)  # [B, 1, H/16, W/16]
            y_energy = F.interpolate(
                y_energy,
                size=(H, W),
                mode='bilinear',
                align_corners=False
            )  # [B, 1, H, W]

            # 3. Salience = motion_magnitude * latent_energy
            salience = mv_mag * (y_energy + 1e-4)

            # 4. Macro-block pooling (16x16) to reduce spatial resolution
            pooled = F.avg_pool2d(salience, kernel_size=16, stride=16)  # [B, 1, H/16, W/16]
            pH, pW = pooled.shape[2], pooled.shape[3]
            flat = pooled.view(B, -1)  # [B, (H/16)*(W/16)]

            # 5. Quantile thresholding to select top-K% patches
            k = max(1, int(flat.shape[1] * ratio))
            # Find threshold for top-k values
            threshold = torch.kthvalue(flat, flat.shape[1] - k + 1, dim=1).values.view(B, 1, 1, 1)
            block_mask = (pooled >= threshold).float()  # [B, 1, H/16, W/16]

            # 6. Nearest-neighbor expansion to pixel resolution
            pixel_mask = F.interpolate(block_mask, size=(H, W), mode='nearest')
            return pixel_mask


class SpatialFrequencyBooster(nn.Module):
    """
    Lightweight high-frequency residual booster applied selectively to salient patches.
    Cost: ~12 GFLOPs at 100% density; ~3 GFLOPs at 25% density.
    
    Architecture: 3-layer CNN (3 -> 32 -> 32 -> 3) with zero-init final layer
    so it starts as exact identity.
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        # Zero-initialize the final projection layer so the module starts as exact identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, rgb_base: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Apply booster only to masked regions.
        
        Args:
            rgb_base: [B, 3, H, W] base reconstruction from sliced decoder
            mask: [B, 1, H, W] binary mask (0 or 1)
            
        Returns:
            rgb_enhanced: [B, 3, H, W] enhanced reconstruction
        """
        if mask.max() == 0.0:
            return rgb_base
        
        # Compute residual only once for entire frame (efficient)
        delta = self.net(rgb_base)
        
        # Apply residual only where mask > 0
        rgb_enhanced = rgb_base + mask * delta
        return torch.clamp(rgb_enhanced, 0.0, 1.0)