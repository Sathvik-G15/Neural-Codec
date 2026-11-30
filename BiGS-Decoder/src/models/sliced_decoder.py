"""
sliced_decoder.py
=================
Channel-Sliced (Any-Width) Contextual Decoder for DCVC.
Replaces fixed contextualDecoder_part1 and contextualDecoder_part2 with a
slimmable convolutional pipeline supporting dynamic channel widths:
  Tier 1: 16 channels  (~10-12 GFLOPs)
  Tier 2: 32 channels  (~40-45 GFLOPs)
  Tier 3: 48 channels  (~90-95 GFLOPs)
  Tier 4: 64 channels  (~156 GFLOPs)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .video_net import ResBlock, GDN
from ..layers.layers import subpel_conv3x3


class SlicedContextualDecoder(nn.Module):
    TIER_CHANNELS = {1: 16, 2: 32, 3: 48, 4: 64}

    def __init__(self, out_channel_M: int = 96, max_N: int = 64):
        super().__init__()
        self.out_channel_M = out_channel_M
        self.max_N = max_N

        # Part 1: Upsampling pathway (M=96 -> max_N=64)
        # 4x subpel_conv3x3 (each: Conv2d + PixelShuffle) with IGDN
        # subpel_conv3x3(in_ch, out_ch, 2) = Conv2d(in_ch, out_ch*4, 3, padding=1) + PixelShuffle(2)
        self.up1 = subpel_conv3x3(out_channel_M, max_N, 2)
        self.gdn1 = GDN(max_N, inverse=True)
        self.up2 = subpel_conv3x3(max_N, max_N, 2)
        self.gdn2 = GDN(max_N, inverse=True)
        self.res1 = ResBlock(max_N, max_N, 3)
        self.up3 = subpel_conv3x3(max_N, max_N, 2)
        self.gdn3 = GDN(max_N, inverse=True)
        self.res2 = ResBlock(max_N, max_N, 3)
        self.up4 = subpel_conv3x3(max_N, max_N, 2)

        # Part 2: Context fusion pathway (2*max_N -> RGB)
        self.fuse_conv = nn.Conv2d(max_N * 2, max_N, 3, stride=1, padding=1)
        self.fuse_res1 = ResBlock(max_N, max_N, 3)
        self.fuse_res2 = ResBlock(max_N, max_N, 3)
        self.out_conv  = nn.Conv2d(max_N, 3, 3, stride=1, padding=1)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward_part1(self, y_hat: torch.Tensor, ch: int) -> torch.Tensor:
        """Upsamples quantised latent y_hat to spatial feature representation.
        
        Args:
            y_hat: [B, out_channel_M, H/16, W/16]
            ch: target channel count for this tier
            
        Returns:
            features: [B, ch, H, W]
        """
        # Layer 1: M -> ch (via subpel_conv3x3: Conv2d(M, ch*4) + PixelShuffle(2))
        # up1[0] is the Conv2d inside subpel_conv3x3
        w = self.up1[0].weight[:ch * 4, :self.out_channel_M, :, :]
        b = self.up1[0].bias[:ch * 4] if self.up1[0].bias is not None else None
        x = F.conv2d(y_hat, w, b, padding=1)
        x = F.pixel_shuffle(x, 2)
        x = self._sliced_gdn(self.gdn1, x, ch)

        # Layer 2: ch -> ch
        w = self.up2[0].weight[:ch * 4, :ch, :, :]
        b = self.up2[0].bias[:ch * 4] if self.up2[0].bias is not None else None
        x = F.conv2d(x, w, b, padding=1)
        x = F.pixel_shuffle(x, 2)
        x = self._sliced_gdn(self.gdn2, x, ch)

        # ResBlock 1
        x = self._sliced_resblock(self.res1, x, ch)

        # Layer 3: ch -> ch
        w = self.up3[0].weight[:ch * 4, :ch, :, :]
        b = self.up3[0].bias[:ch * 4] if self.up3[0].bias is not None else None
        x = F.conv2d(x, w, b, padding=1)
        x = F.pixel_shuffle(x, 2)
        x = self._sliced_gdn(self.gdn3, x, ch)

        # ResBlock 2
        x = self._sliced_resblock(self.res2, x, ch)

        # Layer 4: ch -> ch
        w = self.up4[0].weight[:ch * 4, :ch, :, :]
        b = self.up4[0].bias[:ch * 4] if self.up4[0].bias is not None else None
        x = F.conv2d(x, w, b, padding=1)
        x = F.pixel_shuffle(x, 2)
        return x

    def forward_part2(self, features: torch.Tensor, context: torch.Tensor, ch: int) -> torch.Tensor:
        """Fuses upsampled features with temporal context into RGB output.
        
        Args:
            features: [B, ch, H, W] from forward_part1
            context: [B, 64, H, W] full context (always 64 channels from motion compensation)
            ch: target channel count for this tier
            
        Returns:
            rgb: [B, 3, H, W]
        """
        # Slice features and context to ch channels
        f_sub = features[:, :ch, :, :]
        c_sub = context[:, :ch, :, :]
        x = torch.cat([f_sub, c_sub], dim=1)  # [B, 2*ch, H, W]

        # Sliced fusion conv: (2*ch -> ch)
        w_fuse = self.fuse_conv.weight[:ch, :ch * 2, :, :]
        b_fuse = self.fuse_conv.bias[:ch]
        h = self.lrelu(F.conv2d(x, w_fuse, b_fuse, padding=1))

        # Sliced residual blocks
        h = self._sliced_resblock(self.fuse_res1, h, ch)
        h = self._sliced_resblock(self.fuse_res2, h, ch)

        # Sliced output conv to RGB (ch -> 3)
        w_out = self.out_conv.weight[:, :ch, :, :]
        b_out = self.out_conv.bias
        rgb = F.conv2d(h, w_out, b_out, padding=1)
        return torch.clamp(rgb, 0.0, 1.0)

    def quality_to_channels(self, quality: float) -> int:
        """Map continuous quality q in [0.0, 1.0] to channel width in [16, max_N]."""
        q = max(0.0, min(1.0, float(quality)))
        min_ch = min(16, self.max_N)
        ch = min_ch + int(round(q * (self.max_N - min_ch)))
        return max(1, min(self.max_N, ch))

    def forward(
        self,
        y_hat: torch.Tensor,
        context: torch.Tensor,
        tier: int = 4,
        ch: int = None,
        quality: float = None,
    ) -> torch.Tensor:
        """Full forward pass at discrete tier, continuous quality, or explicit channel width.
        
        Args:
            y_hat: [B, 96, H/16, W/16] quantized latent from entropy decoder
            context: [B, 64, H, W] motion-compensated context (always 64 channels)
            tier: 1, 2, 3, or 4 (used if ch and quality are None)
            ch: explicit channel count in [1, max_N]
            quality: continuous quality in [0.0, 1.0] (used if ch is None)
            
        Returns:
            recon: [B, 3, H, W] reconstructed frame
        """
        if ch is not None:
            target_ch = max(1, min(self.max_N, int(ch)))
        elif quality is not None:
            target_ch = self.quality_to_channels(quality)
        else:
            target_ch = self.TIER_CHANNELS[tier]
        features = self.forward_part1(y_hat, target_ch)
        recon = self.forward_part2(features, context, target_ch)
        return recon

    def _sliced_resblock(self, resblock: ResBlock, x: torch.Tensor, ch: int) -> torch.Tensor:
        """Apply ResBlock with sliced weights.
        
        ResBlock structure (from video_net.py):
        - relu1 -> conv1 -> relu2 -> conv2 -> (+ identity)
        - conv1: [out_ch, in_ch, k, k]
        - conv2: [out_ch, out_ch, k, k]
        - adapt_conv: [out_ch, in_ch, 1, 1] (if in_ch != out_ch)
        """
        # conv1: in_ch -> out_ch
        w1 = resblock.conv1.weight[:ch, :ch, :, :]
        b1 = resblock.conv1.bias[:ch] if resblock.conv1.bias is not None else None
        res = resblock.relu1(x)
        res = F.conv2d(res, w1, b1, padding=1)
        res = resblock.relu2(res)
        
        # conv2: out_ch -> out_ch
        w2 = resblock.conv2.weight[:ch, :ch, :, :]
        b2 = resblock.conv2.bias[:ch] if resblock.conv2.bias is not None else None
        res = F.conv2d(res, w2, b2, padding=1)
        
        # Handle identity connection
        if resblock.adapt_conv is not None:
            w_adapt = resblock.adapt_conv.weight[:ch, :ch, :, :]
            b_adapt = resblock.adapt_conv.bias[:ch] if resblock.adapt_conv.bias is not None else None
            identity = F.conv2d(x, w_adapt, b_adapt, padding=0)  # 1x1 conv
        else:
            identity = x
        return identity + res

    def _sliced_gdn(self, gdn: GDN, x: torch.Tensor, ch: int) -> torch.Tensor:
        """Sliced Generalized Divisive Normalization (inverse only for decoder).
        
        The video_net GDN stores gamma as [ch, ch] and reshapes to [ch, ch, 1, 1] in forward.
        """
        # Only inverse GDN is used in decoder (inverse=True)
        if gdn.inverse:
            # Slice parameters
            beta = gdn.beta[:ch]
            gamma = gdn.gamma[:ch, :ch]  # [ch, ch]
            
            # Apply bounds (from GDN.forward)
            beta_bound = gdn.beta_bound
            gamma_bound = gdn.gamma_bound
            pedestal = gdn.pedestal
            
            # Reparam: beta = max(beta, beta_bound)^2 - pedestal
            beta = torch.max(beta, torch.tensor(beta_bound, device=beta.device, dtype=beta.dtype))
            beta = beta**2 - pedestal
            
            # Reparam: gamma = max(gamma, gamma_bound)^2 - pedestal
            gamma = torch.max(gamma, torch.tensor(gamma_bound, device=gamma.device, dtype=gamma.dtype))
            gamma = gamma**2 - pedestal
            gamma = gamma.view(ch, ch, 1, 1)  # Reshape for conv2d
            
            # Norm pool calculation: sqrt(conv2d(x^2, gamma, beta))
            x2 = x.pow(2)
            norm_ = F.conv2d(x2, gamma, beta)
            norm_ = torch.sqrt(torch.clamp(norm_, min=1e-6))
            return x * norm_
        else:
            return x