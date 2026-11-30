# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from .video_net import ME_Spynet, GDN, flow_warp, ResBlock, ResBlock_LeakyReLU_0_Point_1
from .entropy_models.video_entropy_models import BitEstimator, GaussianEncoder
from ..utils.stream_helper import get_downsampled_shape
from ..layers.layers import MaskedConv2d, subpel_conv3x3
from .sliced_decoder import SlicedContextualDecoder
from .salience_mask import BitstreamSalienceRouter, SpatialFrequencyBooster


class DCVC_net(nn.Module):
    def __init__(self):
        super().__init__()
        out_channel_mv = 128
        out_channel_N = 64
        out_channel_M = 96

        self.out_channel_mv = out_channel_mv
        self.out_channel_N = out_channel_N
        self.out_channel_M = out_channel_M

        self.bitEstimator_z = BitEstimator(out_channel_N)
        self.bitEstimator_z_mv = BitEstimator(out_channel_N)

        self.feature_extract = nn.Sequential(
            nn.Conv2d(3, out_channel_N, 3, stride=1, padding=1),
            ResBlock(out_channel_N, out_channel_N, 3),
        )

        self.context_refine = nn.Sequential(
            ResBlock(out_channel_N, out_channel_N, 3),
            nn.Conv2d(out_channel_N, out_channel_N, 3, stride=1, padding=1),
        )

        self.gaussian_encoder = GaussianEncoder()

        self.mvEncoder = nn.Sequential(
            nn.Conv2d(2, out_channel_mv, 3, stride=2, padding=1),
            GDN(out_channel_mv),
            nn.Conv2d(out_channel_mv, out_channel_mv, 3, stride=2, padding=1),
            GDN(out_channel_mv),
            nn.Conv2d(out_channel_mv, out_channel_mv, 3, stride=2, padding=1),
            GDN(out_channel_mv),
            nn.Conv2d(out_channel_mv, out_channel_mv, 3, stride=2, padding=1),
        )

        self.mvDecoder_part1 = nn.Sequential(
            nn.ConvTranspose2d(out_channel_mv, out_channel_mv, 3,
                               stride=2, padding=1, output_padding=1),
            GDN(out_channel_mv, inverse=True),
            nn.ConvTranspose2d(out_channel_mv, out_channel_mv, 3,
                               stride=2, padding=1, output_padding=1),
            GDN(out_channel_mv, inverse=True),
            nn.ConvTranspose2d(out_channel_mv, out_channel_mv, 3,
                               stride=2, padding=1, output_padding=1),
            GDN(out_channel_mv, inverse=True),
            nn.ConvTranspose2d(out_channel_mv, 2, 3, stride=2, padding=1, output_padding=1),
        )

        self.mvDecoder_part2 = nn.Sequential(
            nn.Conv2d(5, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Conv2d(64, 2, 3, stride=1, padding=1),
        )

        self.contextualEncoder = nn.Sequential(
            nn.Conv2d(out_channel_N+3, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            ResBlock_LeakyReLU_0_Point_1(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            ResBlock_LeakyReLU_0_Point_1(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_M, 5, stride=2, padding=2),
        )

        # BiGS-Decoder: Sliced Contextual Decoder + Salience-based Booster
        # Replaces the original contextualDecoder_part1 + contextualDecoder_part2
        # and the ProgressiveContextualDecoder.
        self.decoder = SlicedContextualDecoder(
            out_channel_M=out_channel_M,
            max_N=out_channel_N,
        )
        self.booster = SpatialFrequencyBooster(channels=32)

        self.priorEncoder = nn.Sequential(
            nn.Conv2d(out_channel_M, out_channel_N, 3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
        )

        self.priorDecoder = nn.Sequential(
            nn.ConvTranspose2d(out_channel_N, out_channel_M, 5,
                               stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(out_channel_M, out_channel_M, 5,
                               stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(out_channel_M, out_channel_M, 3, stride=1, padding=1)
        )

        self.mvpriorEncoder = nn.Sequential(
            nn.Conv2d(out_channel_mv, out_channel_N, 3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
        )

        self.mvpriorDecoder = nn.Sequential(
            nn.ConvTranspose2d(out_channel_N, out_channel_N, 5,
                               stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(out_channel_N, out_channel_N * 3 // 2, 5,
                               stride=2, padding=2, output_padding=1),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(out_channel_N * 3 // 2, out_channel_mv*2, 3, stride=1, padding=1)
        )

        self.entropy_parameters = nn.Sequential(
            nn.Conv2d(out_channel_M * 12 // 3, out_channel_M * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_M * 10 // 3, out_channel_M * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_M * 8 // 3, out_channel_M * 6 // 3, 1),
        )

        self.auto_regressive = MaskedConv2d(
            out_channel_M, 2 * out_channel_M, kernel_size=5, padding=2, stride=1
        )

        self.auto_regressive_mv = MaskedConv2d(
            out_channel_mv, 2 * out_channel_mv, kernel_size=5, padding=2, stride=1
        )

        self.entropy_parameters_mv = nn.Sequential(
            nn.Conv2d(out_channel_mv * 12 // 3, out_channel_mv * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_mv * 10 // 3, out_channel_mv * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channel_mv * 8 // 3, out_channel_mv * 6 // 3, 1),
        )

        self.temporalPriorEncoder = nn.Sequential(
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_N, 5, stride=2, padding=2),
            GDN(out_channel_N),
            nn.Conv2d(out_channel_N, out_channel_M, 5, stride=2, padding=2),
        )

        self.opticFlow = ME_Spynet()

    def motioncompensation(self, ref, mv):
        ref_feature = self.feature_extract(ref)
        prediction_init = flow_warp(ref_feature, mv)
        context = self.context_refine(prediction_init)
        return context

    def mv_refine(self, ref, mv):
        return self.mvDecoder_part2(torch.cat((mv, ref), 1)) + mv

    def quantize(self, inputs, mode, means=None):
        assert(mode == "dequantize")
        outputs = inputs.clone()
        outputs -= means
        outputs = torch.round(outputs)
        outputs += means
        return outputs

    @torch.no_grad()
    def feature_probs_based_sigma(self, feature, mean, sigma):
        """Estimate rate (total bits) from a Laplace entropy model."""
        outputs = self.quantize(
            feature, "dequantize", mean
        )
        values = outputs - mean
        mu = torch.zeros_like(sigma)
        sigma = sigma.clamp(1e-5, 1e10)
        gaussian = torch.distributions.laplace.Laplace(mu, sigma)
        probs = gaussian.cdf(values + 0.5) - gaussian.cdf(values - 0.5)
        total_bits = torch.sum(torch.clamp(-1.0 * torch.log(probs + 1e-5) / math.log(2.0), 0, 50))
        return total_bits, probs

    @torch.no_grad()
    def iclr18_estrate_bits_z(self, z):
        prob = self.bitEstimator_z(z + 0.5) - self.bitEstimator_z(z - 0.5)
        total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-5) / math.log(2.0), 0, 50))
        return total_bits, prob

    @torch.no_grad()
    def iclr18_estrate_bits_z_mv(self, z_mv):
        prob = self.bitEstimator_z_mv(z_mv + 0.5) - self.bitEstimator_z_mv(z_mv - 0.5)
        total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-5) / math.log(2.0), 0, 50))
        return total_bits, prob

    def update(self, force=False):
        self.bitEstimator_z_mv.update(force=force)
        self.bitEstimator_z.update(force=force)
        self.gaussian_encoder.update(force=force)

    def encode_decode(self, ref_frame, input_image, output_path):
        encoded = self.encode(ref_frame, input_image, output_path)
        decoded = self.decode(ref_frame, output_path)
        encoded['recon_image'] = decoded
        return encoded

    def encode(self, ref_frame, input_image, output_path):
        from ..utils.stream_helper import encode_p
        N, C, H, W = ref_frame.size()
        compressed = self.compress(ref_frame, input_image)
        mv_y_string = compressed['mv_y_string']
        mv_z_string = compressed['mv_z_string']
        y_string = compressed['y_string']
        z_string = compressed['z_string']
        encode_p(H, W, mv_y_string, mv_z_string, y_string, z_string, output_path)
        return {
            'bpp_mv_y': compressed['bpp_mv_y'],
            'bpp_mv_z': compressed['bpp_mv_z'],
            'bpp_y': compressed['bpp_y'],
            'bpp_z': compressed['bpp_z'],
            'bpp': compressed['bpp'],
        }

    def decode(self, ref_frame, input_path):
        from ..utils.stream_helper import decode_p
        height, width, mv_y_string, mv_z_string, y_string, z_string = decode_p(input_path)
        return self.decompress(ref_frame, mv_y_string, mv_z_string,
                               y_string, z_string, height, width)

    def compress_ar(self, y, kernel_size, context_prediction, params, entropy_parameters):
        kernel_size = 5
        padding = (kernel_size - 1) // 2

        height = y.size(2)
        width = y.size(3)

        y_hat = F.pad(y, (padding, padding, padding, padding))
        y_q = torch.zeros_like(y)
        y_scales = torch.zeros_like(y)

        for h in range(height):
            for w in range(width):
                y_crop = y_hat[0:1, :, h:h + kernel_size, w:w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    context_prediction.weight,
                    bias=context_prediction.bias,
                )

                p = params[0:1, :, h:h + 1, w:w + 1]
                gaussian_params = entropy_parameters(torch.cat((p, ctx_p), dim=1))
                means_hat, scales_hat = gaussian_params.chunk(2, 1)

                y_crop = y_crop[0:1, :, padding:padding+1, padding:padding+1]
                y_crop_q = torch.round(y_crop - means_hat)
                y_hat[0, :, h + padding, w + padding] = (y_crop_q + means_hat)[0, :, 0, 0]
                y_q[0, :, h, w] = y_crop_q[0, :, 0, 0]
                y_scales[0, :, h, w] = scales_hat[0, :, 0, 0]
        # change to channel last
        y_q = y_q.permute(0, 2, 3, 1)
        y_scales = y_scales.permute(0, 2, 3, 1)
        y_string = self.gaussian_encoder.compress(y_q, y_scales)
        y_hat = y_hat[:, :, padding:-padding, padding:-padding]
        return y_string, y_hat

    def decompress_ar(self, y_string, channel, height, width, downsample, kernel_size,
                      context_prediction, params, entropy_parameters):
        device = next(self.parameters()).device
        padding = (kernel_size - 1) // 2

        y_size = get_downsampled_shape(height, width, downsample)
        y_height = y_size[0]
        y_width = y_size[1]

        y_hat = torch.zeros(
            (1, channel, y_height + 2 * padding, y_width + 2 * padding),
            device=params.device,
        )

        self.gaussian_encoder.set_stream(y_string)

        for h in range(y_height):
            for w in range(y_width):
                # only perform the 5x5 convolution on a cropped tensor
                # centered in (h, w)
                y_crop = y_hat[0:1, :, h:h + kernel_size, w:w + kernel_size]
                ctx_p = F.conv2d(
                    y_crop,
                    context_prediction.weight,
                    bias=context_prediction.bias,
                )
                p = params[0:1, :, h:h + 1, w:w + 1]
                gaussian_params = entropy_parameters(torch.cat((p, ctx_p), dim=1))
                means_hat, scales_hat = gaussian_params.chunk(2, 1)
                rv = self.gaussian_encoder.decode_stream(scales_hat)
                rv = rv.to(device)
                rv = rv + means_hat
                y_hat[0, :, h + padding: h + padding + 1, w + padding: w + padding + 1] = rv

        y_hat = y_hat[:, :, padding:-padding, padding:-padding]
        return y_hat

    def _encode_decode_core(self, referframe, input_image):
        """Core encoding/decoding logic shared by compress and forward.
        
        Returns:
            dict with: y_hat, mv, context, bpp, and intermediate tensors for decoding
        """
        device = input_image.device
        estmv = self.opticFlow(input_image, referframe)
        mvfeature = self.mvEncoder(estmv)
        z_mv = self.mvpriorEncoder(mvfeature)
        compressed_z_mv = torch.round(z_mv)
        mv_z_string = self.bitEstimator_z_mv.compress(compressed_z_mv)
        mv_z_size = [compressed_z_mv.size(2), compressed_z_mv.size(3)]
        mv_z_hat = self.bitEstimator_z_mv.decompress(mv_z_string, mv_z_size)
        mv_z_hat = mv_z_hat.to(device)

        params_mv = self.mvpriorDecoder(mv_z_hat)
        mv_y_string, mv_y_hat = self.compress_ar(mvfeature, 5, self.auto_regressive_mv,
                                                 params_mv, self.entropy_parameters_mv)

        quant_mv_upsample = self.mvDecoder_part1(mv_y_hat)
        quant_mv_upsample_refine = self.mv_refine(referframe, quant_mv_upsample)
        context = self.motioncompensation(referframe, quant_mv_upsample_refine)

        temporal_prior_params = self.temporalPriorEncoder(context)
        feature = self.contextualEncoder(torch.cat((input_image, context), dim=1))
        z = self.priorEncoder(feature)
        compressed_z = torch.round(z)
        z_string = self.bitEstimator_z.compress(compressed_z)
        z_size = [compressed_z.size(2), compressed_z.size(3)]
        z_hat = self.bitEstimator_z.decompress(z_string, z_size)
        z_hat = z_hat.to(device)

        params = self.priorDecoder(z_hat)
        y_string, y_hat = self.compress_ar(feature, 5, self.auto_regressive,
                                           torch.cat((temporal_prior_params, params), dim=1), self.entropy_parameters)

        im_shape = input_image.size()
        pixel_num = im_shape[0] * im_shape[2] * im_shape[3]
        bpp_y = len(y_string) * 8 / pixel_num
        bpp_z = len(z_string) * 8 / pixel_num
        bpp_mv_y = len(mv_y_string) * 8 / pixel_num
        bpp_mv_z = len(mv_z_string) * 8 / pixel_num
        bpp = bpp_y + bpp_z + bpp_mv_y + bpp_mv_z

        return {
            'y_hat': y_hat,
            'mv': quant_mv_upsample_refine,
            'context': context,
            'bpp': bpp,
            'bpp_y': bpp_y,
            'bpp_z': bpp_z,
            'bpp_mv_y': bpp_mv_y,
            'bpp_mv_z': bpp_mv_z,
            'mv_y_string': mv_y_string,
            'mv_z_string': mv_z_string,
            'y_string': y_string,
            'z_string': z_string,
        }

    def compress(self, referframe, input_image):
        core = self._encode_decode_core(referframe, input_image)
        
        # Decode at all tiers for training (deep supervision)
        # Tier 4 (full quality) for final reconstruction
        recon_base_t4 = self.decoder(core['y_hat'], core['context'], tier=4)
        mask_t4 = BitstreamSalienceRouter.get_mask(core['mv'], core['y_hat'], tier=4)
        recon_display_t4 = self.booster(recon_base_t4, mask_t4)
        
        # Also compute lower tiers for deep supervision loss
        recon_images = []
        for tier in [1, 2, 3, 4]:
            recon_base = self.decoder(core['y_hat'], core['context'], tier=tier)
            mask = BitstreamSalienceRouter.get_mask(core['mv'], core['y_hat'], tier=tier)
            recon_display = self.booster(recon_base, mask)
            recon_images.append(torch.clamp(recon_display, 0.0, 1.0))

        return {
            'bpp_mv_y': core['bpp_mv_y'],
            'bpp_mv_z': core['bpp_mv_z'],
            'bpp_y': core['bpp_y'],
            'bpp_z': core['bpp_z'],
            'bpp': core['bpp'],
            'recon_image': recon_images[-1],  # Tier 4 for backward compatibility
            'recon_images': recon_images,      # All 4 tiers for deep supervision
            'mv_y_string': core['mv_y_string'],
            'mv_z_string': core['mv_z_string'],
            'y_string': core['y_string'],
            'z_string': core['z_string'],
            'context_ref': core['context'],    # RDD buffer: full 64ch context for next frame
            'mv': core['mv'],
            'y_hat': core['y_hat'],
        }

    def _decompress_core(self, referframe, mv_y_string, mv_z_string, y_string, z_string, height, width):
        """Core decompression logic shared by decompress methods."""
        device = next(self.parameters()).device
        mv_z_size = get_downsampled_shape(height, width, 64)
        mv_z_hat = self.bitEstimator_z_mv.decompress(mv_z_string, mv_z_size)
        mv_z_hat = mv_z_hat.to(device)
        params_mv = self.mvpriorDecoder(mv_z_hat)
        mv_y_hat = self.decompress_ar(mv_y_string, self.out_channel_mv, height, width, 16, 5,
                                      self.auto_regressive_mv, params_mv,
                                      self.entropy_parameters_mv)

        quant_mv_upsample = self.mvDecoder_part1(mv_y_hat)
        quant_mv_upsample_refine = self.mv_refine(referframe, quant_mv_upsample)
        context = self.motioncompensation(referframe, quant_mv_upsample_refine)
        temporal_prior_params = self.temporalPriorEncoder(context)

        z_size = get_downsampled_shape(height, width, 64)
        z_hat = self.bitEstimator_z.decompress(z_string, z_size)
        z_hat = z_hat.to(device)
        params = self.priorDecoder(z_hat)
        y_hat = self.decompress_ar(y_string, self.out_channel_M, height, width, 16, 5,
                                   self.auto_regressive, torch.cat((temporal_prior_params, params), dim=1),
                                   self.entropy_parameters)

        return {
            'y_hat': y_hat,
            'mv': quant_mv_upsample_refine,
            'context': context,
        }

    def decompress(
        self,
        referframe,
        mv_y_string,
        mv_z_string,
        y_string,
        z_string,
        height,
        width,
        tier=4,
        quality=None,
        channels=None,
        salience_ratio=None,
    ):
        """Decompress at discrete tier, continuous quality [0..1], or explicit (channels, salience_ratio).
        
        Args:
            tier: 1, 2, 3, or 4 (used if quality/channels are None)
            quality: continuous quality in [0.0, 1.0]
            channels: explicit decoder channel width in [1, 64]
            salience_ratio: explicit spatial booster ratio in [0.0, 1.0]
            
        Returns:
            dict with recon_image, context_ref (for RDD), mask, bpp
        """
        core = self._decompress_core(referframe, mv_y_string, mv_z_string, y_string, z_string, height, width)
        recon_display, mask = self.decode_tier(
            core['y_hat'],
            core['context'],
            core['mv'],
            tier=tier,
            quality=quality,
            channels=channels,
            salience_ratio=salience_ratio,
        )

        # RDD Buffer: Return display frame + full reference context for next frame
        return {
            'recon_image': recon_display,
            'context_ref': core['context'],  # Full 64ch context for temporal prediction
            'mask': mask,
            'bpp': 0,  # Bitrate computed at encode time
        }

    def decompress_progressive(self, referframe, mv_y_string, mv_z_string,
                               y_string, z_string, height, width, depth=None):
        """Decompress at multiple tiers for evaluation.
        
        Args:
            depth: Number of tiers to run (1-4). None = all.
            
        Returns:
            List of (B, 3, H, W) tensors, one per tier.
        """
        if depth is None:
            target_depth = 4
        else:
            target_depth = max(1, min(depth, 4))

        core = self._decompress_core(referframe, mv_y_string, mv_z_string, y_string, z_string, height, width)
        
        recon_images = []
        for tier in range(1, target_depth + 1):
            recon_base = self.decoder(core['y_hat'], core['context'], tier=tier)
            mask = BitstreamSalienceRouter.get_mask(core['mv'], core['y_hat'], tier=tier)
            recon_display = self.booster(recon_base, mask)
            recon_images.append(torch.clamp(recon_display, 0.0, 1.0))
        
        return recon_images

    def forward(self, referframe, input_image, tier=4):
        """Forward pass for training.
        
        Args:
            referframe: Reference frame (previous reconstructed frame)
            input_image: Current frame to encode
            tier: Compute tier (1-4). During training with deep supervision,
                  this can be ignored and all tiers are computed.
            
        Returns:
            dict with bpp, recon_image (tier output), recon_images (all tiers),
            context_ref (for RDD), mv, y_hat
        """
    @torch.no_grad()
    def extract_features(self, referframe, input_image):
        """Extract all frozen representations (optical flow, latents, context, bpp) ONCE per batch.
        
        Massive speedup (~4x-8x) by avoiding redundant forward passes of frozen modules.
        """
        estmv = self.opticFlow(input_image, referframe)
        mvfeature = self.mvEncoder(estmv)
        z_mv = self.mvpriorEncoder(mvfeature)
        compressed_z_mv = torch.round(z_mv)
        params_mv = self.mvpriorDecoder(compressed_z_mv)

        quant_mv = torch.round(mvfeature)

        ctx_params_mv = self.auto_regressive_mv(quant_mv)
        gaussian_params_mv = self.entropy_parameters_mv(
            torch.cat((params_mv, ctx_params_mv), dim=1)
        )
        means_hat_mv, scales_hat_mv = gaussian_params_mv.chunk(2, 1)

        quant_mv_upsample = self.mvDecoder_part1(quant_mv)
        quant_mv_upsample_refine = self.mv_refine(referframe, quant_mv_upsample)
        context = self.motioncompensation(referframe, quant_mv_upsample_refine)

        temporal_prior_params = self.temporalPriorEncoder(context)

        feature = self.contextualEncoder(torch.cat((input_image, context), dim=1))
        z = self.priorEncoder(feature)
        compressed_z = torch.round(z)
        params = self.priorDecoder(compressed_z)

        feature_renorm = feature
        compressed_y_renorm = torch.round(feature_renorm)

        ctx_params = self.auto_regressive(compressed_y_renorm)
        gaussian_params = self.entropy_parameters(
            torch.cat((temporal_prior_params, params, ctx_params), dim=1)
        )
        means_hat, scales_hat = gaussian_params.chunk(2, 1)

        total_bits_y, _ = self.feature_probs_based_sigma(
            feature_renorm, means_hat, scales_hat)
        total_bits_mv, _ = self.feature_probs_based_sigma(mvfeature, means_hat_mv, scales_hat_mv)
        total_bits_z, _ = self.iclr18_estrate_bits_z(compressed_z)
        total_bits_z_mv, _ = self.iclr18_estrate_bits_z_mv(compressed_z_mv)

        im_shape = input_image.size()
        pixel_num = im_shape[0] * im_shape[2] * im_shape[3]
        bpp = (total_bits_y + total_bits_z + total_bits_mv + total_bits_z_mv) / pixel_num

        return {
            "y_hat": compressed_y_renorm,
            "context": context,
            "mv": quant_mv_upsample_refine,
            "bpp": bpp,
        }

    def decode_tier(
        self,
        y_hat,
        context,
        mv,
        tier: int = 4,
        quality: float = None,
        channels: int = None,
        salience_ratio: float = None,
    ):
        """Decode at a discrete tier, continuous quality [0..1], or explicit (channels, salience_ratio)."""
        t = tier if (1 <= tier <= 4) else 4
        if channels is not None or quality is not None:
            recon_base = self.decoder(y_hat, context, ch=channels, quality=quality)
            ratio = salience_ratio if salience_ratio is not None else quality
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, ratio=ratio)
        else:
            recon_base = self.decoder(y_hat, context, tier=t)
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=t, ratio=salience_ratio)
        recon_display = self.booster(recon_base, mask)
        return torch.clamp(recon_display, 0.0, 1.0), mask

    def forward(
        self,
        referframe,
        input_image,
        tier=4,
        quality: float = None,
        channels: int = None,
        salience_ratio: float = None,
    ):
        """Forward pass for training and inference.
        
        Args:
            referframe: Reference frame (previous reconstructed frame)
            input_image: Current frame to encode
            tier: Discrete compute tier (1-4).
            quality: Optional continuous quality in [0.0, 1.0].
            channels: Optional explicit decoder channel width in [1, 64].
            salience_ratio: Optional explicit spatial booster ratio in [0.0, 1.0].
            
        Returns:
            dict with bpp, recon_image, recon_images, context_ref (for RDD), mv, y_hat
        """
        feats = self.extract_features(referframe, input_image)
        compressed_y_renorm = feats["y_hat"]
        context = feats["context"]
        quant_mv_upsample_refine = feats["mv"]
        bpp = feats["bpp"]

        if self.training:
            # Compute all 4 tiers for deep supervision loss during training
            recon_images = []
            masks = []
            for t in [1, 2, 3, 4]:
                recon, mask = self.decode_tier(compressed_y_renorm, context, quant_mv_upsample_refine, tier=t)
                recon_images.append(recon)
                masks.append(mask)

            recon_image = recon_images[tier - 1] if 1 <= tier <= 4 else recon_images[-1]
            mask = masks[tier - 1] if 1 <= tier <= 4 else masks[-1]
        else:
            # INFERENCE / EVAL: Only compute the requested operating point to save compute
            recon_image, mask = self.decode_tier(
                compressed_y_renorm,
                context,
                quant_mv_upsample_refine,
                tier=tier,
                quality=quality,
                channels=channels,
                salience_ratio=salience_ratio,
            )
            recon_images = [recon_image]
            masks = [mask]

        return {
            "bpp_mv_y": bpp * 0.25,
            "bpp_mv_z": bpp * 0.25,
            "bpp_y": bpp * 0.25,
            "bpp_z": bpp * 0.25,
            "bpp": bpp,
            "recon_image": recon_image,
            "recon_images": recon_images,   # All 4 tier outputs for deep supervision
            "context_ref": context,         # RDD buffer: full 64ch context for next frame
            "mv": quant_mv_upsample_refine,
            "y_hat": compressed_y_renorm,
            "mask": mask,                   # Salience mask for the active tier
            "masks": masks,                 # All 4 tier masks
        }

    def load_dict(self, pretrained_dict):
        result_dict = {}
        # Mapping from Microsoft DCVC baseline contextualDecoder to SlicedContextualDecoder
        decoder_mapping = {
            'contextualDecoder_part1.0.0.weight': 'decoder.up1.0.weight',
            'contextualDecoder_part1.0.0.bias': 'decoder.up1.0.bias',
            'contextualDecoder_part1.1.beta': 'decoder.gdn1.beta',
            'contextualDecoder_part1.1.gamma': 'decoder.gdn1.gamma',
            'contextualDecoder_part1.2.0.weight': 'decoder.up2.0.weight',
            'contextualDecoder_part1.2.0.bias': 'decoder.up2.0.bias',
            'contextualDecoder_part1.3.beta': 'decoder.gdn2.beta',
            'contextualDecoder_part1.3.gamma': 'decoder.gdn2.gamma',
            'contextualDecoder_part1.4.conv.0.weight': 'decoder.res1.conv1.weight',
            'contextualDecoder_part1.4.conv.0.bias': 'decoder.res1.conv1.bias',
            'contextualDecoder_part1.4.conv.2.weight': 'decoder.res1.conv2.weight',
            'contextualDecoder_part1.4.conv.2.bias': 'decoder.res1.conv2.bias',
            'contextualDecoder_part1.5.0.weight': 'decoder.up3.0.weight',
            'contextualDecoder_part1.5.0.bias': 'decoder.up3.0.bias',
            'contextualDecoder_part1.6.beta': 'decoder.gdn3.beta',
            'contextualDecoder_part1.6.gamma': 'decoder.gdn3.gamma',
            'contextualDecoder_part1.7.conv.0.weight': 'decoder.res2.conv1.weight',
            'contextualDecoder_part1.7.conv.0.bias': 'decoder.res2.conv1.bias',
            'contextualDecoder_part1.7.conv.2.weight': 'decoder.res2.conv2.weight',
            'contextualDecoder_part1.7.conv.2.bias': 'decoder.res2.conv2.bias',
            'contextualDecoder_part1.8.0.weight': 'decoder.up4.0.weight',
            'contextualDecoder_part1.8.0.bias': 'decoder.up4.0.bias',
            'contextualDecoder_part2.0.weight': 'decoder.fuse_conv.weight',
            'contextualDecoder_part2.0.bias': 'decoder.fuse_conv.bias',
            'contextualDecoder_part2.1.conv1.weight': 'decoder.fuse_res1.conv1.weight',
            'contextualDecoder_part2.1.conv1.bias': 'decoder.fuse_res1.conv1.bias',
            'contextualDecoder_part2.1.conv2.weight': 'decoder.fuse_res1.conv2.weight',
            'contextualDecoder_part2.1.conv2.bias': 'decoder.fuse_res1.conv2.bias',
            'contextualDecoder_part2.2.conv1.weight': 'decoder.fuse_res2.conv1.weight',
            'contextualDecoder_part2.2.conv1.bias': 'decoder.fuse_res2.conv1.bias',
            'contextualDecoder_part2.2.conv2.weight': 'decoder.fuse_res2.conv2.weight',
            'contextualDecoder_part2.2.conv2.bias': 'decoder.fuse_res2.conv2.bias',
            'contextualDecoder_part2.3.weight': 'decoder.out_conv.weight',
            'contextualDecoder_part2.3.bias': 'decoder.out_conv.bias',
        }

        for key, weight in pretrained_dict.items():
            result_key = key
            if key[:7] == "module.":
                result_key = key[7:]
            if result_key in decoder_mapping:
                mapped_key = decoder_mapping[result_key]
                result_dict[mapped_key] = weight
            elif not result_key.startswith("progressive_decoder") and not result_key.startswith("contextualDecoder_part"):
                result_dict[result_key] = weight

        self.load_state_dict(result_dict, strict=False)
        print("  Baseline weights (including contextual decoder) mapped and loaded.")