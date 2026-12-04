"""
universal_decoder.py
====================
Unified Adaptive Quality Decoder supporting BOTH:
  - Any classical / FFmpeg-decodable bitstream (H.264, H.265/HEVC, VP9, AV1, etc.)
  - Neural DCVC / BiGS-Decoder bitstreams

Uses AdaptiveQualityController to map live receiver compute & network bandwidth
into continuous quality q in [0.0, 1.0], channels, and spatial salience ratio.
"""

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from .adaptive_controller import AdaptiveQualityController, QualityDecision, ReceiverState
from .universal_enhancer import UniversalAdaptiveEnhancer


@dataclass
class DecodedFrameResult:
    frame: torch.Tensor              # [1, 3, H, W] in [0, 1]
    mask: torch.Tensor               # [1, 1, H, W] salience mask
    decision: QualityDecision        # Controller decision used for this frame
    codec: str                       # 'dcvc', 'h264', 'hevc', 'vp9', 'av1', etc.
    decode_ms: float                 # Measured per-frame processing latency (ms)


class UniversalAdaptiveDecoder:
    """
    Codec-agnostic wrapper that applies AdaptiveQualityController across
    all video bitstreams (H.264, H.265, VP9, AV1, and DCVC/BiGS).
    """

    def __init__(
        self,
        dcvc_model=None,
        enhancer: Optional[UniversalAdaptiveEnhancer] = None,
        controller: Optional[AdaptiveQualityController] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dcvc_model = dcvc_model.to(self.device).eval() if dcvc_model is not None else None
        self.enhancer = (enhancer or UniversalAdaptiveEnhancer()).to(self.device).eval()
        self.controller = controller or AdaptiveQualityController()

    @staticmethod
    def probe_video(video_path: str) -> Tuple[int, int, str]:
        """Inspect width, height, and codec_name of any video file using ffprobe."""
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,codec_name",
            "-of", "json", str(video_path),
        ]
        out = subprocess.check_output(cmd, text=True)
        info = json.loads(out)["streams"][0]
        return int(info["width"]), int(info["height"]), str(info["codec_name"])

    @staticmethod
    def decode_ffmpeg_frames(video_path: str, max_frames: Optional[int] = None) -> Tuple[List[np.ndarray], str, float]:
        """Decode any FFmpeg-supported bitstream (.mp4, .mkv, .webm, etc.) to RGB arrays."""
        w, h, codec_name = UniversalAdaptiveDecoder.probe_video(video_path)
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        t0 = time.perf_counter()
        raw = subprocess.check_output(cmd)
        total_ms = (time.perf_counter() - t0) * 1000.0

        frame_bytes = w * h * 3
        n_frames = len(raw) // frame_bytes
        if max_frames is not None:
            n_frames = min(n_frames, max_frames)

        frames = []
        for i in range(n_frames):
            chunk = raw[i * frame_bytes:(i + 1) * frame_bytes]
            arr = np.frombuffer(chunk, dtype=np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
            frames.append(arr)

        avg_ms = total_ms / max(1, n_frames)
        return frames, codec_name, avg_ms

    @torch.no_grad()
    def decode_classical_stream(
        self,
        video_path: str,
        states: List[ReceiverState],
        max_frames: Optional[int] = None,
    ) -> List[DecodedFrameResult]:
        """
        Decode ANY classical bitstream (H.264, H.265, VP9, AV1, etc.) and apply
        compute- & bandwidth-adaptive spatial enhancement per frame.
        """
        frames_np, codec_name, base_dec_ms = self.decode_ffmpeg_frames(video_path, max_frames=max_frames)
        self.controller.reset()
        results: List[DecodedFrameResult] = []
        prev_t = None

        for i, arr in enumerate(frames_np):
            state = states[min(i, len(states) - 1)]
            # Match controller resolution to actual stream resolution
            h, w, _ = arr.shape
            state_res = ReceiverState(
                bandwidth_kbps=state.bandwidth_kbps,
                device_gflops_budget=state.device_gflops_budget,
                device_peak_gflops_s=state.device_peak_gflops_s,
                target_fps=state.target_fps,
                buffer_level=state.buffer_level,
                resolution=(h, w),
                battery_saver=state.battery_saver,
            )
            dec = self.controller.decide(state_res, smooth=True)
            curr_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

            t0 = time.perf_counter()
            enhanced, mask = self.enhancer(
                curr_t,
                prev_rgb=prev_t,
                quality=dec.quality,
                salience_ratio=dec.salience_ratio,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            enh_ms = (time.perf_counter() - t0) * 1000.0

            results.append(DecodedFrameResult(
                frame=enhanced,
                mask=mask,
                decision=dec,
                codec=codec_name,
                decode_ms=base_dec_ms + enh_ms,
            ))
            prev_t = enhanced

        return results

    @torch.no_grad()
    def decode_dcvc_pair(
        self,
        referframe: torch.Tensor,
        input_image: torch.Tensor,
        state: ReceiverState,
    ) -> DecodedFrameResult:
        """Decode a DCVC/BiGS neural frame pair using AdaptiveQualityController."""
        if self.dcvc_model is None:
            raise RuntimeError("dcvc_model was not provided to UniversalAdaptiveDecoder.")

        _, _, h, w = input_image.shape
        state_res = ReceiverState(
            bandwidth_kbps=state.bandwidth_kbps,
            device_gflops_budget=state.device_gflops_budget,
            device_peak_gflops_s=state.device_peak_gflops_s,
            target_fps=state.target_fps,
            buffer_level=state.buffer_level,
            resolution=(h, w),
            battery_saver=state.battery_saver,
        )
        dec = self.controller.decide(state_res, smooth=True)

        feats = self.dcvc_model.extract_features(referframe.to(self.device), input_image.to(self.device))
        t0 = time.perf_counter()
        recon, mask = self.dcvc_model.decode_tier(
            feats["y_hat"],
            feats["context"],
            feats["mv"],
            quality=dec.quality,
            channels=dec.channels,
            salience_ratio=dec.salience_ratio,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t0) * 1000.0

        return DecodedFrameResult(
            frame=recon,
            mask=mask,
            decision=dec,
            codec="dcvc-bigs",
            decode_ms=dec_ms,
        )
