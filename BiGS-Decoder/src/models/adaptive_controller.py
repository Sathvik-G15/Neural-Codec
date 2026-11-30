"""
adaptive_controller.py
======================
Joint Receiver-Compute & Network-Bandwidth Adaptive Quality Controller for BiGS-Decoder.

Decouples the two orthogonal streaming constraints:
  1. Network Bandwidth (+ playback buffer) -> selects sustainable target bitrate (bpp)
     and recommended encoded bitstream quality tier.
  2. Receiver Device Compute (GFLOPs budget or target FPS) -> selects continuous
     decoder quality q in [0.0, 1.0], mapping smoothly to channel width ch in [16, 64]
     and spatial salience ratio in [0.0, 1.0].

Also supports joint coupling: when bandwidth is severely constrained (e.g., low-bpp
stream or buffer risk), decoder compute can optionally be capped/aligned to avoid
wasting power on ultra-heavy decoding of a low-rate stream, or boosted via salience
refinement when compute headroom is available.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class ReceiverState:
    """Real-time receiver & network telemetry."""
    bandwidth_kbps: float = 5000.0          # Available network throughput (kbps)
    device_gflops_budget: Optional[float] = None  # Direct per-frame decoder GFLOPs budget
    device_peak_gflops_s: float = 1500.0    # Receiver peak effective GFLOP/s (used if budget is None)
    target_fps: float = 30.0                # Target playback frame rate
    buffer_level: float = 0.6               # Playback buffer occupancy in [0.0, 1.0]
    resolution: Tuple[int, int] = (256, 256)  # (H, W)
    battery_saver: bool = False             # Caps decoder quality if True


@dataclass
class QualityDecision:
    """Continuous operating point selected by AdaptiveQualityController."""
    quality: float                          # Continuous decoder quality q in [0.0, 1.0]
    channels: int                           # Decoder channel width in [16, 64]
    salience_ratio: float                   # Spatial booster ratio in [0.0, 1.0]
    estimated_gflops: float                 # Estimated decoder GFLOPs/frame at resolution
    target_bpp: float                       # Sustainable bits-per-pixel for network bandwidth
    recommended_bitstream_quality: int      # Recommended DCVC bitstream quality index (1..4)
    limiting_factor: str                    # 'compute', 'bandwidth', 'buffer', 'battery', or 'none'


class AdaptiveQualityController:
    """Maps receiver compute & network bandwidth into continuous BiGS-Decoder settings."""

    # Calibrated to profile_tiers.py measurements at 256x256:
    #   T1 (16ch, 0.00): 2.50 GFLOPs
    #   T2 (32ch, 0.25): 11.24 GFLOPs
    #   T3 (48ch, 0.50): 23.37 GFLOPs
    #   T4 (64ch, 1.00): 40.31 GFLOPs
    REF_PIXELS = 256 * 256
    MIN_CH = 16
    MAX_CH = 64

    # Approximate DCVC bitstream operating points (bpp at 256x256, 30fps)
    # Used to map network bandwidth -> recommended encoded bitstream quality (1..4)
    BITSTREAM_BPP_LEVELS: Dict[int, float] = {
        1: 0.025,
        2: 0.045,
        3: 0.065,  # Matches DCVC quality_3 (~0.06 bpp observed)
        4: 0.110,
    }

    def __init__(
        self,
        ema_alpha: float = 0.35,
        bandwidth_safety_factor: float = 0.80,
        compute_safety_factor: float = 0.90,
        min_quality: float = 0.0,
        max_quality: float = 1.0,
    ):
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.bandwidth_safety_factor = bandwidth_safety_factor
        self.compute_safety_factor = compute_safety_factor
        self.min_quality = max(0.0, min(1.0, float(min_quality)))
        self.max_quality = max(self.min_quality, min(1.0, float(max_quality)))
        self._smoothed_q: Optional[float] = None

    def reset(self) -> None:
        """Reset temporal smoothing state (call at scene/session start)."""
        self._smoothed_q = None

    @classmethod
    def estimate_gflops(
        cls,
        quality: float,
        resolution: Tuple[int, int] = (256, 256),
    ) -> float:
        """Estimate decoder + booster GFLOPs at a continuous quality q in [0, 1]."""
        q = max(0.0, min(1.0, float(quality)))
        ch = cls.MIN_CH + q * (cls.MAX_CH - cls.MIN_CH)
        # Decoder Conv2d FLOPs scale roughly quadratically with channel width (ch/64)^2
        # Base 64ch decoder + booster ~40.31 GFLOPs at 256x256; 16ch ~2.50 GFLOPs.
        decoder_256 = 2.50 + (40.31 - 2.50) * ((ch - cls.MIN_CH) / (cls.MAX_CH - cls.MIN_CH)) ** 1.65
        h, w = resolution
        scale = (h * w) / cls.REF_PIXELS
        return decoder_256 * scale

    @classmethod
    def quality_to_params(cls, quality: float) -> Tuple[int, float]:
        """Convert continuous q in [0, 1] -> (channels, salience_ratio)."""
        q = max(0.0, min(1.0, float(quality)))
        channels = cls.MIN_CH + int(round(q * (cls.MAX_CH - cls.MIN_CH)))
        channels = max(cls.MIN_CH, min(cls.MAX_CH, channels))
        salience_ratio = q
        return channels, salience_ratio

    def _solve_max_quality_for_compute(
        self,
        gflops_budget: float,
        resolution: Tuple[int, int],
    ) -> float:
        """Binary search highest q in [min_quality, max_quality] within gflops_budget."""
        if gflops_budget <= self.estimate_gflops(self.min_quality, resolution):
            return self.min_quality
        if gflops_budget >= self.estimate_gflops(self.max_quality, resolution):
            return self.max_quality

        lo, hi = self.min_quality, self.max_quality
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if self.estimate_gflops(mid, resolution) <= gflops_budget:
                lo = mid
            else:
                hi = mid
        return lo

    def decide(self, state: ReceiverState, smooth: bool = True) -> QualityDecision:
        """Compute optimal continuous decoder & bitstream decision from telemetry."""
        h, w = state.resolution
        pixels = max(1, h * w)

        # 1. Network bandwidth -> sustainable target_bpp & bitstream quality
        # Buffer penalty: shrink safety factor when buffer is low (< 0.25) to avoid stalls
        buf = max(0.0, min(1.0, state.buffer_level))
        buf_factor = 0.65 if buf < 0.25 else (1.0 if buf > 0.5 else 0.85)
        effective_kbps = state.bandwidth_kbps * self.bandwidth_safety_factor * buf_factor
        target_bpp = (effective_kbps * 1000.0) / (max(1.0, state.target_fps) * pixels)

        rec_bitstream_q = 1
        for q_idx, req_bpp in sorted(self.BITSTREAM_BPP_LEVELS.items()):
            if target_bpp >= req_bpp:
                rec_bitstream_q = q_idx

        # 2. Receiver device compute -> per-frame GFLOPs budget
        if state.device_gflops_budget is not None:
            raw_budget = state.device_gflops_budget
        else:
            raw_budget = state.device_peak_gflops_s / max(1.0, state.target_fps)
        compute_budget = max(0.1, raw_budget * self.compute_safety_factor)

        q_compute = self._solve_max_quality_for_compute(compute_budget, state.resolution)

        # 3. Bandwidth-aware decoder cap: if bandwidth only sustains a very low-bpp stream,
        # scale decoder headroom smoothly so we don't burn full 64ch compute on a starved stream,
        # while still allowing salience refinement when compute allows.
        bw_norm = max(0.0, min(1.0, (target_bpp - 0.015) / (0.095 - 0.015)))
        q_bw_cap = 0.35 + 0.65 * bw_norm  # Never forces decoder below 0.35 purely from bandwidth

        raw_q = min(q_compute, q_bw_cap)
        limiting_factor = "none"
        if state.battery_saver:
            raw_q = min(raw_q, 0.45)
            limiting_factor = "battery"
        elif q_compute < q_bw_cap and q_compute < self.max_quality - 1e-4:
            limiting_factor = "compute"
        elif buf < 0.25:
            limiting_factor = "buffer"
        elif q_bw_cap < self.max_quality - 1e-4:
            limiting_factor = "bandwidth"

        raw_q = max(self.min_quality, min(self.max_quality, raw_q))

        # 4. Asymmetric EMA smoothing: react faster to drops than increases to prevent stalls
        if smooth and self._smoothed_q is not None:
            alpha = max(self.ema_alpha, 0.65) if raw_q < self._smoothed_q else self.ema_alpha
            q = alpha * raw_q + (1.0 - alpha) * self._smoothed_q
        else:
            q = raw_q
        self._smoothed_q = q

        channels, salience_ratio = self.quality_to_params(q)
        est_gflops = self.estimate_gflops(q, state.resolution)

        return QualityDecision(
            quality=q,
            channels=channels,
            salience_ratio=salience_ratio,
            estimated_gflops=est_gflops,
            target_bpp=target_bpp,
            recommended_bitstream_quality=rec_bitstream_q,
            limiting_factor=limiting_factor,
        )

    def decide_from_normalized(
        self,
        compute_score: float,
        bandwidth_score: float,
        resolution: Tuple[int, int] = (256, 256),
        smooth: bool = False,
    ) -> QualityDecision:
        """Convenience wrapper when compute & bandwidth are normalized in [0.0, 1.0]."""
        c = max(0.0, min(1.0, float(compute_score)))
        b = max(0.0, min(1.0, float(bandwidth_score)))
        min_g = self.estimate_gflops(0.0, resolution)
        max_g = self.estimate_gflops(1.0, resolution)
        budget = (min_g + c * (max_g - min_g)) / self.compute_safety_factor
        # Map bandwidth_score [0, 1] -> [400 kbps, 6000 kbps] at 256x256@30fps
        bw_kbps = 400.0 + b * 5600.0
        state = ReceiverState(
            bandwidth_kbps=bw_kbps,
            device_gflops_budget=budget,
            resolution=resolution,
        )
        return self.decide(state, smooth=smooth)
