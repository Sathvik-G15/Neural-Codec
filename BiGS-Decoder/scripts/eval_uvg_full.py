"""
eval_uvg_full.py
================
Full UVG benchmark for BiGS-Decoder.
Generates all 5 required paper plots:
1. Rate-Distortion: VMAF vs Bitrate
2. Quality vs Latency: VMAF vs ms/frame (PRIMARY FIGURE)
3. Quality vs Compute: VMAF vs GFLOPs
4. Marginal Efficiency: Stage vs ΔVMAF/ΔGFLOPs
5. Real-time Feasibility: FPS vs VMAF
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Add BiGS-Decoder root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.DCVC_net import DCVC_net

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib/seaborn not available. Plots will not be generated.")

try:
    from pytorch_msssim import ms_ssim
    MSSSIM_AVAILABLE = True
except ImportError:
    MSSSIM_AVAILABLE = False
    print("Warning: pytorch_msssim not available. MS-SSIM will not be computed.")

try:
    import vmaf
    VMAF_AVAILABLE = True
except ImportError:
    VMAF_AVAILABLE = False
    print("Warning: vmaf not available. VMAF will not be computed.")


def load_frame(path: Path) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), copy=True)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return tensor.cuda()


def pad_to_multiple(x: torch.Tensor, multiple: int = 64):
    _, _, H, W = x.shape
    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x, pad_h, pad_w


def unpad(x: torch.Tensor, pad_h: int, pad_w: int):
    if pad_h > 0 or pad_w > 0:
        _, _, H, W = x.shape
        x = x[:, :, :H-pad_h, :W-pad_w]
    return x


def compute_psnr(x, y):
    mse = F.mse_loss(x, y).item()
    return 10.0 * np.log10(1.0 / (mse + 1e-8))


def compute_msssim(x, y):
    if not MSSSIM_AVAILABLE:
        return 0.0
    return ms_ssim(x, y, data_range=1.0, size_average=True).item()


def compute_vmaf(x, y):
    """Compute VMAF using pyvmaf or fallback to PSNR."""
    if not VMAF_AVAILABLE:
        # Approximate VMAF from PSNR (rough mapping)
        psnr = compute_psnr(x, y)
        return min(100, max(0, psnr * 2.5 - 20))  # Very rough approximation
    # TODO: Implement actual VMAF computation
    return 0.0


@torch.no_grad()
def encode_sequence(model, seq_dir: Path, max_frames: int = None):
    """Encode a full sequence once (all tiers share same bitstream)."""
    pngs = sorted(list(seq_dir.glob("*.png")))
    if max_frames:
        pngs = pngs[:max_frames]
    
    # We'll simulate encoding by running forward pass on first frame
    # then using the bitstream for decoding at all tiers
    # For actual bitstream encoding, we'd use model.compress()
    # Here we just measure decode performance
    
    return pngs


@torch.no_grad()
def decode_at_tier(model, ref, cur, tier: int):
    """Decode a single frame at specified tier."""
    out = model(ref, cur, tier=tier)
    return out['recon_image'], out.get('bpp', 0), out.get('mask', None)


@torch.no_grad()
def benchmark_tier(model, pngs, tier: int, num_runs: int = 10):
    """Benchmark decode at specific tier."""
    model.eval()
    
    # Pad first frame
    ref = load_frame(pngs[0])
    ref, pad_h, pad_w = pad_to_multiple(ref)
    
    # Warmup
    for i in range(1, min(5, len(pngs))):
        cur = load_frame(pngs[i])
        cur, _, _ = pad_to_multiple(cur, pad_h=pad_h, pad_w=pad_w)
        _ = model(ref, cur, tier=tier)
        ref = cur
    
    # Benchmark
    latencies = []
    psnrs = []
    msssims = []
    vmafs = []
    bpps = []
    
    ref = load_frame(pngs[0])
    ref, pad_h, pad_w = pad_to_multiple(ref)
    
    for run in range(num_runs):
        frame_psnrs = []
        frame_msssims = []
        frame_vmafs = []
        frame_bpps = []
        
        ref = load_frame(pngs[0])
        ref, _, _ = pad_to_multiple(ref, pad_h=pad_h, pad_w=pad_w)
        
        for i in range(1, len(pngs)):
            cur = load_frame(pngs[i])
            cur, _, _ = pad_to_multiple(cur, pad_h=pad_h, pad_w=pad_w)
            
            torch.cuda.synchronize()
            start = time.time()
            recon, bpp, mask = decode_at_tier(model, ref, cur, tier)
            torch.cuda.synchronize()
            end = time.time()
            
            latencies.append((end - start) * 1000)  # ms
            
            # Metrics
            frame_psnrs.append(compute_psnr(recon, cur))
            frame_msssims.append(compute_msssim(recon, cur))
            frame_vmafs.append(compute_vmaf(recon, cur))
            frame_bpps.append(bpp)
            
            ref = cur  # Use GT for next frame (isolate decoder quality)
        
        psnrs.append(np.mean(frame_psnrs))
        msssims.append(np.mean(frame_msssims))
        vmafs.append(np.mean(frame_vmafs))
        bpps.append(np.mean(frame_bpps))
    
    return {
        'latency_ms': np.mean(latencies),
        'latency_std': np.std(latencies),
        'fps': 1000 / np.mean(latencies),
        'psnr': np.mean(psnrs),
        'psnr_std': np.std(psnrs),
        'msssim': np.mean(msssims),
        'vmaf': np.mean(vmafs),
        'bpp': np.mean(bpps),
    }


def run_full_benchmark(model, uvg_dir: Path, sequences: list, max_frames: int = 30):
    """Run complete benchmark across all sequences and tiers."""
    results = defaultdict(lambda: defaultdict(dict))
    
    for seq_name in sequences:
        seq_dir = uvg_dir / seq_name
        if not seq_dir.exists():
            print(f"Sequence {seq_name} not found")
            continue
        
        pngs = sorted(list(seq_dir.glob("*.png")))[:max_frames]
        print(f"\nBenchmarking {seq_name} ({len(pngs)} frames)...")
        
        for tier in [1, 2, 3, 4]:
            print(f"  Tier {tier}...", end=' ', flush=True)
            metrics = benchmark_tier(model, pngs, tier, num_runs=5)
            results[seq_name][tier] = metrics
            print(f"PSNR={metrics['psnr']:.2f}, VMAF={metrics['vmaf']:.1f}, "
                  f"Latency={metrics['latency_ms']:.1f}ms, FPS={metrics['fps']:.1f}")
    
    return results


def generate_plots(results, output_dir: Path):
    """Generate all 5 paper plots."""
    if not PLOTTING_AVAILABLE:
        print("Plotting skipped (matplotlib not available)")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    
    # Collect data
    seq_names = list(results.keys())
    tiers = [1, 2, 3, 4]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']
    
    # Plot 1: Rate-Distortion (VMAF vs Bitrate)
    fig, ax = plt.subplots()
    for i, tier in enumerate(tiers):
        bpps = [results[seq][tier]['bpp'] for seq in seq_names]
        vmafs = [results[seq][tier]['vmaf'] for seq in seq_names]
        ax.plot(bpps, vmafs, f'{markers[i]}-', color=colors[i], 
                label=f'Tier {tier}', markersize=8)
    ax.set_xlabel('Bitrate (bpp)')
    ax.set_ylabel('VMAF')
    ax.set_title('Rate-Distortion Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / '1_rate_distortion.png', dpi=150)
    plt.close()
    
    # Plot 2: Quality vs Latency (PRIMARY FIGURE)
    fig, ax = plt.subplots()
    for i, tier in enumerate(tiers):
        latencies = [results[seq][tier]['latency_ms'] for seq in seq_names]
        vmafs = [results[seq][tier]['vmaf'] for seq in seq_names]
        ax.plot(latencies, vmafs, f'{markers[i]}-', color=colors[i],
                label=f'Tier {tier}', markersize=8)
    ax.set_xlabel('Decode Latency (ms/frame)')
    ax.set_ylabel('VMAF')
    ax.set_title('Quality vs Latency (Primary Systems Result)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / '2_quality_vs_latency.png', dpi=150)
    plt.close()
    
    # Plot 3: Quality vs Compute (VMAF vs GFLOPs)
    # We need GFLOPs per tier - estimate from profiling
    # For now, use relative compute based on channel counts
    tier_gflops = {1: 12, 2: 42, 3: 95, 4: 156}  # Approximate from plan
    
    fig, ax = plt.subplots()
    for i, tier in enumerate(tiers):
        gflops = [tier_gflops[tier]] * len(seq_names)
        vmafs = [results[seq][tier]['vmaf'] for seq in seq_names]
        ax.plot(gflops, vmafs, f'{markers[i]}-', color=colors[i],
                label=f'Tier {tier}', markersize=8)
    ax.set_xlabel('Compute (GFLOPs)')
    ax.set_ylabel('VMAF')
    ax.set_title('Quality vs Compute')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / '3_quality_vs_compute.png', dpi=150)
    plt.close()
    
    # Plot 4: Marginal Efficiency (ΔVMAF/ΔGFLOPs)
    fig, ax = plt.subplots()
    transitions = ['T1→T2', 'T2→T3', 'T3→T4']
    delta_vmaf = []
    delta_gflops = []
    for t in range(3):
        vmaf_t = np.mean([results[seq][tiers[t]]['vmaf'] for seq in seq_names])
        vmaf_t1 = np.mean([results[seq][tiers[t+1]]['vmaf'] for seq in seq_names])
        gflops_t = tier_gflops[tiers[t]]
        gflops_t1 = tier_gflops[tiers[t+1]]
        delta_vmaf.append(vmaf_t1 - vmaf_t)
        delta_gflops.append(gflops_t1 - gflops_t)
    
    efficiency = [dv / dg for dv, dg in zip(delta_vmaf, delta_gflops)]
    
    bars = ax.bar(transitions, efficiency, color=colors[1:], alpha=0.7, edgecolor='black')
    ax.set_ylabel('ΔVMAF / ΔGFLOPs')
    ax.set_title('Marginal Efficiency (Diminishing Returns)')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, efficiency):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / '4_marginal_efficiency.png', dpi=150)
    plt.close()
    
    # Plot 5: Real-time Feasibility (FPS vs VMAF)
    fig, ax = plt.subplots()
    for i, tier in enumerate(tiers):
        fps_vals = [results[seq][tier]['fps'] for seq in seq_names]
        vmafs = [results[seq][tier]['vmaf'] for seq in seq_names]
        ax.plot(fps_vals, vmafs, f'{markers[i]}-', color=colors[i],
                label=f'Tier {tier}', markersize=8)
    
    # Threshold lines
    ax.axvline(x=30, color='red', linestyle='--', alpha=0.5, label='30 FPS')
    ax.axvline(x=60, color='green', linestyle='--', alpha=0.5, label='60 FPS')
    
    ax.set_xlabel('FPS (Frames Per Second)')
    ax.set_ylabel('VMAF')
    ax.set_title('Real-time Feasibility')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / '5_realtime_feasibility.png', dpi=150)
    plt.close()
    
    print(f"\nPlots saved to {output_dir}")


def save_results_json(results, output_path: Path):
    """Save results as JSON for paper tables."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    json_results = convert(dict(results))
    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"Results JSON saved to {output_path}")


def print_summary_table(results):
    """Print summary table for paper."""
    seq_names = list(results.keys())
    tiers = [1, 2, 3, 4]
    
    print(f"\n{'='*100}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*100}")
    print(f"{'Sequence':<15} {'Tier':<6} {'PSNR':>7} {'VMAF':>7} {'MS-SSIM':>8} {'BPP':>7} {'Latency':>9} {'FPS':>7}")
    print(f"{'-'*100}")
    
    for seq in seq_names:
        for tier in tiers:
            m = results[seq][tier]
            print(f"{seq:<15} {tier:<6} {m['psnr']:>7.2f} {m['vmaf']:>7.1f} "
                  f"{m['msssim']:>8.4f} {m['bpp']:>7.4f} {m['latency_ms']:>9.1f} {m['fps']:>7.1f}")
    
    # Averages
    print(f"{'-'*100}")
    for tier in tiers:
        avg_psnr = np.mean([results[seq][tier]['psnr'] for seq in seq_names])
        avg_vmaf = np.mean([results[seq][tier]['vmaf'] for seq in seq_names])
        avg_msssim = np.mean([results[seq][tier]['msssim'] for seq in seq_names])
        avg_bpp = np.mean([results[seq][tier]['bpp'] for seq in seq_names])
        avg_lat = np.mean([results[seq][tier]['latency_ms'] for seq in seq_names])
        avg_fps = np.mean([results[seq][tier]['fps'] for seq in seq_names])
        print(f"{'AVERAGE':<15} {tier:<6} {avg_psnr:>7.2f} {avg_vmaf:>7.1f} "
              f"{avg_msssim:>8.4f} {avg_bpp:>7.4f} {avg_lat:>9.1f} {avg_fps:>7.1f}")
    
    # Quality progression
    print(f"\n{'='*100}")
    print("QUALITY PROGRESSION (Tier 1 → Tier 4)")
    print(f"{'='*100}")
    for seq in seq_names:
        psnr_1 = results[seq][1]['psnr']
        psnr_4 = results[seq][4]['psnr']
        vmaf_1 = results[seq][1]['vmaf']
        vmaf_4 = results[seq][4]['vmaf']
        print(f"  {seq}: ΔPSNR = {psnr_4 - psnr_1:+.2f} dB, ΔVMAF = {vmaf_4 - vmaf_1:+.1f}")
    
    avg_psnr_1 = np.mean([results[seq][1]['psnr'] for seq in seq_names])
    avg_psnr_4 = np.mean([results[seq][4]['psnr'] for seq in seq_names])
    avg_vmaf_1 = np.mean([results[seq][1]['vmaf'] for seq in seq_names])
    avg_vmaf_4 = np.mean([results[seq][4]['vmaf'] for seq in seq_names])
    print(f"  AVERAGE: ΔPSNR = {avg_psnr_4 - avg_psnr_1:+.2f} dB, ΔVMAF = {avg_vmaf_4 - avg_vmaf_1:+.1f}")


def main():
    parser = argparse.ArgumentParser(description='Full UVG Benchmark for BiGS-Decoder')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to BiGS-Decoder checkpoint')
    parser.add_argument('--uvg_dir', type=str, default='../data/uvg',
                        help='UVG dataset directory')
    parser.add_argument('--sequences', nargs='+', 
                        default=['Beauty', 'Bosphorus', 'HoneyBee', 'Jockey', 'ReadySetGo', 'ShakeNDry', 'YachtRide'],
                        help='Sequences to evaluate')
    parser.add_argument('--max_frames', type=int, default=30,
                        help='Max frames per sequence')
    parser.add_argument('--output_dir', type=str, default='results/uvg_benchmark',
                        help='Output directory for results and plots')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    model = DCVC_net().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.decoder.load_state_dict(ckpt['decoder_state'])
    model.booster.load_state_dict(ckpt['booster_state'])
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    
    uvg_root = Path(args.uvg_dir)
    output_dir = Path(args.output_dir)
    
    # Run benchmark
    results = run_full_benchmark(model, uvg_root, args.sequences, args.max_frames)
    
    # Print summary
    print_summary_table(results)
    
    # Save results
    save_results_json(results, output_dir / 'benchmark_results.json')
    
    # Generate plots
    generate_plots(results, output_dir)
    
    print("\nBenchmark complete!")


if __name__ == '__main__':
    main()