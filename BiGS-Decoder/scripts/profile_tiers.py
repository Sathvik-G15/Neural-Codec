"""
profile_tiers.py
================
Exact FLOPs, Latency & MACs Profiler for BiGS-Decoder tiers.
Measures per-tier compute to verify dynamic range targets.
"""

import sys
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity

# Add BiGS-Decoder root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.DCVC_net import DCVC_net
from src.models.salience_mask import BitstreamSalienceRouter


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_flops(model, input_shape, tier):
    """Measure decoder FLOPs using torch.profiler."""
    model.eval()
    device = next(model.parameters()).device
    B, _, H, W = input_shape
    y_hat = torch.randn(B, model.out_channel_M, H // 16, W // 16, device=device)
    context = torch.randn(B, model.out_channel_N, H, W, device=device)
    mv = torch.randn(B, 2, H, W, device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            base = model.decoder(y_hat, context, tier=tier)
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=tier)
            _ = model.booster(base, mask)
    
        # Profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True) as prof:
            base = model.decoder(y_hat, context, tier=tier)
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=tier)
            _ = model.booster(base, mask)
    
    # Sum event FLOPs
    flops = sum(evt.flops for evt in prof.key_averages() if evt.flops is not None)
    return flops


def measure_latency(model, input_shape, tier, num_runs=50, warmup=10):
    """Measure decoder latency (ms/frame) and FPS."""
    model.eval()
    device = next(model.parameters()).device
    B, _, H, W = input_shape
    y_hat = torch.randn(B, model.out_channel_M, H // 16, W // 16, device=device)
    context = torch.randn(B, model.out_channel_N, H, W, device=device)
    mv = torch.randn(B, 2, H, W, device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            base = model.decoder(y_hat, context, tier=tier)
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=tier)
            _ = model.booster(base, mask)
    
        # Timed runs
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(num_runs):
            base = model.decoder(y_hat, context, tier=tier)
            mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=tier)
            _ = model.booster(base, mask)
        torch.cuda.synchronize()
        end = time.time()
    
    total_time = end - start
    avg_time = total_time / num_runs * 1000  # ms
    fps = 1000 / avg_time
    
    return avg_time, fps


def profile_model(model, input_shape=(1, 3, 256, 256)):
    """Full profiling across all tiers."""
    print(f"\n{'='*60}")
    print(f"BiGS-Decoder Profiling")
    print(f"Input shape: {input_shape}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"{'='*60}\n")
    
    # Parameter counts
    total_params, trainable_params = count_parameters(model)
    decoder_params = sum(p.numel() for p in model.decoder.parameters())
    booster_params = sum(p.numel() for p in model.booster.parameters())
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"  Decoder: {decoder_params:,}")
    print(f"  Booster: {booster_params:,}")
    print()
    
    results = {}
    
    for tier in [1, 2, 3, 4]:
        print(f"--- Tier {tier} ---")
        
        # FLOPs
        try:
            flops = measure_flops(model, input_shape, tier)
            gflops = flops / 1e9
            print(f"  FLOPs: {gflops:.2f} GFLOPs")
        except Exception as e:
            print(f"  FLOPs: Error - {e}")
            gflops = 0
        
        # Latency
        try:
            latency, fps = measure_latency(model, input_shape, tier)
            print(f"  Latency: {latency:.2f} ms/frame")
            print(f"  FPS: {fps:.1f}")
        except Exception as e:
            print(f"  Latency: Error - {e}")
            latency, fps = 0, 0
        
        results[tier] = {
            'gflops': gflops,
            'latency_ms': latency,
            'fps': fps,
        }
        print()
    
    # Summary
    print(f"{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Tier':<6} {'GFLOPs':>10} {'Latency (ms)':>14} {'FPS':>8}")
    print(f"{'-'*60}")
    for tier in [1, 2, 3, 4]:
        r = results[tier]
        print(f"{tier:<6} {r['gflops']:>10.2f} {r['latency_ms']:>14.2f} {r['fps']:>8.1f}")
    
    # Dynamic range
    if results[1]['gflops'] > 0 and results[4]['gflops'] > 0:
        dyn_range = results[4]['gflops'] / results[1]['gflops']
        print(f"\nDynamic Range (T4/T1): {dyn_range:.2f}x")
        if dyn_range >= 4.0:
            print("✓ PASS: Dynamic range >= 4x")
        else:
            print("✗ FAIL: Dynamic range < 4x")
    
    # Real-time check at Tier 1
    if results[1]['fps'] >= 60:
        print("✓ PASS: Tier 1 >= 60 FPS")
    else:
        print(f"✗ FAIL: Tier 1 only {results[1]['fps']:.1f} FPS (< 60)")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Profile BiGS-Decoder tiers')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='Path to trained BiGS-Decoder checkpoint')
    parser.add_argument('--pretrained', type=str, default='',
                        help='Path to pretrained DCVC baseline (for comparison)')
    parser.add_argument('--height', type=int, default=256, help='Input height')
    parser.add_argument('--width', type=int, default=256, help='Input width')
    parser.add_argument('--batch', type=int, default=1, help='Batch size')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Test BiGS-Decoder
    if args.checkpoint:
        print("\n>>> Profiling BiGS-Decoder (trained)")
        model = DCVC_net().to(device)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.decoder.load_state_dict(ckpt['decoder_state'])
        model.booster.load_state_dict(ckpt['booster_state'])
        model.eval()
        profile_model(model, input_shape=(args.batch, 3, args.height, args.width))
    else:
        print("\n>>> Profiling BiGS-Decoder (architecture)")
        model = DCVC_net().to(device)
        model.eval()
        profile_model(model, input_shape=(args.batch, 3, args.height, args.width))
    
    # Test baseline DCVC (for comparison)
    if args.pretrained:
        print("\n>>> Profiling Baseline DCVC (for comparison)")
        # Load original DCVC with progressive decoder
        from src.models.DCVC_net import DCVC_net as BaselineDCVC
        baseline = BaselineDCVC().to(device)
        state = torch.load(args.pretrained, map_location=device, weights_only=False)
        if isinstance(state, dict):
            for key in ('state_dict', 'model_state_dict', 'model'):
                if key in state:
                    state = state[key]
                    break
        baseline.load_dict(state)
        baseline.eval()
        # Note: Baseline uses progressive_decoder, different API
        # Would need separate profiling function


if __name__ == '__main__':
    main()