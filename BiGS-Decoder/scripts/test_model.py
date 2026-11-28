"""
test_model.py
=============
Quick sanity check for BiGS-Decoder model loading and forward pass.
"""

import sys
from pathlib import Path

import torch

# Add BiGS-Decoder root to path (so src.models works as a package)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.DCVC_net import DCVC_net


def test_model():
    """Test model initialization and forward pass."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Initialize model
    model = DCVC_net().to(device)
    print("Model initialized")
    
    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    decoder_params = sum(p.numel() for p in model.decoder.parameters())
    booster_params = sum(p.numel() for p in model.booster.parameters())
    print(f"Total params: {total:,}")
    print(f"Decoder params: {decoder_params:,}")
    print(f"Booster params: {booster_params:,}")
    
    # Test forward pass at all tiers
    B, C, H, W = 1, 3, 256, 256
    ref = torch.randn(B, C, H, W, device=device)
    cur = torch.randn(B, C, H, W, device=device)
    
    model.eval()
    with torch.no_grad():
        for tier in [1, 2, 3, 4]:
            out = model(ref, cur, tier=tier)
            recon = out['recon_image']
            print(f"Tier {tier}: recon shape = {recon.shape}, "
                  f"has context_ref = {'context_ref' in out}, "
                  f"has mask = {'mask' in out}")
    
    print("\n[OK] All tests passed!")


def test_sliced_decoder():
    """Test SlicedContextualDecoder directly."""
    from src.models.sliced_decoder import SlicedContextualDecoder
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    decoder = SlicedContextualDecoder(out_channel_M=96, max_N=64).to(device)
    
    # Test input: y_hat [B, 96, 16, 16], context [B, 64, 256, 256]
    y_hat = torch.randn(1, 96, 16, 16, device=device)
    context = torch.randn(1, 64, 256, 256, device=device)
    
    decoder.eval()
    with torch.no_grad():
        for tier in [1, 2, 3, 4]:
            recon = decoder(y_hat, context, tier=tier)
            print(f"Tier {tier}: recon shape = {recon.shape}")
    
    print("\n[OK] SlicedDecoder test passed!")


def test_salience_mask():
    """Test BitstreamSalienceRouter and SpatialFrequencyBooster."""
    from src.models.salience_mask import BitstreamSalienceRouter, SpatialFrequencyBooster
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test router
    mv = torch.randn(1, 2, 256, 256, device=device)
    y_hat = torch.randn(1, 96, 16, 16, device=device)
    
    for tier in [1, 2, 3, 4]:
        mask = BitstreamSalienceRouter.get_mask(mv, y_hat, tier=tier)
        print(f"Tier {tier}: mask shape = {mask.shape}, "
              f"active ratio = {mask.mean().item():.3f}")
    
    # Test booster
    booster = SpatialFrequencyBooster(channels=32).to(device)
    rgb = torch.rand(1, 3, 256, 256, device=device)
    mask = torch.ones(1, 1, 256, 256, device=device)
    
    booster.eval()
    with torch.no_grad():
        out = booster(rgb, mask)
        print(f"Booster output shape: {out.shape}")
    
    print("\n[OK] SalienceMask test passed!")


if __name__ == '__main__':
    print("=" * 50)
    print("Testing SlicedContextualDecoder...")
    print("=" * 50)
    test_sliced_decoder()
    
    print("\n" + "=" * 50)
    print("Testing SalienceMask...")
    print("=" * 50)
    test_salience_mask()
    
    print("\n" + "=" * 50)
    print("Testing Full DCVC_net...")
    print("=" * 50)
    test_model()