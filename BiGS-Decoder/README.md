# BiGS-Decoder: Bitstream-Guided Spatio-Channel Adaptive Decoder for Real-Time Neural Video Streaming

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB.svg)](https://python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A compute-scalable neural video decoder that enables **real-time adaptive streaming** across heterogeneous devices from a **single model** and **standard DCVC bitstream**.

## Key Innovations

| Innovation | Description | Impact |
|------------|-------------|--------|
| **Any-Width Sliced Context Fusion** | Dynamic channel slicing (16/32/48/64) in Part 2 contextual decoder | 4-5× FLOPs range (25→175 GFLOPs) |
| **RDD Temporal State Buffer** | Decouples reference context (full 64ch) from display tier | Zero temporal drift across tier switches |
| **Bitstream-Derived Salience (BDS)** | Zero-cost spatial mask from decoded MVs + latent magnitudes | Selective refinement only on salient regions |

## Results (Target)

| Metric | Tier 1 (Min) | Tier 2 (Low) | Tier 3 (Med) | Tier 4 (Full) |
|--------|-------------|--------------|--------------|---------------|
| **Channels** | 16 | 32 | 48 | 64 |
| **GFLOPs** | ~12 | ~42 | ~95 | ~156 |
| **VMAF** | Baseline | +1-2 | +3-5 | +5-7 |
| **FPS (1080p)** | **≥60** | 40-50 | 25-35 | 15-25 |
| **Refinement** | 0% | Top 25% | Top 50% | 100% |

## Architecture

```
Compressed Bitstream
        │
        ▼
┌───────────────────┐
│ DCVC Frozen       │  (Encoder, Motion, Entropy - unchanged)
│ Entropy & Motion  │
└───────┬───────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│ SlicedContextualDecoder (Any-Width)      │
│ Part1: Upsample y_hat → features (ch)    │
│ Part2: Fuse features + context (ch) → RGB│
│ Channels: 16/32/48/64 per tier           │
└───────┬──────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│ BitstreamSalienceRouter (Zero-Cost)      │
│ S = ||MV||₂ ⊙ ||ŷ||₁ → 16×16 pooling    │
│ Top-K% patches selected per tier         │
└───────┬──────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│ SpatialFrequencyBooster                  │
│ 3-layer CNN (3→32→32→3) + zero-init     │
│ Applied only to salient patches          │
└───────┬──────────────────────────────────┘
        │
        ▼
   ┌────┴────┐
   ▼         ▼
Display   Reference
Frame     Context (64ch)
(Tier k)  (RDD Buffer)
```

## Installation

```bash
# Clone and enter directory
cd BiGS-Decoder

# Install Python dependencies
pip install -r requirements.txt

# Build CUDA RANS extension (required for entropy coding)
python setup.py build_ext --inplace

# Download datasets
python scripts/download_vimeo90k.py --output_dir data/vimeo90k
python scripts/download_uvg.py --output_dir data/uvg
```

## Quick Start

### Training (Sandwich-Rule Distillation)

```bash
# Requires pretrained DCVC baseline checkpoint
# Download from: https://github.com/microsoft/DCVC/releases
python scripts/train_sandwich.py \
    --pretrained checkpoints/dcvc_baseline.pth.tar \
    --data_root data/vimeo90k \
    --lambda_rd 0.0483 \
    --epochs 300 \
    --batch_size 8 \
    --log_dir logs/sandwich \
    --ckpt_dir checkpoints/sandwich
```

**Kaggle/Colab Training:**
```python
# In notebook - handles memory constraints automatically
!git clone <your-repo> BiGS-Decoder
%cd BiGS-Decoder
!pip install -r requirements.txt
!python setup.py build_ext --inplace
!python scripts/download_vimeo90k.py --output_dir data/vimeo90k
!python scripts/train_sandwich.py --config configs/train_sandwich.yaml
```

### Profiling Tiers

```bash
python scripts/profile_tiers.py \
    --checkpoint checkpoints/sandwich/bigs_best.pth.tar \
    --height 256 --width 256
```

### Evaluation

```bash
# GOP drift test (60 frames, verifies RDD buffer)
python scripts/eval_gop_drift.py \
    --checkpoint checkpoints/sandwich/bigs_best.pth.tar \
    --uvg_dir data/uvg \
    --sequences Beauty Bosphorus HoneyBee

# Full UVG benchmark + paper plots
python scripts/eval_uvg_full.py \
    --checkpoint checkpoints/sandwich/bigs_best.pth.tar \
    --uvg_dir data/uvg \
    --output_dir results/uvg_benchmark
```

## Project Structure

```
BiGS-Decoder/
├── src/
│   ├── models/
│   │   ├── DCVC_net.py           # Main model with BiGS integration
│   │   ├── sliced_decoder.py     # Any-width channel-sliced decoder
│   │   ├── salience_mask.py      # BDS router + spatial booster
│   │   ├── video_net.py          # DCVC components (ResBlock, GDN, ME_Spynet)
│   │   ├── entropy_models/       # BitEstimator, GaussianEncoder
│   │   └── priors.py             # Prior networks
│   ├── layers/                   # subpel_conv3x3, MaskedConv2d, GDN
│   ├── utils/                    # Stream helpers, video I/O, metrics
│   └── cpp/py_rans/              # CUDA RANS entropy coder
├── scripts/
│   ├── train_sandwich.py         # Sandwich-rule distillation trainer
│   ├── profile_tiers.py          # FLOPs/latency profiler
│   ├── eval_gop_drift.py         # 60-frame temporal drift test
│   ├── eval_uvg_full.py          # Full benchmark + 5 paper plots
│   ├── download_*.py             # Dataset downloaders
│   └── upload_to_kaggle.py       # Kaggle integration
├── configs/
│   ├── train_sandwich.yaml
│   ├── eval_uvg.yaml
│   └── model_config.yaml
├── checkpoints/                  # Model weights
├── data/                         # Datasets
├── logs/                         # TensorBoard logs
├── results/                      # Evaluation outputs
├── requirements.txt
├── setup.py                      # CUDA extension builder
└── README.md
```

## Training Strategy: Sandwich Rule

The Sandwich Rule provides stable in-place distillation without manual loss weighting:

```
For each batch:
  1. Tier 4 forward → teacher_target = recon_t4.detach()
  2. Tier 1 forward → L1 = MSE(t1, gt) + λ_distill * MSE(t1, teacher)
  3. Random Tier 2/3 → Lr = MSE(tr, gt) + λ_distill * MSE(tr, teacher)
  4. Tier 4 forward → L4 = Rate + λ_rd * MSE(t4, gt)
  5. Total loss = L1 + Lr + L4 → backward()
```

This ensures:
- Tier 1 learns strong baseline representations
- Intermediate tiers bridge the quality gap
- Tier 4 maintains full quality
- No gradient vanishing or training instability

## Zero-Drift Guarantee (RDD Buffer)

Traditional progressive decoders suffer from temporal drift because frame `t+1` uses frame `t`'s degraded reconstruction as reference.

**BiGS-Decoder solves this with Reference-Display Decoupling:**

```python
def forward(self, ref, cur, tier=4):
    # ... motion compensation, entropy decoding ...
    
    # Display path: tier-specific quality
    recon_display = booster(decoder(y_hat, context, tier), mask)
    
    # Reference path: ALWAYS full 64ch context
    context_ref = context  # Unmodified, full quality
    
    return {
        'recon_image': recon_display,    # For display (tier k)
        'context_ref': context_ref,      # For next frame's motion comp
        'mask': mask,
        'bpp': bpp
    }
```

This allows **dynamic tier switching on any frame** without error accumulation.

## Citation

```bibtex
@misc{bigs-decoder,
  title={BiGS-Decoder: Bitstream-Guided Spatio-Channel Adaptive Decoder for Real-Time Neural Video Streaming},
  author={},
  year={2026},
  note={In preparation}
}
```

## References

1. Li et al., "DCVC: Deep Contextual Video Compression," NeurIPS 2021
2. Li et al., "DCVC-RT: Real-Time Neural Video Coding," CVPR 2025
3. Huang et al., "Multi-Scale Dense Networks for Resource Efficient Image Classification" (MSDNet)
4. Figurnov et al., "Spatially Adaptive Computation Time for Residual Networks" (SACT)

## License

MIT License - see LICENSE file for details.

Based on Microsoft DCVC (MIT License).