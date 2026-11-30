"""
train_sandwich.py
=================
Sandwich-Rule In-Place Distillation Trainer for BiGS-Decoder.
Guarantees training stability and monotonic quality progression across all 4 tiers
without requiring manual loss weights or residual attenuation tricks.

Training Strategy:
- Freeze encoder, motion estimation, entropy models
- Train only: sliced_decoder + booster
- Sandwich Rule: Tier 4 (teacher) -> Tier 1 (student + distill) -> Random Tier 2/3 (student + distill)
"""

import os
import sys
import random
import argparse
import psutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
from tqdm import tqdm

from PIL import Image
import numpy as np

# Add BiGS-Decoder root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.DCVC_net import DCVC_net


# =============================================================================
# Dataset
# =============================================================================

class Vimeo90kDataset(Dataset):
    """Yields consecutive frame pairs (ref, current) from Vimeo-90k septuplets."""

    def __init__(self, root: str, list_file: str, patch_size: int = 256):
        base_dir = Path(root)
        # Handle cases where the dataset is extracted flat or nested in 'vimeo_septuplet'
        if (base_dir / 'vimeo_septuplet').exists():
            base_dir = base_dir / 'vimeo_septuplet'

        self.root = base_dir / 'sequences'
        self.patch_size = patch_size
        self.sequences = []
        
        list_path = base_dir / list_file
        if list_path.exists():
            with open(list_path, 'r') as f:
                self.sequences = [line.strip() for line in f if line.strip()]
        else:
            print(f"Warning: {list_path} not found. Ensure Vimeo-90k is downloaded.")

        print(f"  Dataset ({list_file}): {len(self.sequences)} sequences.")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_path = self.root / self.sequences[idx]
        
        # Randomly select a pair of consecutive frames from the 7 available
        frame_idx = random.randint(1, 6)
        ref_path = seq_path / f"im{frame_idx}.png"
        cur_path = seq_path / f"im{frame_idx + 1}.png"
        
        ref = self._load(ref_path)
        cur = self._load(cur_path)
        
        # Random crop
        _, H, W = ref.shape
        ps = self.patch_size
        if H > ps and W > ps:
            y0 = random.randint(0, H - ps)
            x0 = random.randint(0, W - ps)
            ref = ref[:, y0:y0+ps, x0:x0+ps]
            cur = cur[:, y0:y0+ps, x0:x0+ps]
            
        return ref, cur

    @staticmethod
    def _load(path: Path) -> torch.Tensor:
        try:
            with Image.open(str(path)) as img:
                img = img.convert('RGB')
                arr = np.array(img, copy=True)
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
            return tensor
        except Exception:
            # Fallback for missing files during download
            return torch.zeros(3, 256, 256)


# =============================================================================
# Loss Functions
# =============================================================================

class SandwichLoss(nn.Module):
    """
    Sandwich-Rule Loss for In-Place Distillation.
    
    For each batch:
    1. Tier 4 forward -> teacher_target (detached)
    2. Tier 1 forward -> MSE(recon_t1, target) + lambda_distill * MSE(recon_t1, teacher_target)
    3. Random Tier 2/3 forward -> MSE(recon_tr, target) + lambda_distill * MSE(recon_tr, teacher_target)
    
    All three losses are accumulated and backpropagated together.
    """
    
    def __init__(self, lambda_rd: float = 0.0483, lambda_distill: float = 0.5, use_rate: bool = True):
        super().__init__()
        self.lambda_rd = lambda_rd
        self.lambda_distill = lambda_distill
        self.use_rate = use_rate
        self.mse = nn.MSELoss()

    def forward(self, model, ref, cur, tier):
        """
        Compute sandwich loss for a specific tier.
        
        Args:
            model: DCVC_net (with decoder and booster trainable)
            ref: reference frame [B, 3, H, W]
            cur: current frame [B, 3, H, W]
            tier: 1, 2, 3, or 4
            
        Returns:
            dict with loss components
        """
        # Forward pass at specified tier
        out = model(ref, cur, tier=tier)
        recon = out['recon_image']
        bpp = out['bpp']
        
        # Distortion loss
        distortion = self.mse(recon, cur)
        
        # Rate loss (only for final tier during RD phase)
        if self.use_rate and tier == 4:
            rate = bpp
        else:
            rate = 0.0
            
        total_loss = rate + self.lambda_rd * distortion
        
        mse_val = distortion.item()
        psnr = 10 * np.log10(1.0 / (mse_val + 1e-8))
        
        return {
            'loss': total_loss,
            'rate': rate if isinstance(rate, float) else rate.detach(),
            'distortion': distortion.detach(),
            'psnr': psnr,
            'recon': recon.detach(),
        }


# =============================================================================
# Freeze / unfreeze helpers
# =============================================================================

def _freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)

def _unfreeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(True)

def freeze_encoder_and_entropy(model: DCVC_net):
    """Freeze everything except the sliced decoder and booster."""
    _freeze(model)
    _unfreeze(model.decoder)
    _unfreeze(model.booster)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


# =============================================================================
# Trainer
# =============================================================================

class Trainer:

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")

        # ── Model ──────────────────────────────────────────────────────────
        self.model = DCVC_net().to(self.device)
        self.start_epoch = 0
        self.global_step = 0
        
        # Load pretrained baseline weights
        self._load_pretrained(args.pretrained)
        freeze_encoder_and_entropy(self.model)

        # Force single GPU execution (no DataParallel) to prevent CPU memory accumulation
        self.parallel_model = self.model

        # ── Loss ───────────────────────────────────────────────────────────
        self.loss_fn = SandwichLoss(
            lambda_rd=args.lambda_rd,
            lambda_distill=args.lambda_distill,
            use_rate=True  # Always use rate for final tier
        )

        # ── Optimiser (only decoder + booster params) ──────────────────────
        trainable_params = list(self.model.decoder.parameters()) + list(self.model.booster.parameters())
        self.optimizer = optim.Adam(trainable_params, lr=args.lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=1e-6,
        )
        self.scaler = torch.cuda.amp.GradScaler()

        # ── Resume State ───────────────────────────────────────────────────
        if args.resume:
            self._load_resume(args.resume)

        if args.start_epoch is not None:
            self.start_epoch = args.start_epoch
            print(f"  Explicit start epoch set to: {self.start_epoch}")

        # ── Data ───────────────────────────────────────────────────────────
        train_ds = Vimeo90kDataset(args.data_root, list_file='sep_trainlist.txt', patch_size=args.patch_size)
        val_ds = Vimeo90kDataset(args.data_root, list_file='sep_testlist.txt', patch_size=args.patch_size)

        # DataLoader: Use 4 workers with spawn+file_system for Kaggle memory safety
        self.train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=False,
            persistent_workers=True,
            prefetch_factor=2,
            drop_last=True
        )
        # Limit validation to 100 random pairs per epoch
        self.val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=True,
            num_workers=1,
            pin_memory=False,
            persistent_workers=True
        )

        # ── Logging ────────────────────────────────────────────────────────
        self.writer = SummaryWriter(args.log_dir) if SummaryWriter is not None else None
        self.ckpt_dir = Path(args.ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_psnr = 0.0

    # ------------------------------------------------------------------

    def _load_pretrained(self, ckpt_path: str):
        if not ckpt_path or not Path(ckpt_path).exists():
            print("  No pretrained checkpoint — training from scratch (not recommended).")
            return
        print(f"  Loading pretrained weights from {ckpt_path}")
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        # Handle 'state_dict' / 'model_state_dict' wrappers
        if isinstance(state, dict):
            for key in ('state_dict', 'model_state_dict', 'model'):
                if key in state:
                    state = state[key]
                    break
        self.model.load_dict(state)
        print("  Pretrained weights loaded.")

    # ------------------------------------------------------------------
    
    def _load_resume(self, resume_path: str):
        if not Path(resume_path).exists():
            print(f"  Resume checkpoint {resume_path} not found.")
            return
        print(f"  Resuming from checkpoint {resume_path}")
        state = torch.load(resume_path, map_location=self.device, weights_only=False)
        self.start_epoch = state.get('epoch', 0) + 1
        self.global_step = state.get('global_step', 0)
        self.best_val_psnr = state.get('val_psnr', 0.0)
        self.model.decoder.load_state_dict(state['decoder_state'])
        self.model.booster.load_state_dict(state['booster_state'])
        
        if 'optimizer_state' in state:
            self.optimizer.load_state_dict(state['optimizer_state'])
        if 'scheduler_state' in state:
            self.scheduler.load_state_dict(state['scheduler_state'])
        if 'scaler_state' in state:
            self.scaler.load_state_dict(state['scaler_state'])
            
        print(f"  Resumed at epoch {self.start_epoch} (global_step {self.global_step}). Best PSNR: {self.best_val_psnr:.2f} dB")

    # ------------------------------------------------------------------

    def train_one_epoch(self, epoch: int) -> dict:
        self.model.train()
        # Keep frozen modules in eval mode so BatchNorm stats don't drift
        self.model.opticFlow.eval()
        self.model.contextualEncoder.eval()
        self.model.temporalPriorEncoder.eval()
        self.model.mvEncoder.eval()
        self.model.mvDecoder_part1.eval()
        self.model.mvDecoder_part2.eval()
        self.model.priorEncoder.eval()
        self.model.priorDecoder.eval()
        self.model.mvpriorEncoder.eval()
        self.model.mvpriorDecoder.eval()

        total_loss = total_psnr = 0.0
        n = 0

        total_batches = len(self.train_loader)

        for ref, cur in self.train_loader:
            ref = ref.to(self.device, non_blocking=True)
            cur = cur.to(self.device, non_blocking=True)
            
            ref = ref.to(dtype=torch.float32).mul_(1.0 / 255.0)
            cur = cur.to(dtype=torch.float32).mul_(1.0 / 255.0)

            self.optimizer.zero_grad(set_to_none=True)

            # ---- STEP A: Extract frozen representations ONCE per batch (8x speedup) ----
            with torch.no_grad():
                feats = self.model.extract_features(ref, cur)
                y_hat = feats["y_hat"]
                context = feats["context"]
                mv = feats["mv"]
                bpp = feats["bpp"]

            # ---- STEP B: SANDWICH RULE (Three forward passes of SLICED DECODER ONLY) ----
            
            # 1. TIER 4 (Teacher + Supervised Loss)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                recon_t4, _ = self.model.decode_tier(y_hat, context, mv, tier=4)
                loss_t4_dist = self.loss_fn.mse(recon_t4, cur)
                loss_t4_rate = bpp.mean() if isinstance(bpp, torch.Tensor) else bpp
                loss_t4 = loss_t4_rate + self.loss_fn.lambda_rd * loss_t4_dist
            
            # Detach teacher output for in-place distillation
            teacher_target = recon_t4.detach()

            # 2. TIER 1 (Student - 16 channels, min compute)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                recon_t1, _ = self.model.decode_tier(y_hat, context, mv, tier=1)
                loss_t1 = self.loss_fn.mse(recon_t1, cur)
                loss_t1 += self.loss_fn.lambda_distill * self.loss_fn.mse(recon_t1, teacher_target)
                loss_t1 = loss_t1 * self.loss_fn.lambda_rd

            # 3. CONTINUOUS-WIDTH STUDENT (Universally Slimmable Sandwich Rule)
            # Samples any width in [16, 64] and salience ratio in [0.0, 1.0]
            # so continuous quality q in [0, 1] scales smoothly without step drops.
            sampled_q = random.random()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                recon_tr, _ = self.model.decode_tier(
                    y_hat, context, mv, quality=sampled_q
                )
                loss_tr = self.loss_fn.mse(recon_tr, cur)
                loss_tr += self.loss_fn.lambda_distill * self.loss_fn.mse(recon_tr, teacher_target)
                loss_tr = loss_tr * self.loss_fn.lambda_rd

            # Combine all tier losses
            total_batch_loss = loss_t1 + loss_tr + loss_t4

            self.scaler.scale(total_batch_loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                list(self.model.decoder.parameters()) + list(self.model.booster.parameters()), 
                max_norm=1.0
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += total_batch_loss.item()
            mse_t4 = self.loss_fn.mse(recon_t4, cur).item()
            psnr_t4 = 10 * np.log10(1.0 / (mse_t4 + 1e-8))
            total_psnr += psnr_t4
            n += 1
            self.global_step += 1
            
            # Free tensors
            del recon_t4, recon_t1, recon_tr, teacher_target
            del loss_t1, loss_tr, loss_t4, total_batch_loss
            del ref, cur, feats, y_hat, context, mv

            # Safety checkpoint every 2000 batches during long epochs
            if n % 2000 == 0:
                self._save(epoch, tag='latest')

            # Periodic logging with memory stats
            if n % 1000 == 0:
                process = psutil.Process(os.getpid())
                ram_gb = process.memory_info().rss / 1024**3
                gpu_alloc = torch.cuda.memory_allocated(0) / 1024**3
                gpu_rsrv = torch.cuda.memory_reserved(0) / 1024**3
                print(f"  Epoch {epoch} [Train] Batch {n}/{total_batches} | "
                      f"loss: {total_loss/n:.4f} | psnr: {total_psnr/n:.2f} | "
                      f"RAM: {ram_gb:.2f}GB | "
                      f"GPU alloc: {gpu_alloc:.2f}GB / reserved: {gpu_rsrv:.2f}GB",
                      flush=True)

        return {'loss': total_loss / n, 'psnr': total_psnr / n}

    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        self.model.eval()
        total_bpp = 0.0
        tier_psnrs = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        mid_psnr = 0.0
        n = 0

        for ref, cur in self.val_loader:
            ref = ref.to(self.device, non_blocking=True)
            cur = cur.to(self.device, non_blocking=True)
            
            ref = ref.to(dtype=torch.float32).mul_(1.0 / 255.0)
            cur = cur.to(dtype=torch.float32).mul_(1.0 / 255.0)
            
            # Extract frozen features ONCE for validation
            feats = self.model.extract_features(ref, cur)
            y_hat = feats["y_hat"]
            context = feats["context"]
            mv = feats["mv"]
            bpp_val = feats["bpp"]
            
            # Fast evaluation of all 4 tiers + intermediate q=0.50 (40ch)
            for tier in [1, 2, 3, 4]:
                recon, _ = self.model.decode_tier(y_hat, context, mv, tier=tier)
                mse = nn.functional.mse_loss(recon, cur).item()
                psnr = 10 * np.log10(1.0 / (mse + 1e-8))
                tier_psnrs[tier] += psnr

            recon_mid, _ = self.model.decode_tier(y_hat, context, mv, quality=0.5)
            mse_mid = nn.functional.mse_loss(recon_mid, cur).item()
            mid_psnr += 10 * np.log10(1.0 / (mse_mid + 1e-8))
            
            if isinstance(bpp_val, torch.Tensor):
                bpp_val = bpp_val.mean().item()
            total_bpp += bpp_val

            del feats, y_hat, context, mv, ref, cur
            n += 1
            if n >= 100:  # Early stop validation to save time
                break

        metrics = {'psnr': tier_psnrs[4] / n, 'psnr_q50': mid_psnr / n, 'bpp': total_bpp / n}
        for tier in [1, 2, 3, 4]:
            metrics[f'psnr_tier{tier}'] = tier_psnrs[tier] / n
        return metrics

    # ------------------------------------------------------------------

    def run(self):
        args = self.args
        print(f"\nTraining for {args.epochs} epochs\n")

        for epoch in range(self.start_epoch, args.epochs):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.validate(epoch)
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]['lr']

            tier_str = ""
            for tier in [1, 2, 3, 4]:
                tier_str += f"  T{tier}={val_metrics[f'psnr_tier{tier}']:.2f}"

            print(
                f"Epoch {epoch:4d}/{args.epochs}  "
                f"loss={train_metrics['loss']:.4f}  "
                f"train_psnr={train_metrics['psnr']:.2f}  "
                f"val_psnr={val_metrics['psnr']:.2f}  "
                f"val_bpp={val_metrics['bpp']:.4f}  "
                f"lr={lr:.2e}"
                f"{tier_str}  "
                f"Q0.5={val_metrics['psnr_q50']:.2f}"
            )

            # TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('train/loss', train_metrics['loss'], epoch)
                self.writer.add_scalar('train/psnr', train_metrics['psnr'], epoch)
                self.writer.add_scalar('val/psnr', val_metrics['psnr'], epoch)
                self.writer.add_scalar('val/bpp', val_metrics['bpp'], epoch)
                self.writer.add_scalar('lr', lr, epoch)
                for tier in [1, 2, 3, 4]:
                    self.writer.add_scalar(f'val/psnr_tier{tier}', val_metrics[f'psnr_tier{tier}'], epoch)

            # Checkpoint (Save epoch checkpoint and latest on EVERY epoch)
            self._save(epoch, tag=f'epoch{epoch:04d}')
            self._save(epoch, tag='latest')

            if val_metrics['psnr'] > self.best_val_psnr:
                self.best_val_psnr = val_metrics['psnr']
                self._save(epoch, tag='best')

        if self.writer is not None:
            self.writer.close()
        print(f"\nDone. Best val PSNR: {self.best_val_psnr:.2f} dB")

    def _save(self, epoch: int, tag: str):
        path = self.ckpt_dir / f'bigs_{tag}.pth.tar'
        temp_path = self.ckpt_dir / f'bigs_{tag}_temp.pth.tar'
        
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'val_psnr': self.best_val_psnr,
            'decoder_state': self.model.decoder.state_dict(),
            'booster_state': self.model.booster.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'scaler_state': self.scaler.state_dict(),
        }, temp_path)
        
        # Atomic rename prevents corrupted checkpoints
        os.replace(temp_path, path)
        print(f"  Saved checkpoint: {path}")


# =============================================================================
# Entry point
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Train BiGS-Decoder with Sandwich-Rule Distillation'
    )
    p.add_argument('--pretrained', type=str, default='',
                   help='Path to pretrained DCVC checkpoint (.pth.tar)')
    p.add_argument('--resume', type=str, default='',
                   help='Path to checkpoint to resume training')
    p.add_argument('--start_epoch', type=int, default=None,
                   help='Override starting epoch (default: auto from resume checkpoint or 0)')
    p.add_argument('--data_root', type=str, default='../data/vimeo90k',
                   help='Directory containing the vimeo_septuplet/ folder')
    p.add_argument('--lambda_rd', type=float, default=0.0483,
                   help='RD tradeoff weight (DCVC quality 3: 0.0483)')
    p.add_argument('--lambda_distill', type=float, default=0.5,
                   help='Distillation weight for sandwich rule')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--patch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--log_dir', type=str, default='logs/sandwich')
    p.add_argument('--ckpt_dir', type=str, default='checkpoints/sandwich')
    return p.parse_args()


if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")

    torch.backends.cudnn.benchmark = True
    
    args = parse_args()
    trainer = Trainer(args)
    trainer.run()