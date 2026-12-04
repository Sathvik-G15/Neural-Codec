"""
train_universal_enhancer.py
===========================
Lightweight Universally Slimmable trainer for UniversalAdaptiveEnhancer.
Teaches the enhancer (~11K params) to deblock and sharpen compressed frames from
H.264 / H.265 / VP9 / AV1 at any continuous quality q in [0.0, 1.0].

Uses Vimeo-90k sequences compressed on-the-fly with FFmpeg (libx264 / libx265)
and trains with the Sandwich Rule (q=1.0 teacher, q=0.0 floor, random q in [0,1]).
"""

import argparse
import io
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.universal_enhancer import UniversalAdaptiveEnhancer


class CompressedVimeoDataset(Dataset):
    """Yields (gt_curr, comp_prev, comp_curr) from Vimeo-90k via FFmpeg compression."""

    def __init__(self, root: str, list_file: str, patch_size: int = 256, max_samples: int = 4000):
        base_dir = Path(root)
        if (base_dir / "vimeo_septuplet").exists():
            base_dir = base_dir / "vimeo_septuplet"

        self.root = base_dir / "sequences"
        self.patch_size = patch_size
        self.sequences = []

        list_path = base_dir / list_file
        if list_path.exists():
            with open(list_path, "r") as f:
                self.sequences = [line.strip() for line in f if line.strip()]
        if max_samples and len(self.sequences) > max_samples:
            self.sequences = self.sequences[:max_samples]
        print(f"  UniversalEnhancer Dataset ({list_file}): {len(self.sequences)} sequences.")

    def __len__(self):
        return len(self.sequences)

    def _load_crop(self, p1: Path, p2: Path):
        with Image.open(p1) as i1, Image.open(p2) as i2:
            a1 = np.asarray(i1.convert("RGB"), dtype=np.uint8)
            a2 = np.asarray(i2.convert("RGB"), dtype=np.uint8)
        h, w, _ = a1.shape
        ps = self.patch_size
        if h >= ps and w >= ps:
            y = random.randint(0, h - ps)
            x = random.randint(0, w - ps)
            a1 = a1[y:y + ps, x:x + ps]
            a2 = a2[y:y + ps, x:x + ps]
        return a1, a2

    @staticmethod
    def _compress_pair_ffmpeg(a1: np.ndarray, a2: np.ndarray):
        """Compress a 2-frame clip with libx264 or libx265 at varied CRF."""
        h, w, _ = a1.shape
        codec = random.choice(["libx264", "libx265"])
        crf = str(random.randint(28, 38))
        raw_in = np.stack([a1, a2], axis=0).tobytes()

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "clip.mp4")
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                "-c:v", codec, "-crf", crf, "-preset", "ultrafast", "-pix_fmt", "yuv420p", vid_path,
            ], input=raw_in, check=True)
            raw_out = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", vid_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
        fb = w * h * 3
        c1 = np.frombuffer(raw_out[:fb], dtype=np.uint8).reshape(h, w, 3)
        c2 = np.frombuffer(raw_out[fb:2 * fb], dtype=np.uint8).reshape(h, w, 3)
        return c1, c2

    def __getitem__(self, idx):
        seq_dir = self.root / self.sequences[idx]
        f_idx = random.randint(1, 6)
        a1, a2 = self._load_crop(seq_dir / f"im{f_idx}.png", seq_dir / f"im{f_idx + 1}.png")
        try:
            c1, c2 = self._compress_pair_ffmpeg(a1, a2)
        except Exception:
            # Fallback to JPEG compression if ffmpeg is unavailable
            buf1, buf2 = io.BytesIO(), io.BytesIO()
            q = random.randint(25, 60)
            Image.fromarray(a1).save(buf1, format="JPEG", quality=q)
            Image.fromarray(a2).save(buf2, format="JPEG", quality=q)
            c1 = np.asarray(Image.open(buf1).convert("RGB"), dtype=np.uint8)
            c2 = np.asarray(Image.open(buf2).convert("RGB"), dtype=np.uint8)

        gt = torch.from_numpy(a2.copy()).permute(2, 0, 1).float() / 255.0
        cp1 = torch.from_numpy(c1.copy()).permute(2, 0, 1).float() / 255.0
        cp2 = torch.from_numpy(c2.copy()).permute(2, 0, 1).float() / 255.0
        return gt, cp1, cp2


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training UniversalAdaptiveEnhancer on {device}")

    model = UniversalAdaptiveEnhancer().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    mse_fn = nn.MSELoss()

    train_ds = CompressedVimeoDataset(args.data_root, "sep_trainlist.txt", args.patch_size, args.max_samples)
    val_ds = CompressedVimeoDataset(args.data_root, "sep_testlist.txt", args.patch_size, min(200, args.max_samples))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_psnr = -1.0

    if args.resume and Path(args.resume).exists():
        print(f"  Resuming UniversalAdaptiveEnhancer from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_psnr = ckpt.get("val_psnr", -1.0)
        print(f"  Resumed at epoch {start_epoch} (best_psnr={best_psnr:.2f} dB)")

    if args.start_epoch is not None:
        start_epoch = args.start_epoch
        print(f"  Explicit start_epoch set to {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tot_loss = 0.0
        for step, (gt, cp1, cp2) in enumerate(train_loader, 1):
            gt, cp1, cp2 = gt.to(device), cp1.to(device), cp2.to(device)
            optimizer.zero_grad(set_to_none=True)

            # Sandwich Rule: q=1.0 (teacher), q=0.0 (floor), random q in [0, 1]
            out_full, _ = model(cp2, prev_rgb=cp1, quality=1.0)
            loss_full = mse_fn(out_full, gt)
            teacher = out_full.detach()

            out_min, _ = model(cp2, prev_rgb=cp1, quality=0.0)
            loss_min = mse_fn(out_min, gt) + 0.5 * mse_fn(out_min, teacher)

            q_rand = random.random()
            out_rand, _ = model(cp2, prev_rgb=cp1, quality=q_rand)
            loss_rand = mse_fn(out_rand, gt) + 0.5 * mse_fn(out_rand, teacher)

            loss = loss_full + loss_min + loss_rand
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

            if step % 100 == 0:
                print(f"  Epoch {epoch} Batch {step}/{len(train_loader)} | loss={tot_loss / step:.6f}", flush=True)

        # Validate
        model.eval()
        raw_psnr = enh_psnr = 0.0
        n = 0
        with torch.no_grad():
            for gt, cp1, cp2 in val_loader:
                gt, cp1, cp2 = gt.to(device), cp1.to(device), cp2.to(device)
                enh, _ = model(cp2, prev_rgb=cp1, quality=1.0)
                mse_r = mse_fn(cp2, gt).item()
                mse_e = mse_fn(enh, gt).item()
                raw_psnr += 10.0 * np.log10(1.0 / (mse_r + 1e-10))
                enh_psnr += 10.0 * np.log10(1.0 / (mse_e + 1e-10))
                n += 1
        raw_psnr /= max(1, n)
        enh_psnr /= max(1, n)
        print(f"Epoch {epoch}/{args.epochs} | loss={tot_loss / max(1, len(train_loader)):.6f} | raw={raw_psnr:.2f} dB -> enhanced={enh_psnr:.2f} dB ({enh_psnr - raw_psnr:+.2f} dB)")

        state = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_psnr": enh_psnr,
        }
        torch.save(state, ckpt_dir / f"universal_enhancer_epoch{epoch:04d}.pth.tar")
        torch.save(state, ckpt_dir / "universal_enhancer_latest.pth.tar")
        if enh_psnr > best_psnr:
            best_psnr = enh_psnr
            torch.save(state, ckpt_dir / "universal_enhancer_best.pth.tar")
            print(f"  Saved best enhancer: {ckpt_dir / 'universal_enhancer_best.pth.tar'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--ckpt_dir", type=str, default="checkpoints/universal")
    p.add_argument("--resume", type=str, default="", help="Checkpoint to resume from")
    p.add_argument("--start_epoch", type=int, default=None, help="Override start epoch")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--max_samples", type=int, default=4000)
    p.add_argument("--lr", type=float, default=5e-4)
    train(p.parse_args())
