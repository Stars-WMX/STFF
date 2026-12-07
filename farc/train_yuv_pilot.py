"""Train the existing frozen STFF + Laplacian FARR prototype directly from YUV420p8.

Put this file in STFF-main/farc/train_yuv_pilot.py and run it as a module
from the INNER STFF-main repository root: python -m farc.train_yuv_pilot ...

This is a technical pilot, NOT a reproduction of full STFF training or
full-resolution video evaluation. Train only on the 5 training sequences;
'paris' is held out for patch-based validation.
"""

import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .residual import ResidualSTFF

# Four pilot train sequences, plus one additional FULL-HD train sequence
# already completed in the earlier 20-video batch.
REQUIRED_TRAIN = (
    "waterfall_352x288_260.yuv",
    "hallmonitor_352x288_300.yuv",
    "videoSRC001_640x360_150.yuv",
    "videoSRC009_640x360_150.yuv",
)
OPTIONAL_TRAIN = ("11skateboarding-10_1920x1080_87.yuv",)
VALIDATION = ("paris_352x288_1065.yuv",)
FILENAME = re.compile(r"^.+_(\d+)x(\d+)_(\d+)\.yuv$", re.IGNORECASE)


class YuvPair:
    """Memory-map only one Y plane on demand; never load the full YUV to RAM."""

    def __init__(self, root: Path, split: str, filename: str, required=True):
        match = FILENAME.match(filename)
        if match is None:
            raise ValueError(f"Cannot parse resolution/frame count: {filename}")
        self.width, self.height, self.frames = map(int, match.groups())
        if self.width % 2 or self.height % 2:
            raise ValueError(f"YUV420 requires even width and height: {filename}")
        self.filename = filename
        self.split = split
        self.y_bytes = self.width * self.height
        self.frame_bytes = self.y_bytes * 3 // 2
        self.expected_bytes = self.frames * self.frame_bytes
        stem = Path(filename).stem
        self.gt_path = root / split / filename
        self.lq_path = root / "qp37" / split / (stem + "_qp37.yuv")

        if not self.gt_path.is_file() or not self.lq_path.is_file():
            if required:
                raise FileNotFoundError(
                    f"Missing YUV pair for {filename}:\n  GT: {self.gt_path}\n  LQ: {self.lq_path}"
                )
            self.available = False
            return

        for label, path in (("GT", self.gt_path), ("LQ", self.lq_path)):
            actual = path.stat().st_size
            if actual != self.expected_bytes:
                raise ValueError(
                    f"{label} size mismatch for {filename}: {actual} vs {self.expected_bytes} bytes"
                )
        self.available = True
        self.gt = np.memmap(self.gt_path, dtype=np.uint8, mode="r", shape=(self.frames, self.frame_bytes))
        self.lq = np.memmap(self.lq_path, dtype=np.uint8, mode="r", shape=(self.frames, self.frame_bytes))

    def patch(self, array, frame, top, left, size):
        # First Y bytes are luma; trailing UV data is deliberately ignored.
        y = array[frame, :self.y_bytes].reshape(self.height, self.width)
        return np.array(y[top:top+size, left:left+size], dtype=np.float32, copy=True) / 255.0

    def sample(self, center, top, left, size, clip):
        radius = clip // 2
        lq_frames = np.stack(
            [self.patch(self.lq, center + offset, top, left, size)
             for offset in range(-radius, radius + 1)], axis=0
        )
        gt_center = self.patch(self.gt, center, top, left, size)[None, ...]
        return torch.from_numpy(lq_frames), torch.from_numpy(gt_center)


class TrainClips(Dataset):
    def __init__(self, pairs, steps, clip, crop, seed):
        self.pairs = pairs
        self.steps = steps
        self.clip = clip
        self.crop = crop
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.steps

    def __getitem__(self, index):
        pair = self.pairs[int(self.rng.integers(len(self.pairs)))]
        radius = self.clip // 2
        center = int(self.rng.integers(radius, pair.frames - radius))
        top = int(self.rng.integers(0, pair.height - self.crop + 1))
        left = int(self.rng.integers(0, pair.width - self.crop + 1))
        return pair.sample(center, top, left, self.crop, self.clip)


class ValidationClips(Dataset):
    def __init__(self, pair, clip, crop, count):
        self.pair, self.clip, self.crop = pair, clip, crop
        radius = clip // 2
        centers = np.linspace(radius, pair.frames - radius - 1, num=count, dtype=int)
        # Fixed, spatially spread crops. This is patch-based validation only.
        fractions = ((0.25, 0.25), (0.5, 0.5), (0.75, 0.75), (0.25, 0.75))
        self.positions = []
        for idx, center in enumerate(centers):
            fy, fx = fractions[idx % len(fractions)]
            top = int(round((pair.height - crop) * fy))
            left = int(round((pair.width - crop) * fx))
            self.positions.append((int(center), top, left))

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        center, top, left = self.positions[index]
        return self.pair.sample(center, top, left, self.crop, self.clip)


def charbonnier(pred, target, epsilon=1e-3):
    return torch.sqrt((pred - target).square() + epsilon**2).mean()


def psnr_from_mse(mse):
    return -10.0 * math.log10(max(float(mse), 1e-12))


@torch.no_grad()
def evaluate(model, loader, device, clip):
    """Compare HEVC, STFF, FARR from same forward on held-out YUV patches."""
    model.eval()
    center = clip // 2
    squared = {"hevc": 0., "stff": 0., "farr": 0.}
    count = 0
    captured = {}

    def capture_baseline(module, inputs, output):
        captured["output"] = output.detach()

    handle = model.base.register_forward_hook(capture_baseline)
    try:
        for low, gt in loader:
            low = low.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            captured.clear()
            pred_clip = model(low)
            base_clip = captured.get("output")
            if base_clip is None:
                raise RuntimeError("STFF forward hook did not capture baseline")
            if pred_clip.shape != base_clip.shape:
                raise RuntimeError("Model and STFF baseline shape mismatch")
            candidates = {
                "hevc": low[:, center:center+1].clamp(0., 1.),
                "stff": base_clip[:, center].clamp(0., 1.),
                "farr": pred_clip[:, center].clamp(0., 1.),
            }
            for name, output in candidates.items():
                squared[name] += (output - gt).square().sum().item()
            count += gt.numel()
    finally:
        handle.remove()
    if count == 0:
        raise RuntimeError("No validation samples")
    result = {name + "_psnr": psnr_from_mse(value / count)
              for name, value in squared.items()}
    result["delta_farr_vs_stff_db"] = result["farr_psnr"] - result["stff_psnr"]
    return result


def main():
    ap = argparse.ArgumentParser(description="STFF/FARR pilot training from YUV420p8 pairs")
    ap.add_argument("--data-root", required=True, help="Outer STFF-main folder containing train/ and qp37/")
    ap.add_argument("--checkpoint", required=True, help="Original STFF pretrained checkpoint (read-only)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--clip", type=int, default=3, help="Odd clip length, try 3 first on 4GB VRAM")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output-root", default="exp", help="Inside repo; creates a new unique run subfolder")
    args = ap.parse_args()

    if args.steps < 1 or args.crop < 16 or args.crop % 8 or args.clip < 3 or args.clip % 2 != 1:
        ap.error("Use --steps >=1, --crop >=16 divisible by 8, and odd --clip >=3")
    if args.val_every < 1 or args.val_samples < 1 or args.lr <= 0:
        ap.error("val-every/val-samples/lr must be positive")
    root = Path(args.data_root).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; original STFF may require CUDA DCN ops")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_pairs = [YuvPair(root, "train", name) for name in REQUIRED_TRAIN]
    for name in OPTIONAL_TRAIN:
        optional = YuvPair(root, "train", name, required=False)
        if optional.available:
            train_pairs.append(optional)
        else:
            print(f"[NOTE] Optional completed training pair absent, skipping: {name}")
    val_pair = YuvPair(root, "validation", VALIDATION[0])
    for pair in [*train_pairs, val_pair]:
        if args.crop > pair.height or args.crop > pair.width:
            raise ValueError(f"Crop {args.crop} too large for {pair.filename}")
        if pair.frames < args.clip:
            raise ValueError(f"Clip {args.clip} too long for {pair.filename}")

    train_ds = TrainClips(train_pairs, args.steps, args.clip, args.crop, args.seed)
    val_ds = ValidationClips(val_pair, args.clip, args.crop, args.val_samples)
    train_loader = DataLoader(train_ds, batch_size=1, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0, pin_memory=True)

    print("CUDA:", torch.cuda.get_device_name(0))
    print("Train sequences:", [p.filename for p in train_pairs])
    print("Validation sequences:", [val_pair.filename])
    print(f"Clip={args.clip}, crop={args.crop}, batch=1, steps={args.steps}")
    print("Loss: Charbonnier on center frame. Entire STFF frozen. FARR: existing Laplacian prototype.")

    model = ResidualSTFF()
    model.load_base_checkpoint(str(checkpoint))
    model.to(device).train()
    assert not model.base.training and all(not p.requires_grad for p in model.base.parameters())
    opt = torch.optim.Adam(model.correction.parameters(), lr=args.lr)

    # Do not create output folder until dataset and checkpoint have passed checks.
    name = "farr_yuv_pilot_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(args.output_root).expanduser().resolve() / name
    output.mkdir(parents=True, exist_ok=False)
    meta = {
        "data_root": str(root), "checkpoint": str(checkpoint),
        "train": [p.filename for p in train_pairs], "validation": [val_pair.filename],
        "steps": args.steps, "clip": args.clip, "crop": args.crop,
        "learning_rate": args.lr, "seed": args.seed,
        "validation_samples": args.val_samples,
        "notes": "Experimental patch/crop pilot; not a full-video PSNR benchmark. No new LMDB/MP4.",
    }
    (output / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Output directory:", output)

    torch.cuda.reset_peak_memory_stats()
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "step", "train_charbonnier", "hevc_psnr", "stff_psnr", "farr_psnr",
            "delta_farr_vs_stff_db", "peak_vram_mib"])
        writer.writeheader()
        for step, (low, gt) in enumerate(train_loader, start=1):
            model.train()
            low = low.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            prediction = model(low)[:, args.clip // 2]  # [B,1,crop,crop]
            loss = charbonnier(prediction, gt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            opt.step()

            row = {
                "step": step, "train_charbonnier": f"{loss.item():.8f}",
                "peak_vram_mib": f"{torch.cuda.max_memory_allocated()/2**20:.1f}"}
            if step == 1 or step % 5 == 0:
                print(f"step={step:04d} train_loss={loss.item():.6f} "
                      f"peak_vram={row['peak_vram_mib']} MiB", flush=True)
            if step % args.val_every == 0 or step == args.steps:
                scores = evaluate(model, val_loader, device, args.clip)
                row.update({key: f"{value:.5f}" for key, value in scores.items()})
                print("  VALIDATION (fixed Y-crops of paris): "
                      f"HEVC={scores['hevc_psnr']:.4f} "
                      f"STFF={scores['stff_psnr']:.4f} "
                      f"FARR={scores['farr_psnr']:.4f} dB "
                      f"Δ(FARR-STFF)={scores['delta_farr_vs_stff_db']:+.4f} dB",
                      flush=True)
                ckpt_out = output / f"correction_step_{step:04d}.pth"
                model.save_correction(str(ckpt_out), step=step)
                print("  Saved:", ckpt_out, flush=True)
            writer.writerow(row)
            f.flush()
    print("TRAINING PILOT COMPLETE. Log:", output / "metrics.csv")
    print("Do not infer full-video improvement from cropped validation results.")


if __name__ == "__main__":
    main()
