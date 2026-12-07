"""A1 ablation: frozen STFF + correction CNN without Laplacian input.

Place as STFF-main/farc/train_noedge_ablation.py and run from the inner
STFF-main root with `python -m farc.train_noedge_ablation ...`.

Uses the same 129-input-channel conv, 38849 parameters, sample selection,
optimizer and loss as train_yuv_pilot.py. The additional input map is zeros,
so Laplacian information is absent without altering parameter count.

Does not overwrite STFF checkpoints or modify existing source. Optionally
measures sampled whole frames from held-out paris at the end.
"""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .residual import ResidualSTFF
from .train_yuv_pilot import (
    REQUIRED_TRAIN, OPTIONAL_TRAIN, VALIDATION,
    YuvPair, TrainClips, ValidationClips, charbonnier, evaluate,
)
from .eval_fullframes import make_reader, evaluate_one, FILE


class NoEdgeCorrection(nn.Module):
    """Existing correction CNN, identical weights and shape; 129th map is zero.

    Reuses the original Conv layers (no new random initialization), so this
    has exactly the original model's parameter count and parameter names.
    """

    def __init__(self, original_correction):
        super().__init__()
        self.layers = original_correction.layers

    def forward(self, features, decoded_frame):
        if features.ndim != 4 or decoded_frame.ndim != 4:
            raise ValueError("Expected 4D feature and decoded tensors")
        if decoded_frame.shape[1] != 1 or features.shape[0] != decoded_frame.shape[0]:
            raise ValueError("Expected [B,1,H,W] decoded frame")
        zeros = torch.zeros_like(decoded_frame)
        return self.layers(torch.cat([features, zeros], dim=1))


def build_model(checkpoint, device):
    model = ResidualSTFF()
    # Retain precisely the initialized layers and state_dict key names.
    model.correction = NoEdgeCorrection(model.correction)
    model.load_base_checkpoint(str(checkpoint))
    model = model.to(device)
    model.train()
    assert not model.base.training
    assert all(not p.requires_grad for p in model.base.parameters())
    assert sum(p.numel() for p in model.correction.parameters()) == 38849
    return model


def check_args(args):
    if args.steps < 1 or args.clip < 3 or args.clip % 2 != 1:
        raise ValueError("Use steps>=1 and odd clip>=3")
    if args.crop < 16 or args.crop % 8:
        raise ValueError("Crop must be divisible by 8 and >=16")
    if args.val_every < 1 or args.val_samples < 1 or args.lr <= 0:
        raise ValueError("Invalid validation or learning rate")
    if args.fullframe_samples < 0 or args.fullframe_samples > 1063:
        raise ValueError("fullframe-samples must be in [0,1063]")


def get_pairs(root, clip, crop):
    train_pairs = [YuvPair(root, "train", name) for name in REQUIRED_TRAIN]
    for name in OPTIONAL_TRAIN:
        p = YuvPair(root, "train", name, required=False)
        if p.available:
            train_pairs.append(p)
        else:
            print("[NOTE] Optional train pair absent:", name)
    val_pair = YuvPair(root, "validation", VALIDATION[0])
    for pair in (*train_pairs, val_pair):
        if crop > min(pair.height, pair.width) or pair.frames < clip:
            raise ValueError("Incompatible crop/clip: " + pair.filename)
    return train_pairs, val_pair


def run_fullframe_validation(model, root, outdir, count, device, steps):
    """Held-out sampled full-frame validation, NOT full-sequence protocol."""
    gt_mem, w, h, frames = make_reader(root / "validation" / FILE)
    lq_mem, w2, h2, f2 = make_reader(
        root / "qp37" / "validation" / "paris_352x288_1065_qp37.yuv",
        metadata_name=FILE,
    )
    if (w, h, frames) != (w2, h2, f2):
        raise ValueError("GT/LQ metadata mismatch")
    idx = np.linspace(1, frames - 2, num=count, dtype=int).tolist()
    model.eval()
    all_rows, all_summaries = [], []
    for step in steps:
        model.load_correction(str(outdir / f"correction_step_{step:04d}.pth"))
        rows, summary = evaluate_one(
            model, idx, gt_mem, lq_mem, w, h, device, f"A1_none_step_{step:04d}"
        )
        all_rows.extend(rows)
        all_summaries.append(summary)
        print("\nFULLFRAME (sampled):", f"step={step}",
              f"HEVC={summary['hevc_psnr_db']:.4f}",
              f"STFF={summary['stff_psnr_db']:.4f}",
              f"FARR-none={summary['farr_psnr_db']:.4f}",
              f"delta={summary['delta_farr_minus_stff_db']:+.5f} dB",
              f"better/worse/tied={summary['better_frames']}/{summary['worse_frames']}/{summary['tied_frames']}",
              f"peak VRAM={summary['peak_vram_mib']:.0f} MiB")
    for name, contents in (("fullframes_samples.csv", all_rows),
                           ("fullframes_summary.csv", all_summaries)):
        with (outdir / name).open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(contents[0].keys()))
            writer.writeheader()
            writer.writerows(contents)
    print("Saved:", outdir / "fullframes_summary.csv")
    print("NOTE: 3-frame context, sampled full-size frames; not STFF long-clip/full-video benchmark.")


def main():
    ap = argparse.ArgumentParser(description="A1 STFF + CNN correction WITHOUT Laplacian")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--clip", type=int, default=3)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-samples", type=int, default=32)
    ap.add_argument("--fullframe-samples", type=int, default=32,
                    help="Evaluate this many sampled full frames after training; 0 to skip")
    ap.add_argument("--output-root", default="exp")
    args = ap.parse_args()
    check_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; full STFF requires CUDA operators")
    root = Path(args.data_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_pairs, val_pair = get_pairs(root, args.clip, args.crop)
    train_ds = TrainClips(train_pairs, args.steps, args.clip, args.crop, args.seed)
    val_ds = ValidationClips(val_pair, args.clip, args.crop, args.val_samples)
    train_loader = DataLoader(train_ds, batch_size=1, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0, pin_memory=True)
    print("CUDA:", torch.cuda.get_device_name(0))
    print("A1: STFF frozen + CNN correction; ZERO edge-map, same 38849 parameters")
    print("Train:", [p.filename for p in train_pairs])
    print("Validation:", val_pair.filename)
    print(f"steps={args.steps}, clip={args.clip}, crop={args.crop}, seed={args.seed}")
    model = build_model(checkpoint, device)
    optimizer = torch.optim.Adam(model.correction.parameters(), lr=args.lr)

    run = Path(args.output_root).resolve() / ("farr_noedge_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.json").write_text(json.dumps({
        "ablation": "A1_no_Laplacian_zero_edge_map", "checkpoint": str(checkpoint),
        "data_root": str(root), "train": [p.filename for p in train_pairs],
        "validation": val_pair.filename, **vars(args),
        "warning": "Pilot 3-frame YUV training; not a full sequence benchmark",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Output directory:", run, flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    with (run / "metrics.csv").open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "train_charbonnier", "hevc_psnr",
                            "stff_psnr", "farr_psnr", "delta_farr_vs_stff_db", "peak_vram_mib"])
        writer.writeheader()
        for step, (low, gt) in enumerate(train_loader, start=1):
            model.train()
            low, gt = low.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(low)[:, args.clip // 2]
            loss = charbonnier(pred, gt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()
            optimizer.step()
            row = {"step": step, "train_charbonnier": f"{loss.item():.8f}",
                   "peak_vram_mib": f"{torch.cuda.max_memory_allocated(device)/2**20:.1f}"}
            if step == 1 or step % 5 == 0:
                print(f"step={step:04d} train_loss={loss.item():.6f} peak_vram={row['peak_vram_mib']} MiB", flush=True)
            if step % args.val_every == 0 or step == args.steps:
                scores = evaluate(model, val_loader, device, args.clip)
                row.update({k: f"{v:.5f}" for k, v in scores.items()})
                print("  VALIDATION:",
                      f"HEVC={scores['hevc_psnr']:.4f}",
                      f"STFF={scores['stff_psnr']:.4f}",
                      f"FARR-none={scores['farr_psnr']:.4f}",
                      f"delta={scores['delta_farr_vs_stff_db']:+.5f} dB", flush=True)
                path = run / f"correction_step_{step:04d}.pth"
                model.save_correction(str(path), step=step)
                print("  Saved:", path, flush=True)
            writer.writerow(row)
            fh.flush()

    print("TRAIN COMPLETE. Results:", run, flush=True)
    if args.fullframe_samples:
        eval_steps = [args.steps]
        if args.steps > 250 and 250 % args.val_every == 0:
            eval_steps.insert(0, 250)
        run_fullframe_validation(model, root, run, args.fullframe_samples, device, eval_steps)


if __name__ == "__main__":
    main()
