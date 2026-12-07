"""Audit FARR checkpoints using the same held-out YUV crops (no training).

Place in STFF-main/farc/audit_checkpoints.py and run from the inner
STFF-main repository with: python -m farc.audit_checkpoints ...
The original STFF checkpoint and FARR checkpoints are read only.
"""

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .residual import ResidualSTFF
from .train_yuv_pilot import YuvPair, ValidationClips, psnr_from_mse


def check_same_device(model, device):
    if next(model.base.parameters()).device != device:
        raise RuntimeError("Base model is not on evaluation device")


@torch.no_grad()
def audit_once(model, loader, device, clip):
    model.eval()
    mid = clip // 2
    acc = {"hevc": 0.0, "stff": 0.0, "farr": 0.0}
    n_pix = 0
    better = 0
    worse = 0
    unchanged = 0
    n_crop = 0
    correction_sum = 0.0
    correction_max = 0.0
    captured = {}

    def baseline_hook(module, inputs, output):
        captured["base"] = output.detach()

    handle = model.base.register_forward_hook(baseline_hook)
    try:
        for low, gt in loader:
            low = low.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            captured.clear()
            farr_clip = model(low)
            base_clip = captured.get("base")
            if base_clip is None:
                raise RuntimeError("Failed to capture same-forward STFF baseline")
            if farr_clip.shape != base_clip.shape:
                raise RuntimeError("STFF and FARR shapes do not match")
            hevc = low[:, mid:mid + 1].clamp(0.0, 1.0)
            stff = base_clip[:, mid].clamp(0.0, 1.0)
            farr = farr_clip[:, mid].clamp(0.0, 1.0)
            for name, pred in (("hevc", hevc), ("stff", stff), ("farr", farr)):
                acc[name] += (pred - gt).square().sum().item()
            n_pix += gt.numel()
            n_crop += 1
            mse_stff = (stff - gt).square().mean().item()
            mse_farr = (farr - gt).square().mean().item()
            tolerance = 1e-12
            if mse_farr < mse_stff - tolerance:
                better += 1
            elif mse_farr > mse_stff + tolerance:
                worse += 1
            else:
                unchanged += 1
            delta = (farr_clip[:, mid] - base_clip[:, mid]).abs()
            correction_sum += delta.sum().item()
            correction_max = max(correction_max, delta.max().item())
    finally:
        handle.remove()
    if n_pix == 0:
        raise RuntimeError("No validation crops evaluated")
    result = {name + "_psnr": psnr_from_mse(value / n_pix) for name, value in acc.items()}
    result.update({
        "delta_db": result["farr_psnr"] - result["stff_psnr"],
        "better_crops": better,
        "worse_crops": worse,
        "unchanged_crops": unchanged,
        "total_crops": n_crop,
        "correction_mean_abs": correction_sum / n_pix,
        "correction_max_abs": correction_max,
    })
    return result


def main():
    ap = argparse.ArgumentParser(description="Re-evaluate STFF/FARR checkpoints without training")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint", required=True, help="Original STFF QP37 pretrained checkpoint")
    ap.add_argument("--run-dir", required=True, help="Directory containing correction_step_*.pth")
    ap.add_argument("--steps", default="0,200,250,300", help="Comma-separated steps; 0 means untouched initial FARR")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--clip", type=int, default=3)
    ap.add_argument("--crop", type=int, default=64)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this STFF test")
    if args.samples < 1 or args.repeats < 1 or args.clip < 3 or args.clip % 2 != 1:
        ap.error("samples/repeats must be positive; clip must be odd and >=3")
    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    if not steps or len(steps) != len(set(steps)) or any(s < 0 for s in steps):
        ap.error("steps must be a nonempty set of nonnegative integers")
    root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    ckpt = Path(args.checkpoint).expanduser().resolve()
    if not run_dir.is_dir() or not ckpt.is_file():
        raise FileNotFoundError("Invalid --run-dir or --checkpoint")
    for step in steps:
        if step and not (run_dir / f"correction_step_{step:04d}.pth").is_file():
            raise FileNotFoundError(run_dir / f"correction_step_{step:04d}.pth")

    paris = YuvPair(root, "validation", "paris_352x288_1065.yuv")
    if args.crop > min(paris.width, paris.height):
        ap.error("crop is bigger than the validation video")
    dataset = ValidationClips(paris, args.clip, args.crop, args.samples)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    device = torch.device("cuda:0")
    model = ResidualSTFF()
    model.load_base_checkpoint(str(ckpt))
    model.to(device).eval()
    check_same_device(model, device)
    untouched = {k: v.detach().clone() for k, v in model.correction.state_dict().items()}
    rows = []
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Validation: paris | {args.samples} same crops | {args.repeats} repeats | clip={args.clip}")
    print("All comparisons are same-forward (STFF and FARR evaluated together).", flush=True)

    for step in steps:
        label = "zero_init" if step == 0 else f"step_{step:04d}"
        if step == 0:
            model.correction.load_state_dict(untouched, strict=True)
        else:
            model.load_correction(str(run_dir / f"correction_step_{step:04d}.pth"))
        model.eval()
        for repeat in range(1, args.repeats + 1):
            result = audit_once(model, loader, device, args.clip)
            row = {"checkpoint": label, "repeat": repeat, **result}
            rows.append(row)
            print(f"{label} repeat={repeat}: STFF={result['stff_psnr']:.5f} "
                  f"FARR={result['farr_psnr']:.5f} delta={result['delta_db']:+.5f} dB "
                  f"better/worse={result['better_crops']}/{result['worse_crops']} "
                  f"|delta_R|mean={result['correction_mean_abs']:.7f}", flush=True)

    output = run_dir / ("checkpoint_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nAUDIT COMPLETE. CSV:", output)
    groups = defaultdict(list)
    for row in rows:
        groups[row["checkpoint"]].append(row["delta_db"])
    for key, values in groups.items():
        print(f"{key}: mean delta={sum(values)/len(values):+.5f} dB; "
              f"range=[{min(values):+.5f}, {max(values):+.5f}] dB")
    print("Note: crop results do not establish full-video improvement.")


if __name__ == "__main__":
    main()
