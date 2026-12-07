"""Evaluate STFF and FARR on complete Y frames from held-out Paris YUV.

Run from the *inner* STFF-main repository after placing this script at
farc/eval_fullframes.py. No training, checkpoint writes, or data conversion.

This uses 3-frame input windows and evaluates only their centre frame.
It is a *sampled full-frame* validation, not an entire-video benchmark.
"""

import argparse
import csv
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .residual import ResidualSTFF

FILE = "paris_352x288_1065.yuv"
META = re.compile(r"^.+_(\d+)x(\d+)_(\d+)\.yuv$", re.IGNORECASE)


def make_reader(path: Path, metadata_name=None):
    match = META.match(metadata_name or path.name)
    if not match:
        raise ValueError(f"Filename does not contain width, height and frames: {path.name}")
    width, height, frames = map(int, match.groups())
    if width % 2 or height % 2:
        raise ValueError("Expected even dimensions for 8-bit planar YUV420")
    frame_bytes = width * height * 3 // 2
    expected = frame_bytes * frames
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"Size mismatch for {path}: actual {actual}, expected {expected}")
    mem = np.memmap(path, dtype=np.uint8, mode="r", shape=(frames, frame_bytes))
    return mem, width, height, frames


def luma(mem, index, width, height):
    # The Y plane is the first H*W bytes of every YUV420 frame.
    return np.array(mem[index, :width * height].reshape(height, width), dtype=np.float32, copy=True) / 255.0


def pooled_psnr(sum_squared_error: float, total_pixels: int):
    if total_pixels <= 0:
        raise ValueError("No pixels evaluated")
    mse = sum_squared_error / total_pixels
    return -10.0 * math.log10(max(mse, 1e-15))


@torch.inference_mode()
def evaluate_one(model, indexes, gt_mem, lq_mem, w, h, device, label):
    model.eval()
    accumulated = {"hevc": 0.0, "stff": 0.0, "farr": 0.0}
    rows = []
    better = worse = tied = 0
    captured = {}
    n_pixels = 0
    delta_abs_sum = 0.0
    delta_abs_max = 0.0
    max_vram = 0.0

    def capture_baseline(module, args, output):
        captured["base"] = output.detach()

    hook = model.base.register_forward_hook(capture_baseline)
    try:
        for pos, idx in enumerate(indexes, 1):
            low_numpy = np.stack([luma(lq_mem, int(t), w, h) for t in (idx-1, idx, idx+1)], axis=0)
            gt_numpy = luma(gt_mem, idx, w, h)
            low = torch.from_numpy(low_numpy).unsqueeze(0).to(device)
            gt = torch.from_numpy(gt_numpy).unsqueeze(0).unsqueeze(0).to(device)
            captured.clear()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                farr_seq = model(low)
                base_seq = captured.get("base")
                if base_seq is None:
                    raise RuntimeError("Failed to capture same-forward STFF result")
                if farr_seq.shape != (1, 3, 1, h, w) or base_seq.shape != farr_seq.shape:
                    raise RuntimeError(f"Unexpected output shapes: {tuple(base_seq.shape)} {tuple(farr_seq.shape)}")
                hevc = low[:, 1:2, :, :].clamp(0, 1)
                stff_raw = base_seq[:, 1]
                farr_raw = farr_seq[:, 1]
                stff = stff_raw.clamp(0, 1)
                farr = farr_raw.clamp(0, 1)
                err = {"hevc": (hevc - gt).square().sum().item(),
                       "stff": (stff - gt).square().sum().item(),
                       "farr": (farr - gt).square().sum().item()}
                for k in accumulated:
                    accumulated[k] += err[k]
                n_pixels += gt.numel()
                raw_delta = (farr_raw - stff_raw).abs()
                delta_abs_sum += raw_delta.sum().item()
                delta_abs_max = max(delta_abs_max, raw_delta.max().item())
                eps = 1e-9
                if err["farr"] < err["stff"] - eps:
                    better += 1
                elif err["farr"] > err["stff"] + eps:
                    worse += 1
                else:
                    tied += 1
                n_pixel_frame = gt.numel()
                psnr_s = pooled_psnr(err["stff"], n_pixel_frame)
                psnr_f = pooled_psnr(err["farr"], n_pixel_frame)
                rows.append({"checkpoint": label, "frame_index_0_based": idx,
                             "hevc_psnr_db": pooled_psnr(err["hevc"], n_pixel_frame),
                             "stff_psnr_db": psnr_s, "farr_psnr_db": psnr_f,
                             "delta_farr_minus_stff_db": psnr_f - psnr_s,
                             "mean_abs_correction": raw_delta.mean().item(),
                             "max_abs_correction": raw_delta.max().item()})
                if device.type == "cuda":
                    max_vram = max(max_vram, torch.cuda.max_memory_allocated(device) / 2**20)
                print(f"  {label} frame={idx:4d} ({pos}/{len(indexes)}) "
                      f"STFF={psnr_s:.4f} FARR={psnr_f:.4f} delta={psnr_f-psnr_s:+.5f} dB", flush=True)
            except torch.cuda.OutOfMemoryError as e:
                raise RuntimeError("CUDA OOM on a complete frame. Stop; do not assume crop-level results "
                                   "are full-frame results. Try fewer full frames or an explicit tiled evaluation "
                                   "with spatial overlap/halo, which must be validated separately.") from e
            finally:
                del low, gt
    finally:
        hook.remove()

    psnr = {k: pooled_psnr(v, n_pixels) for k, v in accumulated.items()}
    summary = {"checkpoint": label, "frames_evaluated": len(indexes),
               "hevc_psnr_db": psnr["hevc"], "stff_psnr_db": psnr["stff"],
               "farr_psnr_db": psnr["farr"], "delta_farr_minus_stff_db": psnr["farr"] - psnr["stff"],
               "better_frames": better, "worse_frames": worse, "tied_frames": tied,
               "mean_abs_correction": delta_abs_sum / n_pixels,
               "max_abs_correction": delta_abs_max, "peak_vram_mib": max_vram}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Same-forward, sampled full-frame STFF/FARR evaluation")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--steps", default="0,250,300", help="Comma separated; 0 is zero-initialized FARR")
    parser.add_argument("--samples", type=int, default=4, help="Number of evenly-spaced complete frames")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if args.samples < 1 or args.samples > 1063:
        parser.error("samples must be between 1 and 1063")
    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    if not steps or len(steps) != len(set(steps)) or any(s < 0 for s in steps):
        parser.error("steps must be distinct nonnegative integers")
    if not torch.cuda.is_available():
        raise RuntimeError("This STFF setup requires CUDA")
    device = torch.device("cuda:0")
    data_root = Path(args.data_root)
    run_dir = Path(args.run_dir)
    outdir = Path(args.output_dir) if args.output_dir else run_dir
    if not outdir.is_dir():
        raise FileNotFoundError(outdir)
    gt_mem, w1, h1, f1 = make_reader(data_root / "validation" / FILE)
    lq_mem, w2, h2, f2 = make_reader(
        data_root / "qp37" / "validation" / "paris_352x288_1065_qp37.yuv",
        metadata_name=FILE
    )
    assert (w1, h1, f1) == (w2, h2, f2)
    indexes = np.linspace(1, f1 - 2, num=args.samples, dtype=int).tolist()
    model = ResidualSTFF()
    model.load_base_checkpoint(str(Path(args.checkpoint)))
    model.to(device).eval()
    initial = {key: value.detach().clone() for key, value in model.correction.state_dict().items()}
    all_rows, all_summaries = [], []
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Held-out validation: {FILE} | {w1}x{h1} | frames {indexes}")
    print("3-frame windows; evaluate centre frame in full spatial resolution, without tiling.")
    for step in steps:
        label = "zero_init" if step == 0 else f"step_{step:04d}"
        if step == 0:
            model.correction.load_state_dict(initial, strict=True)
        else:
            path = run_dir / f"correction_step_{step:04d}.pth"
            if not path.is_file():
                raise FileNotFoundError(path)
            model.load_correction(str(path))
        rows, summary = evaluate_one(model, indexes, gt_mem, lq_mem, w1, h1, device, label)
        all_rows.extend(rows)
        all_summaries.append(summary)
        print(f"== {label}: HEVC={summary['hevc_psnr_db']:.4f} STFF={summary['stff_psnr_db']:.4f} "
              f"FARR={summary['farr_psnr_db']:.4f} delta={summary['delta_farr_minus_stff_db']:+.5f} dB "
              f"improved/worse/tied={summary['better_frames']}/{summary['worse_frames']}/{summary['tied_frames']} "
              f"peak_vram={summary['peak_vram_mib']:.0f} MiB ==", flush=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for filename, values in ((f"fullframes_samples_{stamp}.csv", all_rows),
                             (f"fullframes_summary_{stamp}.csv", all_summaries)):
        p = outdir / filename
        with p.open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(values[0].keys()))
            writer.writeheader()
            writer.writerows(values)
        print("Saved:", p)
    print("NOTE: Only sampled complete frames, not a full sequence evaluation.")
    print("NOTE: This 3-frame-context evaluation is not the original long-clip STFF protocol.")


if __name__ == "__main__":
    main()
