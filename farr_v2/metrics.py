import csv
import math
import time
from pathlib import Path

import numpy as np
import torch

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def psnr(sse, pixels):
    return -10 * math.log10(max(sse / pixels, 1e-16))


def errors(base, delta, gt, gate):
    diff = np.clip(base + gate * delta, 0.0, 1.0).astype(np.float64) - gt
    return diff**2


def oracle(errors_grid, patch):
    """Sum squared errors in each valid patch, including partial border patches."""
    _, h, w = errors_grid.shape
    pooled = np.add.reduceat(errors_grid, np.arange(0, h, patch), axis=1)
    pooled = np.add.reduceat(pooled, np.arange(0, w, patch), axis=2)
    idx = pooled.argmin(axis=0)
    pixel_idx = idx.repeat(patch, 0).repeat(patch, 1)[:h, :w]
    best = np.take_along_axis(errors_grid, pixel_idx[None], axis=0)[0]
    return best, idx


def csv_write(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def evaluate(
    model,
    sequences,
    device,
    count,
    fixed_m,
    folder=None,
    diagnose=False,
    with_ssim=False,
):
    from .data import centers

    if not sequences:
        raise ValueError("Selected split is empty")
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=False)
    model.eval()
    if with_ssim:
        from skimage.metrics import structural_similarity
    frame_rows, summaries, oracle_counts = [], [], []
    for seq in sequences:
        rows = []
        for t in centers(seq.frames, count):
            clip, gt = seq.clip(t)
            x = torch.from_numpy(clip).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            base, delta, gate, feat, y = model.parts(x)
            prediction = base + gate * delta
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - start) * 1000
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda"
                else 0.0
            )
            ref = model.a2_reference(feat, y)
            s, d, g, a2 = (v[0, 0].cpu().numpy() for v in (base, delta, gate, ref))
            scores = {
                "STFF": errors(s, a2, gt, 0.0),
                "A2": errors(s, a2, gt, 1.0),
                "fixed": errors(s, a2, gt, fixed_m),
                "model": errors(s, d, gt, g),
            }
            if diagnose:
                grid_errors = np.stack([errors(s, a2, gt, m) for m in GRID])
                best, idx = oracle(grid_errors, 32)
                scores.update({f"grid_{m:g}": err for m, err in zip(GRID, grid_errors)})
                scores["oracle32"] = best
                oracle_counts.extend(
                    {
                        "sequence": seq.name,
                        "frame": t,
                        "m": m,
                        "patches": int((idx == i).sum()),
                    }
                    for i, m in enumerate(GRID)
                )
                if folder is not None and t in (446, 891):
                    np.savez_compressed(
                        folder / f"{seq.name}_{t}.npz",
                        gate_oracle=np.take(GRID, idx),
                        mse_delta=scores["A2"] - scores["STFF"],
                        correction=a2,
                    )
            if folder is not None and not diagnose and t in (446, 891):
                np.savez_compressed(
                    folder / f"{seq.name}_{t}.npz",
                    gate=g,
                    correction=d,
                    mse_delta=scores["model"] - scores["STFF"],
                )
            images = {}
            if with_ssim:
                images = {
                    "STFF": s,
                    "A2": s + a2,
                    "fixed": s + fixed_m * a2,
                    "model": prediction[0, 0].cpu().numpy(),
                }
            gate_mean, gate_std = float(g.mean()), float(g.std())
            for method, err in scores.items():
                sse = float(err.sum())
                if not np.isfinite(sse):
                    raise FloatingPointError(
                        f"{seq.name}, frame {t}, {method}: nonfinite SSE"
                    )
                rows.append(
                    {
                        "sequence": seq.name,
                        "frame": t,
                        "method": method,
                        "sse": sse,
                        "pixels": gt.size,
                        "psnr_y": psnr(sse, gt.size),
                        "gate_mean": gate_mean,
                        "gate_std": gate_std,
                        "model_ms": elapsed_ms,
                        "model_peak_mib": peak_mib,
                    }
                )
                if with_ssim:
                    rows[-1]["ssim_y"] = structural_similarity(
                        gt,
                        images[method].clip(0.0, 1.0),
                        data_range=1.0,
                        gaussian_weights=True,
                        sigma=1.5,
                        use_sample_covariance=False,
                    )
        frame_rows.extend(rows)
        base_scores = {r["frame"]: r["psnr_y"] for r in rows if r["method"] == "STFF"}
        base_psnr = None
        for method in dict.fromkeys(r["method"] for r in rows):
            group = [r for r in rows if r["method"] == method]
            score = psnr(sum(r["sse"] for r in group), sum(r["pixels"] for r in group))
            if method == "STFF":
                base_psnr = score
            diffs = [r["psnr_y"] - base_scores[r["frame"]] for r in group]
            summaries.append(
                {
                    "sequence": seq.name,
                    "method": method,
                    "psnr_y": score,
                    "delta_stff_db": score - base_psnr,
                    "mean_frame_psnr": np.mean([r["psnr_y"] for r in group]),
                    "better": sum(v > 1e-8 for v in diffs),
                    "worse": sum(v < -1e-8 for v in diffs),
                    "frames": len(group),
                }
            )
            if method == "model":
                summaries[-1].update(
                    model_ms_mean=np.mean([r["model_ms"] for r in group]),
                    model_peak_mib=max(r["model_peak_mib"] for r in group),
                )
            else:
                summaries[-1].update(model_ms_mean="", model_peak_mib="")
            if with_ssim:
                summaries[-1]["mean_ssim_y"] = np.mean([r["ssim_y"] for r in group])
    if folder is not None:
        csv_write(folder / "frames.csv", frame_rows)
        csv_write(folder / "summary.csv", summaries)
        if oracle_counts:
            csv_write(folder / "oracle_patch_counts.csv", oracle_counts)
    return summaries
