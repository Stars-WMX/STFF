"""Diagnostic: does the trained Laplacian FARR branch actually use the edge map?

Place in STFF-main/farc/diagnose_edge_usage.py and run from STFF repo root:
    python -m farc.diagnose_edge_usage --data-root ... --checkpoint ... --run-dir ...

No retraining and no checkpoint modification. Evaluates the same STFF features
and SAME frozen FARR weights twice per sampled frame: with real Laplacian and
with a zero edge channel. This is an inference-time intervention, NOT an
ablation trained independently without the edge channel.
"""

import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .residual import ResidualSTFF
from .eval_fullframes import FILE, make_reader, luma, pooled_psnr


def _build_reader(root):
    gt, w, h, n = make_reader(root / 'validation' / FILE)
    lq, w2, h2, n2 = make_reader(
        root / 'qp37' / 'validation' / 'paris_352x288_1065_qp37.yuv',
        metadata_name=FILE,
    )
    if (w, h, n) != (w2, h2, n2):
        raise ValueError('GT and LQ dimensions/frame counts differ')
    return gt, lq, w, h, n


@torch.inference_mode()
def run(model, gt_mem, lq_mem, w, h, indexes, device):
    model.eval()
    feats = []

    def capture_qenet_input(_module, args):
        feats.append(args[0].detach())

    hook = model.base.qenet.register_forward_pre_hook(capture_qenet_input)
    totals = {'stff': 0.0, 'lap': 0.0, 'zero': 0.0}
    sum_edge_effect = 0.0
    sum_corr_lap = 0.0
    sum_corr_zero = 0.0
    max_edge_effect = 0.0
    total_pixels = 0
    rows = []
    try:
        for pos, idx in enumerate(indexes, 1):
            low_numpy = np.stack(
                [luma(lq_mem, int(k), w, h) for k in (idx - 1, idx, idx + 1)],
                axis=0,
            )
            gt_numpy = luma(gt_mem, int(idx), w, h)
            low = torch.from_numpy(low_numpy).unsqueeze(0).to(device)
            target = torch.from_numpy(gt_numpy).unsqueeze(0).unsqueeze(0).to(device)
            feats.clear()
            baseline = model.base(low)
            if len(feats) != 3:
                raise RuntimeError(f'Expected 3 qenet features, got {len(feats)}')
            feat = feats[1]
            y = low[:, 1:2]
            correction_lap = model.correction(feat, y)
            correction_zero = model.correction.layers(
                torch.cat([feat, torch.zeros_like(y)], dim=1)
            )
            base_y = baseline[:, 1]
            reconstructed = {
                'stff': base_y.clamp(0, 1),
                'lap': (base_y + correction_lap).clamp(0, 1),
                'zero': (base_y + correction_zero).clamp(0, 1),
            }
            errs = {name: (pred - target).square().sum().item()
                    for name, pred in reconstructed.items()}
            for name in totals:
                totals[name] += errs[name]
            pixel_count = target.numel()
            total_pixels += pixel_count
            edge_effect = (correction_lap - correction_zero).abs()
            sum_edge_effect += edge_effect.sum().item()
            sum_corr_lap += correction_lap.abs().sum().item()
            sum_corr_zero += correction_zero.abs().sum().item()
            max_edge_effect = max(max_edge_effect, edge_effect.max().item())
            psnr = {name: pooled_psnr(errs[name], pixel_count) for name in errs}
            row = {
                'frame_index_0_based': idx,
                'stff_psnr_db': psnr['stff'],
                'farr_laplacian_psnr_db': psnr['lap'],
                'same_weights_zero_edge_psnr_db': psnr['zero'],
                'lap_minus_zero_edge_psnr_db': psnr['lap'] - psnr['zero'],
                'mean_abs_edge_effect': edge_effect.mean().item(),
                'max_abs_edge_effect': edge_effect.max().item(),
                'mean_abs_lap_correction': correction_lap.abs().mean().item(),
                'mean_abs_zero_correction': correction_zero.abs().mean().item(),
            }
            rows.append(row)
            print(
                f'[{pos}/{len(indexes)}] frame={idx:4d} '
                f'Lap={psnr["lap"]:.5f} NoEdge(same weights)={psnr["zero"]:.5f} '
                f'delta={row["lap_minus_zero_edge_psnr_db"]:+.6f} dB '
                f'|corr_diff|={row["mean_abs_edge_effect"]:.8f}',
                flush=True,
            )
    finally:
        hook.remove()

    combined = {k: pooled_psnr(v, total_pixels) for k, v in totals.items()}
    conv1 = model.correction.layers[0].weight.detach()
    edge_weights = conv1[:, -1].abs()
    feature_weights = conv1[:, :-1].abs()
    summary = {
        'frames': len(indexes),
        'stff_psnr_db': combined['stff'],
        'farr_laplacian_psnr_db': combined['lap'],
        'same_weights_zero_edge_psnr_db': combined['zero'],
        'lap_vs_stff_db': combined['lap'] - combined['stff'],
        'zero_edge_vs_stff_db': combined['zero'] - combined['stff'],
        'lap_minus_zero_edge_db': combined['lap'] - combined['zero'],
        'mean_abs_edge_effect': sum_edge_effect / total_pixels,
        'max_abs_edge_effect': max_edge_effect,
        'mean_abs_laplacian_correction': sum_corr_lap / total_pixels,
        'mean_abs_zero_edge_correction': sum_corr_zero / total_pixels,
        'first_conv_edge_weight_abs_mean': edge_weights.mean().item(),
        'first_conv_feature_weight_abs_mean': feature_weights.mean().item(),
    }
    return rows, summary


def save_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description='Diagnose trained FARR dependence on Laplacian edge input')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--checkpoint', required=True, help='Original STFF checkpoint')
    ap.add_argument('--run-dir', required=True, help='FARR Laplacian run directory')
    ap.add_argument('--step', type=int, default=250)
    ap.add_argument('--samples', type=int, default=32)
    args = ap.parse_args()
    if args.samples < 2 or args.samples > 1063:
        ap.error('--samples must be 2..1063')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; STFF operators need CUDA')
    root = Path(args.data_root)
    run_dir = Path(args.run_dir)
    correction_ckpt = run_dir / f'correction_step_{args.step:04d}.pth'
    if not correction_ckpt.is_file():
        raise FileNotFoundError(correction_ckpt)
    gt, lq, w, h, frames = _build_reader(root)
    device = torch.device('cuda:0')
    model = ResidualSTFF()
    model.load_base_checkpoint(str(args.checkpoint))
    model.load_correction(str(correction_ckpt))
    model = model.to(device).eval()
    if next(model.base.parameters()).device != device:
        raise RuntimeError('STFF not on the selected GPU')
    indexes = np.linspace(1, frames - 2, args.samples, dtype=int).tolist()
    rows, summary = run(model, gt, lq, w, h, indexes, device)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    frame_out = run_dir / f'edge_usage_frames_step{args.step}_{stamp}.csv'
    summary_out = run_dir / f'edge_usage_summary_step{args.step}_{stamp}.csv'
    save_csv(frame_out, rows)
    save_csv(summary_out, [summary])
    print('\n===== EDGE-USAGE DIAGNOSTIC =====')
    for key, value in summary.items():
        print(f'{key}: {value}')
    print('Saved:', frame_out)
    print('Saved:', summary_out)
    print('NOTE: Zero-edge is a counterfactual with the SAME trained Laplacian weights.')
    print('NOTE: This is not an independent no-edge retraining or an independent test set.')


if __name__ == '__main__':
    main()
