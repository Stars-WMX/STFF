"""Post-STFF CNN proof-of-concept training and pixel-accurate Y evaluation."""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import BalancedCrops, pair, read_manifest
from model import PostSTFFCNN, parameter_count


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def psnr(x: np.ndarray, gt: np.ndarray, shave: int = 0) -> float:
    if shave:
        x = x[shave:-shave, shave:-shave]
        gt = gt[shave:-shave, shave:-shave]
    if x.size == 0 or x.shape != gt.shape:
        raise ValueError(f'Empty or unmatched metric crop: {x.shape}, {gt.shape}')
    mse = np.mean((x.astype(np.float64)-gt.astype(np.float64))**2)
    return float('inf') if mse == 0 else -10.0 * math.log10(mse)


def tiled_forward(model, img: np.ndarray, device, tile: int = 256):
    """Exact 3px-halo tiling; matches whole-frame conv except float kernel rounding."""
    h, w = img.shape
    img_cpu = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    if tile <= 0:
        output = model(img_cpu.to(device)).cpu()
        return output.numpy()[0,0]
    output = torch.empty_like(img_cpu)
    halo = model.halo
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            bottom, right = min(top+tile, h), min(left+tile, w)
            yt, yb = max(0, top-halo), min(h, bottom+halo)
            xl, xr = max(0, left-halo), min(w, right+halo)
            patch = img_cpu[:, :, yt:yb, xl:xr].to(device)
            pred = model(patch).detach().cpu()
            output[:, :, top:bottom, left:right] = pred[:, :,
                top-yt:bottom-yt, left-xl:right-xl]
    return output.numpy()[0,0]


def evaluate(rows: list[dict], model, device, tile=256, shave=0, clip=False,
             output_csv: Path | None = None, verbose=True) -> dict:
    if model is not None:
        model.eval()
    per_frame = []
    for idx, row in enumerate(rows):
        s, gt = pair(row)
        t0 = time.perf_counter()
        if model is None:
            pred = s
        else:
            with torch.inference_mode():
                pred = tiled_forward(model, s, device, tile=tile)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        if clip:
            pred = np.clip(pred, 0, 1)
        bp, ep = psnr(s, gt, shave=shave), psnr(pred, gt, shave=shave)
        per_frame.append({'video': row['video'], 'frame': row['frame'],
                          'psnr_baseline': bp, 'psnr_cnn': ep,
                          'delta_db': ep - bp, 'cnn_ms_frame': ms if model else 0.0})
    by_video = defaultdict(list)
    for item in per_frame:
        by_video[item['video']].append(item)
    summary = {}
    for video, items in sorted(by_video.items()):
        mean = lambda key: float(np.mean([r[key] for r in items]))
        summary[video] = {'n_frames': len(items),
                          'baseline_psnr_y': mean('psnr_baseline'),
                          'cnn_psnr_y': mean('psnr_cnn'),
                          'delta_psnr_y': mean('delta_db'),
                          'positive_frames': sum(r['delta_db'] > 0 for r in items),
                          'mean_cnn_ms_frame': mean('cnn_ms_frame')}
    summary['_all_frames'] = {
        'n_frames': len(per_frame),
        'baseline_psnr_y': float(np.mean([r['psnr_baseline'] for r in per_frame])),
        'cnn_psnr_y': float(np.mean([r['psnr_cnn'] for r in per_frame])),
        'delta_psnr_y': float(np.mean([r['delta_db'] for r in per_frame])),
        'positive_frames': sum(r['delta_db'] > 0 for r in per_frame),
    }
    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open('w', encoding='utf-8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_frame[0].keys()))
            w.writeheader()
            w.writerows(per_frame)
        with output_csv.with_suffix('.json').open('w', encoding='utf-8') as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
    if verbose:
        print('video | frames | baseline PSNR-Y | post-CNN PSNR-Y | delta (dB) | gain frames')
        for name, item in summary.items():
            print(f'{name:20s} {item["n_frames"]:5d} {item["baseline_psnr_y"]:16.8f} '
                  f'{item["cnn_psnr_y"]:16.8f} {item["delta_psnr_y"]:+13.8f} '
                  f'{item["positive_frames"]:5d}')
    return summary


def make_model(device: torch.device):
    model = PostSTFFCNN().to(device)
    assert parameter_count(model) == 1985
    return model


def load_checkpoint(model, file: Path):
    try:
        checkpoint = torch.load(file, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(file, map_location='cpu')  # trusted local checkpoints only
    model.load_state_dict(checkpoint['model'])
    return checkpoint


def save_checkpoint(file, model, step, args, optimizer=None):
    checkpoint = {'model': model.state_dict(), 'step': step,
                  'seed': args.seed, 'params': parameter_count(model)}
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
    torch.save(checkpoint, file)


def check_disjoint(train, val, probe):
    sets = [set((r['video'], r['frame']) for r in rows) if rows else set()
            for rows in (train, val, probe)]
    labels = ['train', 'val', 'probe']
    for i in range(3):
        for j in range(i+1,3):
            overlap = sets[i] & sets[j]
            if overlap:
                raise ValueError(f'Leakage: {labels[i]} and {labels[j]} overlap in {list(overlap)[:3]}')
    train_videos = {r['video'] for r in train}
    for label, rows in [('val', val), ('probe', probe)]:
        both = train_videos & {r['video'] for r in rows}
        if both:
            raise ValueError(f'Leakage: train and {label} share whole videos: {both}')


def cmd_verify(args):
    rows = read_manifest(args.manifest, args.data_root)
    summary = evaluate(rows, None, torch.device('cpu'), shave=args.shave,
                       output_csv=args.out)
    if args.expected is not None:
        if len(summary)-1 != 1:
            raise ValueError('--expected requires manifest containing ONE video')
        item = next(v for k,v in summary.items() if k != '_all_frames')
        difference = item['baseline_psnr_y'] - args.expected
        print(f'Historical baseline={args.expected:.8f}, difference={difference:+.8f} dB')
        if abs(difference) > args.tol:
            raise SystemExit('PARITY FAIL: STOP. Check frame indices, range, rounding, Y extraction, border and metric protocol.')
        print('PARITY PASS within tolerance; still verify exact protocol before claiming tiny gains.')


def cmd_evaluate(args):
    rows = read_manifest(args.manifest, args.data_root)
    device = torch.device(args.device)
    model = None
    if args.checkpoint:
        model = make_model(device)
        cp = load_checkpoint(model, args.checkpoint)
        print(f'Loaded checkpoint step {cp["step"]}; params={parameter_count(model)}')
    evaluate(rows, model, device, tile=args.tile, shave=args.shave,
             clip=args.clip, output_csv=args.out)


def cmd_train(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    train = read_manifest(args.train, args.data_root)
    val = read_manifest(args.val, args.data_root) if args.val else []
    probe = read_manifest(args.probe, args.data_root) if args.probe else []
    check_disjoint(train, val, probe)
    print(f'Train: {len(train)} frames, {len(set(r["video"] for r in train))} videos; '
          f'val={len(val)}, probe={len(probe)}')
    model = make_model(device)
    print('Architecture parameters:', parameter_count(model))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dataset = BalancedCrops(train, crop=args.crop, seed=args.seed)
    fixed = None
    if args.mode == 'overfit':
        fixed = [dataset.draw() for _ in range(args.fixed_crops)]
        x_fixed = torch.stack([a for a,_ in fixed]).to(device)
        y_fixed = torch.stack([b for _,b in fixed]).to(device)
        with torch.no_grad():
            print('Initial fixed-crop MSE:', F.mse_loss(model(x_fixed), y_fixed).item())
    settings = {'steps': args.steps, 'batch': args.batch, 'crop': args.crop,
                'seed': args.seed, 'lr': args.lr, 'mode': args.mode,
                'train': str(args.train), 'val': str(args.val) if args.val else None,
                'probe': str(args.probe) if args.probe else None,
                'validation_selection': 'Paris/val only, not Animals/probe',
                'data_root': str(args.data_root), 'clip_eval': args.clip,
                'shave': args.shave, 'tile': args.tile}
    (args.out / 'config.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    checkpoints = {0, 300, 1000, 3000, args.steps}
    checkpoints = sorted(s for s in checkpoints if 0 <= s <= args.steps)
    log_path = args.out / 'training_log.csv'
    best = -float('inf')
    started = time.perf_counter()
    log_fields = ['step', 'crop_draws', 'train_loss_mse', 'val_psnr_y',
                  'val_delta_db', 'probe_delta_db', 'elapsed_sec']
    with log_path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=log_fields)
        writer.writeheader()
        latest_loss = None
        for step in range(args.steps+1):
            if step > 0:
                model.train()
                if fixed is None:
                    xb, yb = dataset.batch(args.batch)
                    xb, yb = xb.to(device), yb.to(device)
                else:
                    ids = torch.randint(0, args.fixed_crops,
                                        (args.batch,), device=device)
                    xb, yb = x_fixed[ids], y_fixed[ids]
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                latest_loss = float(loss.item())
                if step % args.log_every == 0:
                    print(f'step={step:5d} | MSE={latest_loss:.9f} | crops={step*args.batch}')
            val_psnr, val_delta, probe_delta = None, None, None
            if step in checkpoints:
                ckpt = args.out / f'step_{step:05d}.pt'
                save_checkpoint(ckpt, model, step, args, opt)
                if val:
                    res = evaluate(val, model, device, tile=args.tile, shave=args.shave,
                                   clip=args.clip,
                                   output_csv=args.out / f'val_step_{step:05d}.csv', verbose=False)
                    val_psnr = res['_all_frames']['cnn_psnr_y']
                    val_delta = res['_all_frames']['delta_psnr_y']
                    print(f'CHECKPOINT step={step}: VAL: PSNR-Y={val_psnr:.8f} dB, '
                          f'delta={val_delta:+.8f} dB')
                    # Choose checkpoint by validation (Paris) ONLY.
                    if val_psnr > best:
                        best = val_psnr
                        shutil.copy2(ckpt, args.out / 'best.pt')
                        (args.out/'best_step.txt').write_text(str(step), encoding='utf-8')
                if probe:
                    res = evaluate(probe, model, device, tile=args.tile, shave=args.shave,
                                   clip=args.clip,
                                   output_csv=args.out / f'probe_step_{step:05d}.csv', verbose=False)
                    probe_delta = res['_all_frames']['delta_psnr_y']
                    print(f'CHECKPOINT step={step}: PROBE: delta={probe_delta:+.8f} dB '
                          '(do not use to select checkpoint)')
            if step in checkpoints or (step > 0 and step % args.log_every == 0):
                writer.writerow({'step': step, 'crop_draws': step * args.batch,
                                 'train_loss_mse': latest_loss,
                                 'val_psnr_y': val_psnr, 'val_delta_db': val_delta,
                                 'probe_delta_db': probe_delta,
                                 'elapsed_sec': round(time.perf_counter()-started, 3)})
                fh.flush()
        if fixed is not None:
            model.eval()
            with torch.no_grad():
                final_mse = F.mse_loss(model(x_fixed), y_fixed).item()
            print('Final fixed-crop MSE:', final_mse)
    print('Saved checkpoints, config and CSVs under', args.out)
    if val:
        print('Best VAL checkpoint:', (args.out/'best_step.txt').read_text().strip())


def cmd_smoke(args):
    device = torch.device(args.device)
    seed_everything(42)
    model = make_model(device)
    x = torch.rand((1,1,41,47), device=device) * 0.8 + 0.1
    with torch.no_grad():
        y = model(x)
        assert torch.equal(x, y), 'Step-0 identity FAILED'
        model.out.bias.fill_(0.013)
        ref = model(x).cpu().numpy()[0,0]
        tiles = tiled_forward(model, x.cpu().numpy()[0,0], device, tile=16)
    assert np.allclose(ref, tiles, rtol=1e-6, atol=2e-7), f'Tiling FAILED: {np.abs(ref-tiles).max()}'
    # Synthetic optimization test: a constant missing residual that CNN should learn.
    model = make_model(device)
    z = torch.rand((8,1,16,16), device=device) * 0.7 + 0.1
    target = z + 0.018
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    start = F.mse_loss(model(z), target).item()
    for _ in range(40):
        err = F.mse_loss(model(z), target)
        opt.zero_grad()
        err.backward()
        opt.step()
    end = F.mse_loss(model(z), target).item()
    assert end < start, f'Gradient/optimization FAILED: {start} -> {end}'
    print('SMOKE PASS | params=1985 | identity exact | tiled=whole-image '
          f'| synthetic MSE {start:.8f} -> {end:.8f}')
    print('This smoke test is NOT video quality evidence.')


def main():
    parser = argparse.ArgumentParser(description='Standalone post-STFF CNN experiment')
    sub = parser.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('verify', help='Validate and measure exact baseline from saved Y frames')
    v.add_argument('--manifest', type=Path, required=True)
    v.add_argument('--data-root', type=Path, default=Path('data/qp37'))
    v.add_argument('--out', type=Path)
    v.add_argument('--shave', type=int, default=0)
    v.add_argument('--expected', type=float)
    v.add_argument('--tol', type=float, default=0.0001)
    v.set_defaults(fn=cmd_verify)

    e = sub.add_parser('evaluate', help='Evaluate baseline or post-CNN checkpoint on all listed frames')
    e.add_argument('--manifest', type=Path, required=True)
    e.add_argument('--data-root', type=Path, default=Path('data/qp37'))
    e.add_argument('--checkpoint', type=Path)
    e.add_argument('--out', type=Path, required=True)
    e.add_argument('--tile', type=int, default=256)
    e.add_argument('--shave', type=int, default=0)
    e.add_argument('--clip', action='store_true', help='Clip CNN output to [0,1] for metric; must match old protocol')
    e.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    e.set_defaults(fn=cmd_evaluate)

    t = sub.add_parser('train', help='Train on cached STFF output and RAW frame pairs')
    t.add_argument('--train', type=Path, required=True)
    t.add_argument('--val', type=Path, help='Paris validation 32 frames; checkpoint selection')
    t.add_argument('--probe', type=Path, help='Animals validation 32 frames; reporting only')
    t.add_argument('--data-root', type=Path, default=Path('data/qp37'))
    t.add_argument('--out', type=Path, default=Path('runs/post_stff_cnn_seed42'))
    t.add_argument('--steps', type=int, default=3000)
    t.add_argument('--batch', type=int, default=8)
    t.add_argument('--crop', type=int, default=64)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--log-every', type=int, default=50)
    t.add_argument('--tile', type=int, default=256)
    t.add_argument('--shave', type=int, default=0)
    t.add_argument('--clip', action='store_true')
    t.add_argument('--mode', choices=['random', 'overfit'], default='random')
    t.add_argument('--fixed-crops', type=int, default=16)
    t.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    t.set_defaults(fn=cmd_train)

    s = sub.add_parser('smoke', help='Synthetic identity, halo and gradient sanity tests')
    s.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    s.set_defaults(fn=cmd_smoke)

    args = parser.parse_args()
    if hasattr(args, 'steps') and args.steps <= 0:
        parser.error('--steps must be positive')
    if hasattr(args, 'batch') and args.batch <= 0:
        parser.error('--batch must be positive')
    if hasattr(args, 'shave') and args.shave < 0:
        parser.error('--shave must be nonnegative')
    args.fn(args)


if __name__ == '__main__':
    main()
