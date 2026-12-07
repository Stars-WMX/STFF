"""P2: halo-aware training for existing PostSTFFCNN; same weights/checkpoint format.
Uses original P1 training loop with only the sampling/loss changes, a finite-loss
check and an output overwrite guard. MOC3 evaluator is unchanged.
"""
from __future__ import annotations
import csv, json, shutil, sys, time
import numpy as np
import torch
from torch.nn import functional as F
import run as starter
from run import seed_everything, make_model, parameter_count, check_disjoint, save_checkpoint
from data import BalancedCrops, read_manifest, pair
from run_moc3 import evaluate

MATCHED_CONTROL = False

class ContextCrops(BalancedCrops):
    def __init__(self, rows, crop, seed=42, halo=3):
        super().__init__(rows, crop, seed)
        self.halo = halo

    def draw(self):
        # Same video/frame draws and origin RNG bounds as P1. Clamp only when
        # the original ROI falls within 3px of the real image boundary.
        video = self.rng.choice(self.videos)
        row = self.rng.choice(self.group[video])
        x, y = pair(row)
        h, w = x.shape
        c, k = self.crop, self.halo
        margin = 3  # same ROI positions for P2 and optional matched control
        if min(h,w) < c + 2*margin:
            raise ValueError(f'{video}/{row["frame"]}: need at least {c+2*margin}px per side')
        top = min(max(self.rng.randrange(h-c+1), margin), h-c-margin)
        left = min(max(self.rng.randrange(w-c+1), margin), w-c-margin)
        a = np.ascontiguousarray(x[top-k:top+c+k, left-k:left+c+k])
        b = np.ascontiguousarray(y[top:top+c, left:left+c])
        return torch.from_numpy(a).unsqueeze(0), torch.from_numpy(b).unsqueeze(0)


def context_loss(pred, target):
    dh = pred.shape[-2] - target.shape[-2]
    dw = pred.shape[-1] - target.shape[-1]
    if dh != dw or dh not in (0,6):
        raise ValueError(f'Unexpected prediction/target sizes: {pred.shape}, {target.shape}')
    k = dh//2
    roi = pred[...,k:-k,k:-k] if k else pred
    if roi.shape != target.shape:
        raise ValueError('ROI mismatch')
    return F.mse_loss(roi,target)


def smoke(args):
    original_smoke(args)
    seed_everything(42)
    device = torch.device(args.device)
    model = make_model(device)
    with torch.no_grad():
        # Make correction nonzero so this tests context, not just identity.
        model.out.weight.normal_(0,0.03)
        model.out.bias.fill_(0.01)
        x = torch.rand(1,1,90,94,device=device)
        full = model(x)[...,11:75,13:77]
        patch = model(x[...,8:78,10:80])[...,3:-3,3:-3]
        torch.testing.assert_close(full,patch,rtol=1e-5,atol=1e-6)
    model.zero_grad(set_to_none=True)
    loss = context_loss(model(x[...,8:78,10:80]),x[...,11:75,13:77])
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('P2 HALO PASS: nonzero residual full-frame vs interior ROI; gradient finite')

def cmd_train(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    if (args.out / 'training_log.csv').exists():
        raise FileExistsError(f'Use a new --out directory; existing experiment: {args.out}')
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
    dataset = ContextCrops(train, crop=args.crop, seed=args.seed, halo=0 if MATCHED_CONTROL else model.halo)
    print(f'Context: input={args.crop + 2*dataset.halo}, supervised={args.crop}, halo={dataset.halo}')
    fixed = None
    if args.mode == 'overfit':
        fixed = [dataset.draw() for _ in range(args.fixed_crops)]
        x_fixed = torch.stack([a for a,_ in fixed]).to(device)
        y_fixed = torch.stack([b for _,b in fixed]).to(device)
        with torch.no_grad():
            print('Initial fixed-crop MSE:', context_loss(model(x_fixed), y_fixed).item())
    settings = {'variant': 'P2-matched-control' if MATCHED_CONTROL else 'P2-halo',
                'halo_train': dataset.halo, 'input_crop': args.crop+2*dataset.halo,
                'crop_sampling': 'P1 origin RNG; clamp central ROI inside 3px frame boundary',
                'steps': args.steps, 'batch': args.batch, 'crop': args.crop,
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
                loss = context_loss(pred, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss at step {step}')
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
                final_mse = context_loss(model(x_fixed), y_fixed).item()
            print('Final fixed-crop MSE:', final_mse)
    print('Saved checkpoints, config and CSVs under', args.out)
    if val:
        print('Best VAL checkpoint:', (args.out/'best_step.txt').read_text().strip())


original_smoke = starter.cmd_smoke
if __name__ == '__main__':
    if '--matched-control' in sys.argv:
        sys.argv.remove('--matched-control')
        MATCHED_CONTROL = True
    starter.cmd_train = cmd_train
    starter.cmd_smoke = smoke
    starter.evaluate = evaluate
    if len(sys.argv)>1 and sys.argv[1] in ('train','evaluate') and '--clip' not in sys.argv:
        sys.argv.append('--clip')
    starter.main()
