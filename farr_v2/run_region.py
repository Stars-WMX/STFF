"""From the STFF repository root: python -m farr_v2.run --help"""

import argparse
import csv
import hashlib
import json
import os
import random
import uuid
from pathlib import Path

import numpy as np
import torch

from .data import make_manifest, read_manifest, sample
from .metrics import GRID, evaluate
from .model import FARRv2
from .region_teacher import region_targets


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--project", type=Path, required=True)
    m.add_argument("--csv", type=Path, default=Path("farr_v2_pilot.csv"))
    for cmd in ("diagnose", "train", "eval"):
        s = sub.add_parser(cmd)
        s.add_argument("--csv", type=Path, default=Path("farr_v2_pilot.csv"))
        s.add_argument("--base", type=Path, required=True)
        s.add_argument("--a2", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--device", default="cuda")
        s.add_argument("--frames", type=int, default=32)
        s.add_argument("--fixed-m", type=float, default=0.5)
        if cmd == "train":
            s.add_argument(
                "--phase", choices=("gate",), default="gate"
            )
            s.add_argument("--teacher-weight", type=float, default=0.01)
            s.add_argument("--steps", type=int, default=300)
            s.add_argument("--every", type=int, default=50)
            s.add_argument("--crop", type=int, default=64)
            s.add_argument("--lr", type=float, default=1e-4)
            s.add_argument("--seed", type=int, default=2026)
            s.add_argument(
                "--init",
                type=Path,
                help="Warm-start heads from v2 (new optimizer and run)",
            )
        if cmd == "eval":
            s.add_argument(
                "--ssim",
                action="store_true",
                help="Also measure SSIM-Y (requires scikit-image)",
            )
            s.add_argument("--ckpt", type=Path, required=True)
            s.add_argument("--split", choices=("val", "test"), default="val")
    return p.parse_args()


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_name(path.name + ".tmp_" + uuid.uuid4().hex)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def print_scores(rows):
    for r in rows:
        print(
            f"{r['sequence']} {r['method']:>9s} {r['psnr_y']:.6f} dB "
            f"delta={r['delta_stff_db']:+.6f} improved/worse={r['better']}/{r['worse']}"
        )


def train(model, a, groups, device, sources):
    if not groups["train"] or not groups["val"]:
        raise ValueError("Both train and val splits are required")
    if (
        a.crop % 8
        or min(a.crop, a.steps, a.every) <= 0
        or not np.isfinite(a.lr)
        or a.lr <= 0
    ):
        raise ValueError(
            "Use positive steps/every/lr and a positive crop divisible by 8"
        )
    if any(min(s.height, s.width) < a.crop for s in groups["train"]):
        raise ValueError("Crop exceeds training frame size")
    if not np.isfinite(a.teacher_weight) or a.teacher_weight < 0:
        raise ValueError("teacher-weight must be finite and nonnegative")
    model.set_phase(a.phase)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    rng = random.Random(a.seed)
    best = -float("inf")
    with (a.out / "train.csv").open("w", encoding="utf-8", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            ("step", "loss", "gate_mean", "gate_std", "grad_l2", "cuda_peak_train_MiB", "reconstruction", "region_mse", "valid_fraction", "target_mean_valid")
        )
        for step in range(1, a.steps + 1):
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            x, gt = sample(groups["train"], rng, a.crop)
            x = torch.from_numpy(x)[None].to(device)
            gt = torch.from_numpy(gt)[None, None].to(device)
            opt.zero_grad(set_to_none=True)
            s, d, g, features, decoded = model.parts(x)
            pred = s + g * d
            reconstruction = ((pred - gt).square() + 1e-6).sqrt().mean()
            # The pilot sampler returns one luma crop per step.
            arrays = [v[0, 0].detach().cpu().numpy() for v in (s, d, gt)]
            labels, valid = region_targets(*arrays)
            target = torch.from_numpy(labels).to(g)
            mask = torch.from_numpy(valid).to(g)
            count = mask.sum().clamp_min(1)
            region_mse = ((g[0, 0] - target).square() * mask).sum() / count
            loss = reconstruction + a.teacher_weight * region_mse
            loss.backward()
            grads = [p.grad.detach().norm() for p in params if p.grad is not None]
            if not grads:
                raise RuntimeError("No gradients for selected phase")
            norm = torch.stack(grads).norm().item()
            if not np.isfinite(norm) or not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite loss/gradient at step {step}")
            opt.step()
            peak = (
                torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda"
                else 0.0
            )
            log.writerow(
                (
                    step,
                    loss.item(),
                    g.mean().item(),
                    g.std(unbiased=False).item(),
                    norm,
                    peak, reconstruction.item(), region_mse.item(), valid.mean().item(),
                    float(labels[valid.astype(bool)].mean()) if valid.any() else "",
                )
            )
            if step == 1 or step % 10 == 0:
                print(
                    f"step={step} loss={loss.item():.7f} gate_mean={g.mean().item():.4f} grad={norm:.3g}",
                    flush=True,
                )
            del s, d, g, pred, loss, features, decoded, x, gt
            if step % a.every == 0 or step == a.steps:
                f.flush()
                rows = evaluate(
                    model,
                    groups["val"],
                    device,
                    a.frames,
                    a.fixed_m,
                    a.out / f"val_{step:04d}",
                )
                print_scores([r for r in rows if r["method"] == "model"])
                # Equal weight per sequence; all phases use the same checkpoint selection.
                score = float(
                    np.mean(
                        [r["delta_stff_db"] for r in rows if r["method"] == "model"]
                    )
                )
                state = {
                    "format": 1,
                    "step": step,
                    "phase": a.phase,
                    "source_sha256": sources,
                    "gate": model.gate.state_dict(),
                    "correction": model.correction.state_dict(),
                    "validation_delta_db": score,
                }
                save(a.out / f"step_{step:04d}.pth", state)
                if score > best:
                    best = score
                    save(a.out / "best.pth", state)
    print(f"Best validation mean delta vs STFF: {best:+.6f} dB; {a.out / 'best.pth'}")


def main():
    a = arguments()
    if a.cmd == "manifest":
        make_manifest(a.project.resolve(), a.csv)
        print("Created", a.csv)
        return
    if not 0 <= a.fixed_m <= 1 or a.frames < 1:
        raise ValueError("Require 0 <= fixed-m <= 1 and frames >= 1")
    groups = read_manifest(a.csv)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run with the torch-gpu interpreter")
    seed = getattr(a, "seed", 2026)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
    sources = {k: fingerprint(getattr(a, k)) for k in ("base", "a2")}
    model = FARRv2(a.base, a.a2).to(device)
    ck = getattr(a, "ckpt", None) or getattr(a, "init", None)
    if ck:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["source_sha256"] != sources:
            raise ValueError("Checkpoint references different base/A2 weights")
        model.gate.load_state_dict(state["gate"])
        model.correction.load_state_dict(state["correction"])
        model.set_phase(state["phase"])
    a.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(
        source_sha256=sources,
        manifest_sha256=fingerprint(a.csv),
        torch_version=str(torch.__version__),
    )
    (a.out / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if a.cmd == "train":
        train(model, a, groups, device, sources)
    else:
        diagnose = a.cmd == "diagnose"
        rows = evaluate(
            model,
            groups[getattr(a, "split", "val")],
            device,
            a.frames,
            a.fixed_m,
            a.out / "results",
            diagnose,
            getattr(a, "ssim", False),
        )
        print_scores(rows)
        if diagnose:
            scores = {
                m: np.mean(
                    [r["delta_stff_db"] for r in rows if r["method"] == f"grid_{m:g}"]
                )
                for m in GRID
            }
            m = max(scores, key=scores.get)
            gain = (
                np.mean([r["delta_stff_db"] for r in rows if r["method"] == "oracle32"])
                - scores[m]
            )
            print(
                f"Best global M on development validation = {m:g}; oracle32 minus best global = {gain:+.6f} dB"
            )
            (a.out / "best_m.txt").write_text(str(m), encoding="ascii")


if __name__ == "__main__":
    main()
