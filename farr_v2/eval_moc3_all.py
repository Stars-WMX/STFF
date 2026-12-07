"""Evaluate the seven QP37 sequences with the frozen milestone-2 checkpoints."""
import argparse
import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .data import PILOT as PILOT_SEQUENCES, Sequence, centers, read_manifest
from .eval_moc3 import NAME, PILOT, REGION, ROOT, checkpoints, resolve_pair, windows

GRID_METHODS = ("STFF", "fixed_025", "fixed_050", "fixed_075", "A2")
METHODS = (*GRID_METHODS, "region", "block32", "oracle_frame", "oracle32")
ROLES = ("pilot_train", "pilot_validation", "extra_validation")
OLD_ANIMALS = PILOT / "moc3_animals_20261120_233649_702161/settings.json"


def y_plane(path, w, h, n):
    stride = w * h * 3 // 2
    if path.stat().st_size != n * stride:
        raise ValueError(f"Expected {n * stride} bytes: {path}")
    raw = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, stride))
    return raw[:, :w*h].reshape(n, h, w)


def inventory(args):
    settings = json.loads((REGION / "settings.json").read_text(encoding="utf-8"))
    manifest = ROOT / settings["csv"]
    groups = read_manifest(manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        paths = {row["name"].strip(): [(manifest.parent / row[k]).resolve() for k in ("gt", "lq")]
                 for row in csv.DictReader(f)}
    entries = []
    for split, name, w, h, n in PILOT_SEQUENCES:
        seq, = (s for s in groups[split] if s.name == name)
        if (seq.width, seq.height, seq.frames) != (w, h, n):
            raise ValueError(f"Metadata changed: {name}")
        role = "pilot_train" if split == "train" else "pilot_validation"
        entries.append((role, seq, *paths[name]))
    gt = args.gt_animals
    if gt is None and OLD_ANIMALS.is_file():
        previous = Path(json.loads(OLD_ANIMALS.read_text(encoding="utf-8"))["gt"])
        if previous.is_file():
            gt = previous
    gt, lq = resolve_pair(gt)
    animals = Sequence(NAME, "val", 1920, 1080, 168, y_plane(gt, 1920, 1080, 168),
                       y_plane(lq, 1920, 1080, 168))
    entries.append(("extra_validation", animals, gt, lq))
    if args.test8_gt is not None or args.test8_start is not None:
        if args.test8_gt is not None:
            gt8 = args.test8_gt.resolve()
            reference = y_plane(gt8, 352, 288, 8)
        else:
            waterfall = next(seq for _, seq, _, _ in entries if seq.name == "waterfall_352x288_260")
            if not 0 <= args.test8_start <= waterfall.frames - 8:
                raise ValueError("Invalid zero-based waterfall excerpt start")
            gt8 = paths[waterfall.name][0]
            reference = waterfall.gt[args.test8_start:args.test8_start + 8]
        lq8 = ROOT.parent / "qp37/train/waterfall_test8_qp37.yuv"
        seq = Sequence("waterfall_test8", "train", 352, 288, 8,
                       reference, y_plane(lq8, 352, 288, 8))
        entries.append(("diagnostic_excerpt", seq, gt8, lq8))
    return entries, gt, lq


def oracle_frame(grid_totals):
    # Each input is an SSE over the entire center frame, after summing all tiles.
    return min(grid_totals[m] for m in GRID_METHODS)


def measure(seq, t, model, block, device, tile):
    import torch
    from torch.nn.functional import pad
    from .metrics import GRID, errors, oracle

    totals = dict.fromkeys(METHODS, 0.0)
    count = 0
    for outer, inner in windows(seq.height, seq.width, tile, 32):
        clip, target = seq.clip(t, outer)
        x = torch.from_numpy(clip).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            x = pad(x, (0, -w % 32, 0, -h % 32), mode="replicate")
        s, d, rg, features, y = model.parts(x)
        bg = block(torch.cat((features, y, s - y), dim=1))
        base, delta, region, blocks = [v[0, 0][inner].cpu().numpy() for v in (s, d, rg, bg)]
        truth = target[inner]
        grid = np.stack([errors(base, delta, truth, m) for m in GRID])
        for method, err in zip(GRID_METHODS, grid):
            totals[method] += float(err.sum())
        totals["region"] += float(errors(base, delta, truth, region).sum())
        totals["block32"] += float(errors(base, delta, truth, blocks).sum())
        totals["oracle32"] += float(oracle(grid, 32)[0].sum())
        count += truth.size
    totals["oracle_frame"] = oracle_frame(totals)
    if count != seq.width * seq.height or not np.isfinite(list(totals.values())).all():
        raise ValueError(f"Incomplete frame or nonfinite SSE: {seq.name}/{t}")
    if totals["oracle32"] > totals["oracle_frame"] * (1 + 1e-10) + 1e-12:
        raise ValueError(f"Oracle grid/block mismatch: {seq.name}/{t}")
    return totals


def summarize(records):
    from .metrics import psnr
    by_seq = defaultdict(list)
    for role, seq, frame, pixels, encoded in records:
        by_seq[role, seq].append((pixels, json.loads(encoded), frame))
    detail, summary = [], []
    for (role, seq), frames in by_seq.items():
        pixels = sum(n for n, _, _ in frames)
        scores = {m: psnr(sum(s[m] for _, s, _ in frames), pixels) for m in METHODS}
        paired = {m: [] for m in METHODS}
        for n, errors, frame in frames:
            for m in METHODS:
                score = psnr(errors[m], n)
                paired[m].append(score - psnr(errors["fixed_050"], n))
                detail.append(dict(role=role, sequence=seq, frame=frame, method=m, pixels=n,
                                   sse=errors[m], psnr_y=score))
        for m in METHODS:
            ds = paired[m]
            summary.append(dict(role=role, sequence=seq, method=m, frames=len(frames),
                                psnr_y=scores[m], delta_stff=scores[m]-scores["STFF"],
                                delta_fixed050=scores[m]-scores["fixed_050"],
                                delta_fixed075=scores[m]-scores["fixed_075"],
                                delta_oracle_frame=scores[m]-scores["oracle_frame"],
                                wins_fixed050=sum(d > 1e-8 for d in ds),
                                losses_fixed050=sum(d < -1e-8 for d in ds)))
    macro = []
    for name, roles in [(r, (r,)) for r in ROLES] + [("validation_combined", ROLES[1:])]:
        for m in METHODS:
            rows = [r for r in summary if r["role"] in roles and r["method"] == m]
            if rows:
                macro.append(dict(group=name, sequences=len(rows), method=m,
                                  **{k: mean(r[k] for r in rows) for k in
                                     ("psnr_y", "delta_stff", "delta_fixed050",
                                      "delta_fixed075", "delta_oracle_frame")}))
    return detail, summary, macro


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=32, help="Uniform center frames per video, 0 = all valid centers")
    p.add_argument("--tile", type=int, default=192)
    p.add_argument("--gt-animals", type=Path)
    diagnostic = p.add_mutually_exclusive_group()
    diagnostic.add_argument("--test8-start", type=int, help="Verified zero-based start in waterfall GT")
    diagnostic.add_argument("--test8-gt", type=Path, help="Optional verified frame-aligned 8-frame raw excerpt")
    args = p.parse_args()
    if args.frames < 0 or args.tile < 32 or args.tile % 32:
        p.error("frames >= 0 and tile must be a positive multiple of 32")
    entries, gt, lq = inventory(args)
    import torch
    from .metrics import csv_write
    from .run import fingerprint
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run with the torch-gpu interpreter.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    model, block, config = checkpoints(device, gt, lq)
    config.update(tile=args.tile, halo=32, test8_start=args.test8_start, frames=args.frames, methods=METHODS,
                  code_sha256=fingerprint(Path(__file__)), gpu=torch.cuda.get_device_name(device),
                  torch_version=str(torch.__version__))
    videos = []
    for role, seq, raw, compressed in entries:
        a, b = fingerprint(raw), fingerprint(compressed)
        if a == b:
            raise ValueError(f"Identical GT and LQ: {seq.name}")
        ids = centers(seq.frames, args.frames or seq.frames - 2)
        videos.append(dict(name=seq.name, role=role, gt=str(raw), lq=str(compressed),
                           gt_sha256=a, lq_sha256=b, frame_ids=ids))
        print(f"{role:20} {seq.name:42} {len(ids)} frames", flush=True)
    config["sequences"] = videos
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = PILOT / f"moc3_all_{args.frames or 'full'}_tile{args.tile}_{key}"
    out.mkdir(exist_ok=True)
    (out / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Results:", out, flush=True)
    with sqlite3.connect(out / "progress.sqlite") as db, torch.no_grad():
        db.execute("CREATE TABLE IF NOT EXISTS frames (role TEXT, seq TEXT, frame INTEGER, pixels INTEGER, sse TEXT, PRIMARY KEY(seq,frame))")
        for (role, seq, _, _), video in zip(entries, videos):
            done = {r[0] for r in db.execute("SELECT frame FROM frames WHERE seq=?", (seq.name,))}
            ids = video["frame_ids"]
            print(f"{seq.name}: {len(done)}/{len(ids)} already saved", flush=True)
            for i, t in enumerate(ids, 1):
                if t in done:
                    continue
                values = measure(seq, t, model, block, device, args.tile)
                with db:
                    db.execute("INSERT OR IGNORE INTO frames VALUES (?,?,?,?,?)",
                               (role, seq.name, t, seq.width*seq.height, json.dumps(values)))
                print(f"{seq.name}: {i}/{len(ids)} (frame {t})", flush=True)
        records = db.execute("SELECT role,seq,frame,pixels,sse FROM frames ORDER BY role,seq,frame").fetchall()
    for name, rows in zip(("frames.csv", "by_sequence.csv", "by_split.csv"), summarize(records)):
        csv_write(out / name, rows)
    print("Saved:", out / "by_sequence.csv", "and", out / "by_split.csv")


if __name__ == "__main__":
    main()
