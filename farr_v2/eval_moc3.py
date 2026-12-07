"""Frozen-checkpoint cross-sequence QP37 pilot. Run from the inner STFF repository."""
import argparse
import csv
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np

from .data import FIELDS, centers, read_manifest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "exp/v2_20261120_130356"
REGION = PILOT / "region300_20261120_184033"
BLOCK = PILOT / "block32_20261120_225654_530764"
NAME = "18ANIMALS-12_1920x1080_168"
METHODS = ("STFF", "A2", "fixed_050", "fixed_075", "region", "block32", "oracle32")


def windows(h, w, core, halo):
    for y in range(0, h, core):
        for x in range(0, w, core):
            bottom, right = min(y + core, h), min(x + core, w)
            top, left = max(0, y - halo), max(0, x - halo)
            outer = (slice(top, min(bottom + halo, h)), slice(left, min(right + halo, w)))
            inner = (slice(y - top, bottom - top), slice(x - left, right - left))
            yield outer, inner


def resolve_pair(gt_arg):
    project = ROOT.parent
    lq = project / "qp37/train" / (NAME + "_qp37.yuv")
    if gt_arg:
        gt = gt_arg.resolve()
    else:
        matches = [p for p in project.rglob(NAME + ".yuv")
                   if "qp37" not in str(p.relative_to(project)).casefold()]
        if len(matches) != 1:
            raise ValueError(f"GT matches: {matches}. Supply the original YUV with --gt PATH")
        gt = matches[0]
    for p in (gt, lq):
        if not p.is_file() or p.stat().st_size != 522547200:
            raise ValueError(f"Expected 168 frames of 1920x1080 YUV420p8 (522547200 bytes): {p}")
    if gt.samefile(lq):
        raise ValueError("GT and QP37 point to the same file")
    return gt, lq


def checkpoints(device, gt, lq):
    import torch
    from .model import FARRv2
    from .pilot_block32 import BlockGate
    from .run import fingerprint

    config = json.loads((REGION / "settings.json").read_text(encoding="utf-8"))
    paths = {k: ROOT / config[k] for k in ("csv", "base", "a2")}
    hashes = {k: fingerprint(paths[k]) for k in ("base", "a2")}
    if hashes != config["source_sha256"] or fingerprint(paths["csv"]) != config["manifest_sha256"]:
        raise ValueError("Base, A2 or pilot CSV differs from the trained run")
    with paths["csv"].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            files = {(paths["csv"].parent / row[k]).resolve() for k in ("gt", "lq")}
            if NAME.casefold() == row["name"].strip().casefold() or files.intersection((gt, lq)):
                raise ValueError("Sequence is already in the original pilot CSV")
    model = FARRv2(paths["base"], paths["a2"])
    block = BlockGate(deepcopy(model.gate))
    correction = model.a2_reference.state_dict()
    records = {}
    for folder, gate in ((REGION, model.gate), (BLOCK, block)):
        ck = folder / "best.pth"
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["phase"] != "gate" or state["source_sha256"] != hashes:
            raise ValueError(f"Unexpected checkpoint sources or phase: {ck}")
        saved = state["correction"]
        if saved.keys() != correction.keys() or any(not torch.equal(saved[k], v) for k, v in correction.items()):
            raise ValueError(f"Checkpoint correction differs from A2: {ck}")
        gate.load_state_dict(state["gate"], strict=True)
        records[folder.name] = dict(path=str(ck), step=state["step"], sha256=fingerprint(ck))
    info = dict(checkpoints=records, sources={k: str(v) for k, v in paths.items()},
                source_sha256=hashes, pilot_csv_sha256=config["manifest_sha256"])
    return model.eval().to(device), block.eval().to(device), info


def measure(seq, t, model, block, device, core, halo):
    import torch
    from torch.nn.functional import pad
    from .metrics import GRID, errors, oracle
    totals = dict.fromkeys(METHODS, 0.0)
    pixels = 0
    for outer, inner in windows(seq.height, seq.width, core, halo):
        clip, target = seq.clip(t, outer)
        x = torch.from_numpy(clip).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            x = pad(x, (0, -w % 32, 0, -h % 32), mode="replicate")
        s, d, region_gate, features, y = model.parts(x)
        block_gate = block(torch.cat((features, y, s - y), dim=1))
        base, delta, region_m, block_m = [v[0, 0][inner].cpu().numpy()
                                          for v in (s, d, region_gate, block_gate)]
        truth = target[inner]
        grid = np.stack([errors(base, delta, truth, m) for m in GRID])
        scores = (grid[0], grid[4], grid[2], grid[3], errors(base, delta, truth, region_m),
                  errors(base, delta, truth, block_m), oracle(grid, 32)[0])
        for name, err in zip(METHODS, scores):
            totals[name] += float(err.sum())
        pixels += truth.size
    if pixels != seq.height * seq.width or not np.isfinite(list(totals.values())).all():
        raise ValueError(f"Incomplete or nonfinite measurements on frame {t}")
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", type=Path, help="Original uncompressed reference YUV")
    p.add_argument("--frames", type=int, default=32, choices=range(1, 167), metavar="1..166")
    p.add_argument("--tile", type=int, default=192, help="Scored tile side, multiple of 32")
    args = p.parse_args()
    if args.tile < 32 or args.tile % 32:
        p.error("--tile must be a positive multiple of 32")
    gt, lq = resolve_pair(args.gt)
    print("GT:", gt, "\nQP37:", lq, flush=True)
    import torch
    from .metrics import csv_write, psnr
    from .run import fingerprint
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the torch-gpu Python environment.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    model, block, info = checkpoints(device, gt, lq)
    gt_hash, lq_hash = fingerprint(gt), fingerprint(lq)
    if gt_hash == lq_hash:
        raise ValueError("Reference and compressed YUV have identical content")
    out = PILOT / ("moc3_animals_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    manifest = out / "sequence.csv"
    with manifest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerow(["val", NAME, gt, lq, 1920, 1080, 168])
    seq, = read_manifest(manifest)["val"]
    ids = centers(seq.frames, args.frames)
    halo = 32
    info.update(sequence=NAME, role="additional development evaluation", gt=str(gt), lq=str(lq),
                gt_sha256=gt_hash, lq_sha256=lq_hash, core=args.tile, halo=halo,
                edge_padding="replicate bottom/right to multiple of 32", frame_ids_zero_based=ids,
                torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(device))
    (out / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Results:", out, flush=True)
    frame_rows = []
    pixels = seq.width * seq.height
    with torch.no_grad():
        for i, t in enumerate(ids, 1):
            totals = measure(seq, t, model, block, device, args.tile, halo)
            frame_rows.extend(dict(sequence=NAME, frame=t, method=k, pixels=pixels, sse=v,
                                   psnr_y=psnr(v, pixels)) for k, v in totals.items())
            print(f"Frame {i}/{len(ids)} (center {t})", flush=True)
    csv_write(out / "frames.csv", frame_rows)
    groups = {m: [r for r in frame_rows if r["method"] == m] for m in METHODS}
    scores = {m: psnr(sum(r["sse"] for r in group), pixels * len(ids)) for m, group in groups.items()}
    summary = []
    for m, score in scores.items():
        diffs = np.array([r["psnr_y"] - f["psnr_y"] for r, f in zip(groups[m], groups["fixed_075"])])
        ds, df = score - scores["STFF"], score - scores["fixed_075"]
        summary.append(dict(sequence=NAME, method=m, frames=len(ids), psnr_y=score, delta_stff_db=ds,
                            delta_fixed075_db=df, better_vs_fixed=int((diffs > 1e-8).sum()),
                            worse_vs_fixed=int((diffs < -1e-8).sum())))
        print(f"{m:10} PSNR-Y {score:.8f}   vs STFF {ds:+.8f}   vs fixed_075 {df:+.8f} dB")
    csv_write(out / "summary.csv", summary)
    print("Saved:", out / "summary.csv")


if __name__ == "__main__":
    main()
