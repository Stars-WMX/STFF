"""Moc 2: audit region labels, then fit the existing gate on eight fixed train crops."""
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def block_costs(base, delta, gt, grid, errors):
    costs = np.stack([errors(base, delta, gt, m) for m in grid])
    return costs.reshape(len(grid), 2, 32, 2, 32).sum(axis=(2, 4))


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    import torch
    from .data import read_manifest
    from .metrics import GRID, errors
    from .model import FARRv2
    from .run import fingerprint

    root = Path(__file__).resolve().parents[1]
    region = root / "exp/v2_20261120_130356/region300_20261120_184033"
    cfg = json.loads((region / "settings.json").read_text(encoding="utf-8"))
    paths = {k: root / cfg[k] for k in ("base", "a2", "csv")}
    for k, path in paths.items():
        expected = cfg["manifest_sha256"] if k == "csv" else cfg["source_sha256"][k]
        if fingerprint(path) != expected:
            raise ValueError(f"Input changed: {path}")
    ck = torch.load(region / "best.pth", map_location="cpu", weights_only=True)
    if ck["source_sha256"] != cfg["source_sha256"] or ck["phase"] != "gate":
        raise ValueError("Unexpected source weights or checkpoint phase")
    rng = random.Random(2026)
    torch.manual_seed(2026)
    device = torch.device(cfg["device"])
    model = FARRv2(paths["base"], paths["a2"]).to(device)
    model.correction.load_state_dict(ck["correction"])
    model.gate.load_state_dict(ck["gate"])
    model.set_phase("gate")
    model.eval()
    seqs = read_manifest(paths["csv"])["train"]
    out = region / ("probe_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    print("Results:", out, flush=True)
    rows, bank = [], []
    # Eight random locations per train sequence. Select the mixed-label subset only after audit.
    with torch.no_grad():
        for seq in seqs:
            for _ in range(8):
                frame = rng.randrange(1, seq.frames - 1)
                top = rng.randrange(seq.height - 63)
                left = rng.randrange(seq.width - 63)
                x, gt = seq.clip(frame, (slice(top, top + 64), slice(left, left + 64)))
                x = torch.from_numpy(x)[None].to(device)
                base, delta, _, feat, y = model.parts(x)
                features = torch.cat((feat, y, base - y), dim=1).cpu()
                costs = block_costs(base[0, 0].cpu().numpy(), delta[0, 0].cpu().numpy(), gt, GRID, errors)
                order = np.sort(costs, axis=0)
                valid = order[1] > order[0]
                labels = np.asarray(GRID, dtype=np.float32)[costs.argmin(axis=0)]
                cid = len(bank)
                for i, j in np.ndindex(2, 2):
                    rows.append(dict(crop=cid, sequence=seq.name, frame0=frame, top=top+32*i,
                                     left=left+32*j, unique=int(valid[i,j]), m=float(labels[i,j]),
                                     best_sse=order[0,i,j], second_sse=order[1,i,j],
                                     margin_sse=order[1,i,j]-order[0,i,j],
                                     gain_vs_fixed_sse=costs[GRID.index(.75),i,j]-order[0,i,j]))
                bank.append((features, labels, valid))
    write_rows(out / "regions.csv", rows)
    good = [r for r in rows if r["unique"]]
    print("Unique labels:", {m:sum(r["m"] == m for r in good) for m in GRID})
    gains = sorted((r["gain_vs_fixed_sse"] for r in rows), reverse=True)
    if sum(gains):
        print("Top 10% regions share of oracle gain:", round(sum(gains[:int(np.ceil(len(gains)*.1))])/sum(gains), 4))
    ids = [i for i, (_, t, v) in enumerate(bank)
           if np.any(t[v] <= .25) and np.any(t[v] >= .75)]
    rng.shuffle(ids)
    ids = ids[:8]
    if len(ids) < 2:
        print("Too few mixed-label crops for the fit probe. Inspect regions.csv.")
        return
    def pixels(a):
        return torch.from_numpy(a.repeat(32, 0).repeat(32, 1))[None,None].to(device)
    crops = [(bank[i][0].to(device), pixels(bank[i][1]), pixels(bank[i][2])) for i in ids]
    target = torch.cat([t[v] for _, t, v in crops])
    mean = target.mean()
    baseline = (target - mean).square().mean().item()
    @torch.no_grad()
    def measure(step):
        preds = torch.cat([model.gate(x)[v] for x, _, v in crops])
        mse = (preds-target).square().mean().item()
        return dict(step=step, mse=mse, constant_mse=baseline, relative_reduction=1-mse/baseline)
    opt = torch.optim.Adam(model.gate.parameters(), lr=.001)
    history = [measure(0)]
    for step in range(1, 801):
        x, t, v = crops[(step-1) % len(crops)]
        opt.zero_grad(set_to_none=True)
        loss = (model.gate(x)[v]-t[v]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        opt.step()
        if step % 100 == 0:
            history.append(measure(step))
    write_rows(out / "fit.csv", history)
    print("Crop IDs:", ids)
    print(f"Constant mean = {mean.item():.6f}, constant MSE = {baseline:.6f}")
    print(f"Gate MSE step 0 / 800 = {history[0]['mse']:.6f} / {history[-1]['mse']:.6f}")
    print(f"Reduction vs constant at 800 = {history[-1]['relative_reduction']:.2%}")
    print("Results:", out)


if __name__ == "__main__":
    main()
