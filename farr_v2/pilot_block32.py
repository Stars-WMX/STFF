"""Compare a block-pooled gate with the existing region-supervised pilot."""
import csv
import json
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

from .data import read_manifest
from .metrics import evaluate
from .model import FARRv2
from .run import fingerprint, print_scores
from .run_region import train

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "exp/v2_20261120_130356"
REFERENCE = PILOT / "region300_20261120_184033"


class BlockGate(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, features):
        h, w = features.shape[-2:]
        blocks = F.avg_pool2d(features, 32, stride=32, ceil_mode=True, count_include_pad=False)
        weights = self.head(blocks)
        return weights.repeat_interleave(32, -2).repeat_interleave(32, -1)[..., :h, :w]


def build(base, a2, device):
    model = FARRv2(base, a2)
    model.gate = BlockGate(model.gate)
    return model.to(device)


def main():
    config = json.loads((REFERENCE / "settings.json").read_text(encoding="utf-8"))
    a = Namespace(**config)
    if a.phase != "gate" or a.init or a.crop != 64 or a.fixed_m != .75 or a.frames != 32:
        raise ValueError("Unexpected reference pilot configuration")
    for key in ("base", "a2", "csv"):
        path = ROOT / config[key]
        expected = a.manifest_sha256 if key == "csv" else a.source_sha256[key]
        if fingerprint(path) != expected:
            raise ValueError(f"Changed input: {path}")
        setattr(a, key, path)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = False
    groups = read_manifest(a.csv)
    model = build(a.base, a.a2, device)
    a.out = PILOT / ("block32_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    a.out.mkdir()
    config.update(out=str(a.out), architecture="BlockGate", reference=str(REFERENCE))
    (a.out / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    train(model, a, groups, device, a.source_sha256)
    del model
    model = build(a.base, a.a2, device)
    best = torch.load(a.out / "best.pth", map_location="cpu", weights_only=True)
    model.gate.load_state_dict(best["gate"])
    model.correction.load_state_dict(best["correction"])
    model.set_phase(best["phase"])
    folder = a.out / "eval_best"
    rows = evaluate(model, groups["val"], device, a.frames, a.fixed_m, folder)
    print_scores(rows)
    name = "paris_352x288_1065"
    scores = {r["method"]:r["psnr_y"] for r in rows if r["sequence"] == name}
    with (REFERENCE / "eval_best/results/summary.csv").open(encoding="utf-8-sig") as f:
        old = next(float(r["psnr_y"]) for r in csv.DictReader(f)
                   if r["sequence"] == name and r["method"] == "model")
    with (folder / "frames.csv").open(encoding="utf-8-sig") as f:
        std = median(float(r["gate_std"]) for r in csv.DictReader(f)
                     if r["sequence"] == name and r["method"] == "model")
    print(f"Best step: {best['step']}")
    print(f"Block32 minus region: {scores['model']-old:+.8f} dB")
    print(f"Block32 minus fixed 0.75: {scores['model']-scores['fixed']:+.8f} dB")
    print(f"Median spatial gate std: {std:.8f}")
    print("Results:", a.out)


if __name__ == "__main__":
    main()
