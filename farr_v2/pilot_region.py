"""Replay the original gate300 protocol with region supervision, then compare."""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "exp/v2_20261120_130356"
cfg = json.loads((PILOT / "gate300/settings.json").read_text(encoding="utf-8"))
if cfg["phase"] != "gate" or cfg.get("init") or cfg["steps"] != 300:
    raise ValueError("Expected the original 300-step gate-only pilot")
out = PILOT / ("region300_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
common = []
for key in ("csv", "base", "a2"):
    path = ROOT / cfg[key]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    expected = cfg["manifest_sha256"] if key == "csv" else cfg["source_sha256"][key]
    if h.hexdigest() != expected:
        raise ValueError(f"Input changed since original pilot: {path}")
    common.extend(["--" + key, str(path)])
for key in ("device", "frames", "fixed_m"):
    common.extend(["--" + key.replace("_", "-"), str(cfg[key])])

def run(module, cmd, extra):
    subprocess.run([sys.executable, "-m", module, cmd, *common, *extra], cwd=ROOT, check=True)

train_args = []
for key in ("phase", "crop", "seed", "lr", "steps", "every"):
    train_args.extend(["--" + key, str(cfg[key])])
run("farr_v2.run_region", "train", [*train_args, "--teacher-weight", "0.01", "--out", str(out)])
run("farr_v2.run", "eval", ["--split", "val", "--ckpt", str(out/"best.pth"), "--out", str(out/"eval_best")])

def rows(folder, name):
    path, = folder.rglob(name)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["sequence"] == "paris_352x288_1065"]

def scores(folder):
    return {r["method"]:float(r["psnr_y"]) for r in rows(folder, "summary.csv")}

new = scores(out/"eval_best")
old = scores(PILOT/"eval_best_val32")
gate_std = [float(r["gate_std"]) for r in rows(out/"eval_best","frames.csv") if r["method"] == "model"]
print(f"Region model PSNR: {new['model']:.8f} dB")
print(f"Region minus original gate: {new['model']-old['model']:+.8f} dB")
print(f"Region minus fixed {cfg['fixed_m']}: {new['model']-new['fixed']:+.8f} dB")
print(f"Median spatial gate std: {median(gate_std):.8f}")
print(f"Results: {out}")
