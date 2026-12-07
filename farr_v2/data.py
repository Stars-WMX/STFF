"""Paired 8-bit planar YUV420. Paths in the CSV are relative to the CSV."""

import csv
from dataclasses import dataclass

import numpy as np

PILOT = [
    ("train", "waterfall_352x288_260", 352, 288, 260),
    ("train", "hallmonitor_352x288_300", 352, 288, 300),
    ("train", "videoSRC001_640x360_150", 640, 360, 150),
    ("train", "videoSRC009_640x360_150", 640, 360, 150),
    ("train", "11skateboarding-10_1920x1080_87", 1920, 1080, 87),
    ("val", "paris_352x288_1065", 352, 288, 1065),
]
FIELDS = ["split", "name", "gt", "lq", "width", "height", "frames"]


def make_manifest(root, dest):
    files = list(root.rglob("*.yuv"))
    rows = []
    for split, name, w, h, n in PILOT:
        gt = [
            p
            for p in files
            if p.stem.casefold() == name.casefold()
            and "qp37" not in str(p.relative_to(root)).casefold()
        ]
        lq = [
            p
            for p in files
            if p.stem.casefold() in {name.casefold(), (name + "_qp37").casefold()}
            and "qp37" in str(p.relative_to(root)).casefold()
        ]
        if len(gt) != 1 or len(lq) != 1:
            raise ValueError(
                f"{name}: expected one GT and one QP37 YUV; GT={gt}, LQ={lq}. "
                "Use the manual CSV format in README.md if naming differs."
            )
        rows.append(
            dict(zip(FIELDS, (split, name, gt[0].resolve(), lq[0].resolve(), w, h, n)))
        )
    with dest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Sequence:
    name: str
    split: str
    width: int
    height: int
    frames: int
    gt: np.ndarray
    lq: np.ndarray

    def clip(self, t, box=None):
        ys, xs = box if box is not None else (slice(None), slice(None))
        x = self.lq[t - 1 : t + 2, ys, xs].astype(np.float32) / 255.0
        y = self.gt[t, ys, xs].astype(np.float32) / 255.0
        return x, y


def read_manifest(path):
    groups = {"train": [], "val": [], "test": []}
    seen_names, seen_files = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            w, h, n = (int(row[k]) for k in ("width", "height", "frames"))
            name, split = row["name"].strip(), row["split"].strip()
            if split not in groups or min(w, h) < 2 or w % 2 or h % 2 or n < 3:
                raise ValueError(f"Invalid sequence metadata: {row}")
            files = [(path.parent / row[k]).resolve() for k in ("gt", "lq")]
            if (
                name.casefold() in seen_names
                or files[0] == files[1]
                or seen_files.intersection(files)
            ):
                raise ValueError(f"Duplicate sequence or reused GT/LQ: {name}")
            planes = []
            stride = w * h * 3 // 2
            for file in files:
                if file.stat().st_size != n * stride:
                    raise ValueError(
                        f"{file}: expected {n * stride} bytes for {n} frames"
                    )
                data = np.memmap(file, dtype=np.uint8, mode="r", shape=(n, stride))
                planes.append(data[:, : w * h].reshape(n, h, w))
            seen_names.add(name.casefold())
            seen_files.update(files)
            groups[split].append(Sequence(name, split, w, h, n, *planes))
    return groups


def centers(n, count):
    return np.linspace(1, n - 2, min(n - 2, count)).astype(int).tolist()


def sample(sequences, rng, crop):
    video = rng.choice(sequences)
    t = rng.randrange(1, video.frames - 1)
    top = rng.randrange(video.height - crop + 1)
    left = rng.randrange(video.width - crop + 1)
    return video.clip(t, (slice(top, top + crop), slice(left, left + crop)))
