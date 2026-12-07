"""Image loading, frame alignment and balanced-by-video crop sampling."""
from __future__ import annotations
import csv
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def load_y(path: str | Path) -> np.ndarray:
    """Load unrounded float32 Y from .npy (preferred), or 8-bit PNG.

    Do not silently remap video-range Y, do not use RGB->Y conversion.
    """
    path = Path(path)
    if path.suffix.lower() == '.npy':
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f'{path}: expected 2D Y array, got {arr.shape}')
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif arr.dtype == np.uint16:
            raise ValueError(f'{path}: uint16 NPY needs explicit bit-depth normalization')
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        else:
            raise ValueError(f'{path}: unsupported dtype {arr.dtype}')
    elif path.suffix.lower() == '.png':
        with Image.open(path) as im:
            if im.mode not in ('L', 'P'):
                raise ValueError(f'{path}: PNG must be 8-bit single-channel, mode={im.mode}')
            arr = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    else:
        raise ValueError(f'{path}: use .npy or 8-bit grayscale .png')
    if not np.isfinite(arr).all():
        raise ValueError(f'{path}: contains NaN or Inf')
    if arr.min() < -1e-6 or arr.max() > 1 + 1e-6:
        raise ValueError(f'{path}: expected normalized Y [0,1], got [{arr.min()}, {arr.max()}]')
    return np.ascontiguousarray(arr, dtype=np.float32)


def read_manifest(csv_path: str | Path, data_root: str | Path) -> list[dict]:
    data_root = Path(data_root).expanduser().resolve()
    csv_path = Path(csv_path)
    rows = []
    with csv_path.open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        for key in ('video', 'frame', 'base', 'gt'):
            if key not in (reader.fieldnames or []):
                raise ValueError(f'{csv_path}: missing column {key}')
        seen = set()
        for line_no, r in enumerate(reader, start=2):
            video, frame = r['video'].strip(), r['frame'].strip()
            if not video or not frame:
                raise ValueError(f'{csv_path}:{line_no} missing video/frame')
            if (video, frame) in seen:
                raise ValueError(f'{csv_path}:{line_no} duplicated {video}/{frame}')
            seen.add((video, frame))
            base, gt = data_root / r['base'], data_root / r['gt']
            if not base.is_file() or not gt.is_file():
                raise FileNotFoundError(f'{csv_path}:{line_no}: missing {base} or {gt}')
            rows.append({'video': video, 'frame': frame,
                         'base': str(base), 'gt': str(gt)})
    if not rows:
        raise ValueError(f'Empty manifest: {csv_path}')
    return rows


@lru_cache(maxsize=16)
def _cached_pair(base: str, gt: str):
    s, y = load_y(base), load_y(gt)
    if s.shape != y.shape:
        raise ValueError(f'Frame shape mismatch: {base}: {s.shape} vs {gt}: {y.shape}')
    return s, y


def pair(row: dict):
    return _cached_pair(row['base'], row['gt'])


class BalancedCrops:
    def __init__(self, rows: list[dict], crop: int, seed: int = 42):
        self.group = defaultdict(list)
        for row in rows:
            self.group[row['video']].append(row)
        self.videos = sorted(self.group)
        self.crop = crop
        self.rng = random.Random(seed)

    def draw(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Sample a video uniformly, then a frame uniformly within that video.
        video = self.rng.choice(self.videos)
        row = self.rng.choice(self.group[video])
        x, y = pair(row)
        h, w = x.shape
        if h < self.crop or w < self.crop:
            raise ValueError(f'{row["video"]}/{row["frame"]}: frame smaller than crop {self.crop}')
        top = self.rng.randrange(h - self.crop + 1)
        left = self.rng.randrange(w - self.crop + 1)
        x = np.ascontiguousarray(x[top:top+self.crop, left:left+self.crop])
        y = np.ascontiguousarray(y[top:top+self.crop, left:left+self.crop])
        return torch.from_numpy(x).unsqueeze(0), torch.from_numpy(y).unsqueeze(0)

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        examples = [self.draw() for _ in range(batch_size)]
        return torch.stack([a for a, _ in examples]), torch.stack([b for _, b in examples])
