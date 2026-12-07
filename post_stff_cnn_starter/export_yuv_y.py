"""OPTIONAL: extract Y planes from existing raw YUV420 video (NO encoding).

Use only if your original STFF/RAW metric pipeline uses the same Y values.
For .yuv 8-bit: --bit-depth 8; for yuv420p10le: --bit-depth 10.
"""
import argparse
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--height', type=int, required=True)
    p.add_argument('--bit-depth', type=int, choices=[8, 10], default=8)
    p.add_argument('--start-index', type=int, default=0)
    args = p.parse_args()
    w, h = args.width, args.height
    if w % 2 or h % 2 or w <= 0 or h <= 0:
        p.error('YUV420 requires positive even width and height')
    dtype = np.uint8 if args.bit_depth == 8 else np.dtype('<u2')
    n_pixels = w*h
    bytes_per_sample = np.dtype(dtype).itemsize
    frame_samples = n_pixels * 3 // 2
    frame_bytes = frame_samples * bytes_per_sample
    total_bytes = args.input.stat().st_size
    if total_bytes % frame_bytes:
        p.error(f'File length {total_bytes} is not multiple of expected {frame_bytes} bytes/frame')
    nframes = total_bytes // frame_bytes
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.input.open('rb') as fh:
        for idx in range(nframes):
            raw = fh.read(n_pixels * bytes_per_sample)
            y = np.frombuffer(raw, dtype=dtype).reshape(h, w)
            y = y.astype(np.float32) / float((1 << args.bit_depth) - 1)
            np.save(args.out_dir / f'{idx+args.start_index:06d}.npy', y)
            fh.seek(frame_bytes - n_pixels*bytes_per_sample, 1)
    print(f'Extracted {nframes} Y planes to {args.out_dir}; no video re-encoding')


if __name__ == '__main__':
    main()
