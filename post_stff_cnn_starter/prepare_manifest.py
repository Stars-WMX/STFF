"""Build paired manifests from data_root/<split>/<video>/{stff_y,raw_y}/<frame>.npy."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-per-video', type=int, default=0,
                   help='0 = all frames; 32 = deterministic first 32 frames per video')
    args = p.parse_args()
    root = args.data_root.expanduser().resolve()
    split_root = root / args.split
    if not split_root.is_dir():
        p.error(f'Missing {split_root}')
    rows = []
    for video in sorted(d for d in split_root.iterdir() if d.is_dir()):
        base_dir = video / 'stff_y'
        gt_dir = video / 'raw_y'
        if not base_dir.is_dir() or not gt_dir.is_dir():
            p.error(f'{video}: requires stff_y/ and raw_y/')
        base = {p.stem: p for p in base_dir.iterdir() if p.suffix.lower() in ('.npy', '.png')}
        gt = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in ('.npy', '.png')}
        if set(base) != set(gt):
            only_base = sorted(set(base)-set(gt))[:5]
            only_gt = sorted(set(gt)-set(base))[:5]
            p.error(f'{video}: missing frame matches; only STFF={only_base}, only RAW={only_gt}')
        names = sorted(base)
        if args.max_per_video > 0:
            names = names[:args.max_per_video]
        for frame in names:
            rows.append({'video': video.name, 'frame': frame,
                         'base': base[frame].relative_to(root).as_posix(),
                         'gt': gt[frame].relative_to(root).as_posix()})
    if not rows:
        p.error('No paired frames found')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['video', 'frame', 'base', 'gt'])
        writer.writeheader()
        writer.writerows(rows)
    from collections import Counter
    print(f'Wrote {len(rows)} paired frames to {args.out}')
    print('Frame counts:', dict(Counter(r['video'] for r in rows)))


if __name__ == '__main__':
    main()
