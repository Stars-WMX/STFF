"""Copy these lines into your ORIGINAL STFF_L inference loop.

IMPORTANT: This is an INTEGRATION EXAMPLE, not a runnable STFF_L runner.
Use the same preprocessing/normalization/tiling and output tensors as
those used for the older PSNR-Y evaluation. Avoid saving PNG (rounding).
"""
from pathlib import Path
import numpy as np


def save_stff_y(stff_output_y_tensor, video_name, frame_index, dataset_root, split):
    # Expected output is Y float32 in [0,1], 2D or shape (1,1,H,W).
    y = stff_output_y_tensor.detach().float().cpu().numpy().squeeze()
    if y.ndim != 2:
        raise ValueError(f'Expected one Y image, got {y.shape}')
    path = Path(dataset_root) / split / video_name / 'stff_y' / f'{frame_index:06d}.npy'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(y, dtype=np.float32))
    return path
