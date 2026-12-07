"""Training-only labels following the existing oracle32 metric."""
import numpy as np
from .metrics import GRID, errors, oracle


def region_targets(base, delta, gt):
    patch = 32
    costs = np.stack([errors(base, delta, gt, m) for m in GRID])
    _, indices = oracle(costs, patch)
    rows = np.arange(0, gt.shape[0], patch)
    cols = np.arange(0, gt.shape[1], patch)
    pooled = np.add.reduceat(np.add.reduceat(costs, rows, axis=1), cols, axis=2)
    # With tied winners ground truth does not select a unique coefficient.
    valid = (pooled == pooled.min(axis=0)).sum(axis=0) == 1

    def expand(values):
        return values.repeat(patch, 0).repeat(patch, 1)[:gt.shape[0], :gt.shape[1]].astype(np.float32)

    return expand(np.asarray(GRID)[indices]), expand(valid)
