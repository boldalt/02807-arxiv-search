"""Building blocks shared by lloyd.py and emeans.py, so both methods use the same code."""

import numpy as np


def cluster_sums(X: np.ndarray, labels: np.ndarray, k: int, chunk_size: int = 65536) -> np.ndarray:
    """Sum of the rows of X in each cluster, as a (k, d) float64 array.

    Same result as np.add.at(sums, labels, X), but about 10x faster: rows are sorted by
    cluster and each cluster's block is summed with np.add.reduceat. Done in chunks of
    rows so the float64 copy stays small (chunk_size * d * 8 bytes).
    """
    sums = np.zeros((k, X.shape[1]), dtype=np.float64)
    for start in range(0, len(X), chunk_size):
        lab = labels[start : start + chunk_size]
        order = np.argsort(lab, kind="stable")
        counts = np.bincount(lab, minlength=k)
        present = counts > 0
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))[present]
        block = X[start : start + chunk_size][order].astype(np.float64)
        sums[present] += np.add.reduceat(block, starts, axis=0)
    return sums
