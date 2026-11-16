"""Exact k-nearest-neighbour search by brute force (the ground truth and the baseline)."""

import numpy as np


def search(X: np.ndarray, Q: np.ndarray, k: int = 10, exclude: np.ndarray | None = None,
           chunk: int = 100_000) -> np.ndarray:
    """Return (q, k) row indices of the k most similar rows of X for each query, best first.

    X and Q are L2-normalised, so similarity = Q @ X.T. X is processed in chunks so the
    (q, n) similarity matrix never has to fit in memory at once.
    exclude: optional (q,) row index per query to leave out (the query itself).
    """
    best_sim = np.full((len(Q), k), -np.inf, dtype=np.float32)
    best_idx = np.zeros((len(Q), k), dtype=np.int64)
    for start in range(0, len(X), chunk):
        sims = Q @ X[start : start + chunk].T  # (q, chunk)
        if exclude is not None:
            local = exclude - start
            mask = (local >= 0) & (local < sims.shape[1])
            sims[np.flatnonzero(mask), local[mask]] = -np.inf
        # merge this chunk's top-k with the best so far
        kk = min(k, sims.shape[1])  # the last chunk can be smaller than k
        top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        cand_sim = np.concatenate([best_sim, np.take_along_axis(sims, top, axis=1)], axis=1)
        cand_idx = np.concatenate([best_idx, top + start], axis=1)
        keep = np.argsort(-cand_sim, axis=1)[:, :k]
        best_sim = np.take_along_axis(cand_sim, keep, axis=1)
        best_idx = np.take_along_axis(cand_idx, keep, axis=1)
    return best_idx
