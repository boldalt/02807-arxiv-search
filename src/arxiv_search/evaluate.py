"""Shared evaluation harness: recall@k and timing (Mikkel)."""

import numpy as np


def recall_at_k(found: np.ndarray, gt: np.ndarray) -> float:
    """Share of the true neighbours gt (q, k) that appear in found (q, k), averaged over queries."""
    # TODO: for each query: number of shared indices / k; return the mean
    raise NotImplementedError


def time_search(search_fn, Q: np.ndarray, repeats: int = 3) -> tuple[np.ndarray, float]:
    """Run search_fn(Q) and return (result, ms per query, best of `repeats`)."""
    # TODO: use time.perf_counter; take the best of several runs to reduce noise
    raise NotImplementedError


def davies_bouldin(X: np.ndarray, assign: np.ndarray, centroids: np.ndarray) -> float:
    """Davies-Bouldin index (lower is better). Own implementation (Anton)."""
    # TODO: implement it yourselves, and check against sklearn.metrics.davies_bouldin_score on a small subset
    raise NotImplementedError
