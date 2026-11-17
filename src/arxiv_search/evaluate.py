
"""Shared evaluation harness: recall@k and timing (Mikkel)."""

import time
import numpy as np


def recall_at_k(found: np.ndarray, gt: np.ndarray) -> float:
    """Share of true neighbours appearing in found, averaged over queries."""

    found = np.asarray(found)
    gt = np.asarray(gt)

    if found.ndim != 2 or gt.ndim != 2:
        raise ValueError("found and gt must be 2D arrays.")

    if found.shape[0] != gt.shape[0]:
        raise ValueError("found and gt must have the same number of queries.")

    if gt.shape[1] == 0:
        raise ValueError("Ground truth must contain at least one neighbour.")

    recalls = []

    for i in range(len(gt)):

        # Ignore padding values (-1) in the search results
        valid_found = found[i][found[i] != -1]

        # Count how many true neighbours were found
        matches = np.isin(gt[i], valid_found).sum()

        # Recall for this query
        recall = matches / gt.shape[1]

        recalls.append(recall)

    return float(np.mean(recalls))


def time_search(
    search_fn,
    Q: np.ndarray,
    repeats: int = 3
) -> tuple[np.ndarray, float]:
    """Run search_fn(Q) and return (best result, best ms per query)."""

    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    if len(Q) == 0:
        raise ValueError("Q must contain at least one query.")

    best_time = float("inf")
    best_result = None

    for _ in range(repeats):

        start = time.perf_counter()

        result = search_fn(Q)

        elapsed = time.perf_counter() - start

        if elapsed < best_time:
            best_time = elapsed
            best_result = result

    ms_per_query = (best_time / len(Q)) * 1000

    return best_result, float(ms_per_query)


def davies_bouldin(X: np.ndarray, assign: np.ndarray, centroids: np.ndarray) -> float:
    """Davies-Bouldin index (lower is better). Own implementation (Anton)."""
    # TODO: implement it yourselves, and check against sklearn.metrics.davies_bouldin_score on a small subset
    raise NotImplementedError
