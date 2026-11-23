"""Shared evaluation harness: recall@k, timing, k-means loss and Davies-Bouldin (Mikkel)."""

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


def kmeans_loss(X: np.ndarray, C: np.ndarray, chunk_size: int = 4096) -> float:
    """Sum of squared distances from each point to its nearest centroid.

    Used by both lloyd() and emeans(), so their losses are measured the same way.
    Nearest centroid = largest x.c - ||c||^2 / 2 (same rule as lloyd.py and ivf.py).
    Done in chunks so the (n, k) score matrix never has to fit in RAM at once.
    """
    half_c_sq = 0.5 * np.sum(C ** 2, axis=1)
    total = 0.0
    for start in range(0, len(X), chunk_size):
        x = X[start : start + chunk_size]
        labels = np.argmax(x @ C.T - half_c_sq, axis=1)
        total += float(np.sum((x - C[labels]) ** 2, dtype=np.float64))
    return total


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
    """
    Davies-Bouldin index (Anton).

    Arguments:
        X: (n, d) array of data points
        assign: (n,) array of cluster assignments (0 to k-1)
        centroids: (k, d) array of cluster centroids
    Returns:
        float: Davies-Bouldin score (lower is better)
    """
    X = np.asarray(X, dtype=np.float32)
    assign = np.asarray(assign, dtype=np.int64)
    centroids = np.asarray(centroids, dtype=np.float32)
    
    n, d = X.shape
    k = len(centroids)

    ########################################################################################################
    # Compute average radius per cluster where r_i = mean distance from points to centroid
    r = np.zeros(k, dtype=np.float32)
    
    for cluster_idx in range(k):
        mask = assign == cluster_idx
        if np.sum(mask) == 0:
            # Empty cluster: set r_i = 0 (avoid division by zero)
            r[cluster_idx] = 0.0
        else:
            # Average distance from points in cluster to its centroid
            distances = np.linalg.norm(X[mask] - centroids[cluster_idx], axis=1)
            r[cluster_idx] = np.mean(distances)
    
    ########################################################################################################
    # Compute euclidean distance between all pairs of centroids
    d_centroids = np.zeros((k, k), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            if i != j:
                d_centroids[i, j] = np.linalg.norm(centroids[i] - centroids[j])
    
    ########################################################################################################
    # Compute Davies-Bouldin index
    db_values = []
    
    for i in range(k):
        max_ratio = 0.0
        for j in range(k):
            if i != j:
                # Avoid division by zero
                if d_centroids[i, j] > 1e-10:
                    ratio = (r[i] + r[j]) / d_centroids[i, j]
                    max_ratio = max(max_ratio, ratio)
        db_values.append(max_ratio)
    
    # Return mean of max ratios
    db_score = float(np.mean(db_values)) if db_values else 0.0
    
    return db_score
