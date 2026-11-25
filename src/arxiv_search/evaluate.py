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


def nmi(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Normalised mutual information between a clustering and reference labels (Anton).

    Normalised by the arithmetic mean of the two entropies (scikit-learn's default).
    Labels can be integers or strings. Returns a value in [0, 1], where 1 means the
    clustering matches the labels up to renaming.

    Arguments:
        pred: (n,) array of cluster assignments
        true: (n,) array of reference labels
    Returns:
        float: NMI score (higher is better)
    """
    pred = np.asarray(pred)
    true = np.asarray(true)

    if pred.ndim != 1 or pred.shape != true.shape:
        raise ValueError("pred and true must be 1D arrays of the same length.")

    _, p_idx = np.unique(pred, return_inverse=True)
    _, t_idx = np.unique(true, return_inverse=True)
    n_p = int(p_idx.max()) + 1
    n_t = int(t_idx.max()) + 1

    # Joint distribution from one bincount over (pred, true) pairs
    counts = np.bincount(p_idx * n_t + t_idx, minlength=n_p * n_t).reshape(n_p, n_t)
    p_joint = counts / len(pred)
    p_pred = p_joint.sum(axis=1)
    p_true = p_joint.sum(axis=0)

    nonzero = p_joint > 0
    ratio = p_joint[nonzero] / np.outer(p_pred, p_true)[nonzero]
    mutual_info = float(np.sum(p_joint[nonzero] * np.log(ratio)))

    h_pred = float(-np.sum(p_pred[p_pred > 0] * np.log(p_pred[p_pred > 0])))
    h_true = float(-np.sum(p_true[p_true > 0] * np.log(p_true[p_true > 0])))

    # Both labelings put every point in one group, so they agree trivially
    if h_pred + h_true == 0:
        return 1.0

    return 2 * mutual_info / (h_pred + h_true)
