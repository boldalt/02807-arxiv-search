
"""IVF index: one inverted list per centroid (Mikkel)."""

import numpy as np


def build(X: np.ndarray, centroids: np.ndarray, chunk_size: int = 4096):
    """Put every row of X in the list of its nearest centroid.

    Returns a compact IVF index containing:
        X         : original data matrix
        centroids : cluster centroids
        rows      : row indices sorted by cluster
        offsets   : start/end positions of each inverted list
    """

    X = np.asarray(X, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)

    n, d = X.shape
    n_clusters, centroid_dim = centroids.shape

    if d != centroid_dim:
        raise ValueError("X and centroids must have the same dimension.")

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    # --------------------------------------------------
    # 1. Assign every datapoint to its nearest centroid
    # --------------------------------------------------

    assignments = np.empty(n, dtype=np.int64)

    # nearest centroid in squared Euclidean distance: largest x.c - ||c||^2 / 2
    # (the same rule as lloyd.py; the centroids are not unit length)
    half_c_sq = 0.5 * np.sum(centroids ** 2, axis=1)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)

        X_chunk = X[start:end]

        similarities = X_chunk @ centroids.T - half_c_sq

        assignments[start:end] = np.argmax(
            similarities, axis=1
        )

    # --------------------------------------------------
    # 2. Sort datapoints by cluster assignment
    # --------------------------------------------------

    rows = np.argsort(assignments, kind="stable")

    # Number of datapoints in each cluster
    counts = np.bincount(
        assignments,
        minlength=n_clusters
    )

    # --------------------------------------------------
    # 3. Calculate offsets for inverted lists
    # --------------------------------------------------

    offsets = np.zeros(n_clusters + 1, dtype=np.int64)

    offsets[1:] = np.cumsum(counts)

    # --------------------------------------------------
    # 4. Return compact index
    # --------------------------------------------------

    index = {
        "X": X,
        "centroids": centroids,
        "rows": rows,
        "offsets": offsets,
    }

    return index


def search(index, Q: np.ndarray, k: int = 10, nprobe: int = 8, exclude_indices: np.ndarray = None) -> np.ndarray:
    """Return (q, k) row indices into X.

    Search the nprobe nearest inverted lists and rerank
    candidates using exact dot products.
    """

    X = index["X"]
    centroids = index["centroids"]
    rows = index["rows"]
    offsets = index["offsets"]

    Q = np.asarray(Q, dtype=np.float32)

    if Q.ndim != 2:
        raise ValueError("Q must have shape (n_queries, d).")

    if Q.shape[1] != X.shape[1]:
        raise ValueError("Q and X must have the same dimension.")

    if k < 1:
        raise ValueError("k must be positive.")

    if nprobe < 1:
        raise ValueError("nprobe must be positive.")

    n_queries = len(Q)
    n_clusters = len(centroids)

    # Do not probe more clusters than exist
    nprobe = min(nprobe, n_clusters)

    # Output initialized with -1 for padding
    results = np.full((n_queries, k), -1, dtype=np.int64)

    # --------------------------------------------------
    # 1. Find nearest centroids for each query
    # --------------------------------------------------

    # same nearest-centroid rule as in build()
    centroid_scores = Q @ centroids.T - 0.5 * np.sum(centroids ** 2, axis=1)

    nearest_clusters = np.argpartition(
        -centroid_scores,
        kth=nprobe - 1,
        axis=1
    )[:, :nprobe]

    # --------------------------------------------------
    # 2. Search candidates in selected inverted lists
    # --------------------------------------------------

    for i, query in enumerate(Q):

        candidate_lists = []

        for cluster in nearest_clusters[i]:

            start = offsets[cluster]
            end = offsets[cluster + 1]

            candidate_lists.append(rows[start:end])

        if not candidate_lists:
            continue

        candidates = np.concatenate(candidate_lists)

        # Exclude the query article itself, if indices are provided
        if exclude_indices is not None:
            candidates = candidates[
                candidates != exclude_indices[i]
            ]

        if len(candidates) == 0:
            continue

        # --------------------------------------------------
        # 3. Exact reranking using dot product
        # --------------------------------------------------

        scores = X[candidates] @ query

        # Select the best k candidates
        n_results = min(k, len(candidates))

        best_positions = np.argsort(-scores)[:n_results]

        results[i, :n_results] = candidates[best_positions]

    return results
