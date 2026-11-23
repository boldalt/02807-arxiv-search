"""Lloyd's k-means, implemented from scratch in NumPy (Mikkel)."""

import numpy as np



    # TODO: initialisation, e.g. k random points (k-means++ is optional, but justify the choice)
    # TODO: assignment step: nearest centroid. X is normalised, so use argmax(X @ C.T)
    #       and do it in chunks so the (n, k) matrix never has to fit in RAM at once
    # TODO: update step: mean per cluster (np.add.at or np.bincount)
    # TODO: empty clusters: handle them and describe how in the report
    # TODO: log loss (sum of squared distances) and time per iteration in history

"""Lloyd's k-means, implemented from scratch in NumPy (Mikkel)."""

import time
import numpy as np


def lloyd(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 0, chunk_size: int = 4096):
    """Run Lloyd's algorithm on X (n, d).

    X is assumed to contain L2-normalised embeddings.

    Returns
    -------
    centroids : (k, d) float32
    assign    : (n,) int, cluster assignment of each row
    history   : list of dicts containing iter, loss and time_s
    """

    # Convert input to float32
    X = np.asarray(X, dtype=np.float32)

    n, d = X.shape

    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n.")

    if n_iter < 1:
        raise ValueError("n_iter must be at least 1.")

    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")

    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 1. Initialisation: choose k random data points
    # --------------------------------------------------

    indices = rng.choice(n, size=k, replace=False)
    centroids = X[indices].copy()

    history = []
    previous_assign = None

    # --------------------------------------------------
    # 2. Lloyd iterations
    # --------------------------------------------------

    for iteration in range(n_iter):

        start_time = time.perf_counter()

        # Assignment step
        assign = np.empty(n, dtype=np.int64)
        best_similarity = np.empty(n, dtype=np.float32)

        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2. ||x||^2 is the same for every centroid, so the
        # nearest centroid is the one with the largest x.c - ||c||^2 / 2. The centroids are means
        # of unit vectors and therefore shorter than 1, so the ||c||^2 term matters.
        half_c_sq = 0.5 * np.sum(centroids ** 2, axis=1)

        for start in range(0, n, chunk_size):

            end = min(start + chunk_size, n)

            X_chunk = X[start:end]

            # Score per centroid; larger = nearer (squared Euclidean distance)
            similarities = X_chunk @ centroids.T - half_c_sq

            # Assign each point to its nearest centroid
            assign[start:end] = np.argmax(similarities, axis=1)

            best_similarity[start:end] = np.max(
                similarities, axis=1
            )

        # --------------------------------------------------
        # 3. Update step: calculate cluster means
        # --------------------------------------------------

        sums = np.zeros((k, d), dtype=np.float64)

        np.add.at(sums, assign, X)

        counts = np.bincount(assign, minlength=k)

        # Calculate new centroids
        new_centroids = centroids.copy()

        non_empty = counts > 0

        new_centroids[non_empty] = (
            sums[non_empty] / counts[non_empty, None]
        )

        # --------------------------------------------------
        # 4. Handle empty clusters
        # --------------------------------------------------

        empty_clusters = np.where(counts == 0)[0]

        if len(empty_clusters) > 0:

            # Find points with lowest similarity to their
            # assigned centroid (farthest points).
            farthest_points = np.argsort(best_similarity)

            # Use distinct points to reinitialise empty clusters
            for cluster, point_idx in zip(
                empty_clusters, farthest_points
            ):
                new_centroids[cluster] = X[point_idx]

        centroids = new_centroids.astype(np.float32)

        # --------------------------------------------------
        # 5. Calculate squared Euclidean loss
        # --------------------------------------------------

        loss = 0.0

        for start in range(0, n, chunk_size):

            end = min(start + chunk_size, n)

            X_chunk = X[start:end]
            assigned_centroids = centroids[assign[start:end]]

            # ||x - c||^2 = ||x||^2 + ||c||^2 - 2*x.T*c
            x_norm = np.sum(X_chunk ** 2, axis=1)
            c_norm = np.sum(assigned_centroids ** 2, axis=1)

            dot_product = np.sum(
                X_chunk * assigned_centroids, axis=1
            )

            distances = x_norm + c_norm - 2 * dot_product

            loss += np.sum(np.maximum(distances, 0))

        elapsed = time.perf_counter() - start_time

        history.append({
            "iter": iteration + 1,
            "loss": float(loss),
            "time_s": float(elapsed),
        })

        # --------------------------------------------------
        # 6. Check convergence
        # --------------------------------------------------

        if previous_assign is not None:
            if np.array_equal(assign, previous_assign):
                break

        previous_assign = assign.copy()

    return centroids, assign, history
