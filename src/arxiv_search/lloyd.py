"""Lloyd's k-means, implemented from scratch in NumPy (Mikkel)."""

import numpy as np


def lloyd(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 0):
    """Run Lloyd's algorithm on X (n, d).

    Returns
        centroids  (k, d) float32
        assign     (n,)   int, the cluster of each row
        history    list of dicts per iteration: {"iter", "loss", "time_s"}
    """
    # TODO: initialisation, e.g. k random points (k-means++ is optional, but justify the choice)
    # TODO: assignment step: nearest centroid. X is normalised, so use argmax(X @ C.T)
    #       and do it in chunks so the (n, k) matrix never has to fit in RAM at once
    # TODO: update step: mean per cluster (np.add.at or np.bincount)
    # TODO: empty clusters: handle them and describe how in the report
    # TODO: log loss (sum of squared distances) and time per iteration in history
    raise NotImplementedError
