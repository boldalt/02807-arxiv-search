"""e-means (arXiv:2611.09501), implemented from scratch in NumPy (Albert).

The method not taught in the course: mini-batches + an exponential moving
average of each cluster's sum and count; centroid = sum / count.
"""

import numpy as np


def emeans(X: np.ndarray, k: int, n_epochs: int = 2, batch_size: int | None = None,
           alpha0: float | None = None, seed: int = 0):
    """Run e-means on X (n, d).

    Returns the same as lloyd(): centroids (k, d), assign (n,), history (list of dicts).
    """
    # TODO: batch_size and alpha0 from the paper's scaling laws when they are not given
    # TODO: per batch: assign points to the nearest centroid, update the EMA of sum and count
    #       with step size alpha, centroid = sum / count
    # TODO: alpha is cosine-annealed from alpha0 to 0.1 * alpha0
    # TODO: dead clusters are revived by splitting a large cluster
    # TODO: finish with an exact mean over the last epoch
    # TODO: check that batch = all data and alpha = 1 gives exactly one Lloyd step
    # TODO: compare with Faiss' version (faiss/contrib/e_means): run `uv add faiss-cpu`
    # TODO: log loss and time per epoch in history, so it can be plotted against Lloyd
    raise NotImplementedError
