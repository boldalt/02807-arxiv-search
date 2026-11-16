"""IVF index: one inverted list per centroid (Mikkel)."""

import numpy as np


def build(X: np.ndarray, centroids: np.ndarray):
    """Put every row of X in the list of its nearest centroid. Returns the index."""
    # TODO: assign each row to its nearest centroid (in chunks)
    # TODO: store the lists compactly, e.g. rows sorted by cluster + start offsets,
    #       instead of a Python list of arrays
    raise NotImplementedError


def search(index, Q: np.ndarray, k: int = 10, nprobe: int = 8) -> np.ndarray:
    """Return (q, k) row indices into X: the k best among the nprobe nearest lists."""
    # TODO: find the nprobe nearest centroids for each query
    # TODO: collect the candidates from those lists and re-rank them exactly with the dot product
    # TODO: if there are fewer than k candidates, pad with -1
    raise NotImplementedError
