"""LSH with random hyperplanes and banding (Anton)."""

import numpy as np


def build(X: np.ndarray, n_bands: int, rows: int, seed: int = 0):
    """Hash every row of X into n_bands buckets. Returns the index."""
    # TODO: draw n_bands * rows random hyperplanes (normally distributed, d = 384)
    # TODO: bit = sign of X @ hyperplane; split the bits into bands of `rows` bits each
    # TODO: one hash table per band: bucket key -> row indices
    raise NotImplementedError


def search(index, Q: np.ndarray, k: int = 10) -> np.ndarray:
    """Return (q, k) row indices into X: candidates sharing a bucket, re-ranked exactly."""
    # TODO: hash the queries with the same hyperplanes
    # TODO: candidates = the union of buckets across bands
    # TODO: re-rank the candidates exactly with the dot product; pad with -1 if there are fewer than k
    raise NotImplementedError
