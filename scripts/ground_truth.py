"""Step 4: exact top-10 neighbours for a set of query papers (brute force).

Usage:  uv run scripts/ground_truth.py --n 20000 [--queries 5000]

Queries are random papers from X itself; each query's own row is excluded.
Since X is normalised, similarity = X @ q. We go through X in chunks so the
(queries x n) similarity matrix never has to fit in memory at once.

Writes gt_queries.npy (q,) and gt_neighbors.npy (q, 10) next to X.npy.
"""

import argparse
import time

import numpy as np

from arxiv_search.data import dataset_dir, load_dataset

K = 10
SEED = 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="which subset (default: full)")
    parser.add_argument("--queries", type=int, default=5000)
    parser.add_argument("--chunk", type=int, default=100_000, help="rows of X per chunk")
    args = parser.parse_args()

    folder = dataset_dir(args.n)
    X, _, _ = load_dataset(folder)
    q_idx = np.random.default_rng(SEED).choice(len(X), size=args.queries, replace=False)
    Q = X[q_idx]

    t0 = time.perf_counter()
    best_sim = np.full((len(Q), K), -np.inf, dtype=np.float32)
    best_idx = np.zeros((len(Q), K), dtype=np.int64)
    for start in range(0, len(X), args.chunk):
        sims = Q @ X[start : start + args.chunk].T  # (q, chunk)
        # exclude each query's own row if it is in this chunk
        local = q_idx - start
        mask = (local >= 0) & (local < sims.shape[1])
        sims[np.flatnonzero(mask), local[mask]] = -np.inf
        # merge this chunk's top-K with the best so far
        k = min(K, sims.shape[1])  # the last chunk can be smaller than K
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        cand_sim = np.concatenate([best_sim, np.take_along_axis(sims, top, axis=1)], axis=1)
        cand_idx = np.concatenate([best_idx, top + start], axis=1)
        keep = np.argsort(-cand_sim, axis=1)[:, :K]
        best_sim = np.take_along_axis(cand_sim, keep, axis=1)
        best_idx = np.take_along_axis(cand_idx, keep, axis=1)
    elapsed = time.perf_counter() - t0

    np.save(folder / "gt_queries.npy", q_idx)
    np.save(folder / "gt_neighbors.npy", best_idx)
    print(f"brute force: {len(Q):,} queries over {len(X):,} papers in {elapsed:.1f}s "
          f"({1000 * elapsed / len(Q):.2f} ms/query)")
    print(f"wrote {folder}/gt_queries.npy, gt_neighbors.npy")


if __name__ == "__main__":
    main()
