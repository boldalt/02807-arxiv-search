"""Step 4: exact top-10 neighbours for a set of query papers (brute force).

Usage:  uv run scripts/ground_truth.py --n 20000 [--queries 5000]

Queries are random papers from X itself; each query's own row is excluded.
The search itself is in src/arxiv_search/brute_force.py.

X comes from data.load_X, so a subset without its own X.npy uses the first n rows of
full/X.npy. Writes gt_queries.npy (q,) and gt_neighbors.npy (q, 10) into the subset's
folder (data/processed/n{N}/, created if missing).
"""

import argparse
import time

import numpy as np

from arxiv_search import brute_force
from arxiv_search.data import dataset_dir, load_X

K = 10
SEED = 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="which subset (default: full)")
    parser.add_argument("--queries", type=int, default=5000)
    args = parser.parse_args()

    folder = dataset_dir(args.n)
    X = load_X(args.n)
    q_idx = np.random.default_rng(SEED).choice(len(X), size=args.queries, replace=False)

    t0 = time.perf_counter()
    neighbors = brute_force.search(X, X[q_idx], k=K, exclude=q_idx)
    elapsed = time.perf_counter() - t0

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "gt_queries.npy", q_idx)
    np.save(folder / "gt_neighbors.npy", neighbors)
    print(f"brute force: {len(q_idx):,} queries over {len(X):,} papers in {elapsed:.1f}s "
          f"({1000 * elapsed / len(q_idx):.2f} ms/query)")
    print(f"wrote {folder}/gt_queries.npy, gt_neighbors.npy")


if __name__ == "__main__":
    main()
