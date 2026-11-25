"""Scaling experiment: one clustering run (n, method, setting, seed) -> one JSON record.

Usage:  uv run scripts/scaling.py --n 100000 --method lloyd --iters 30 --seed 0 --threads 8
        uv run scripts/scaling.py --n 100000 --method emeans --T 5 --seed 0 --threads 8
        uv run scripts/scaling.py --n 20000 --method emeans --T 3 --k 566   (other k)

Loads X for n (data/processed/n{N}/X.npy, or the first N rows of full/X.npy when the
subset has no copy of its own; --n full for all papers), its ground truth if present,
runs scaling.run_one and writes results/scaling/<run_id>.json. k defaults to
floor(sqrt(n)). The thread count is fixed before NumPy is imported, so every run uses
the same number of BLAS threads. The HPC job scripts in hpc/ call this script.
"""

import argparse
import os
import sys
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", required=True, help="subset size, e.g. 100000, or 'full'")
    p.add_argument("--method", required=True, choices=["lloyd", "emeans"])
    p.add_argument("--T", type=int, default=5, help="e-means epochs (default 5)")
    p.add_argument("--iters", type=int, default=30, help="Lloyd iteration cap (default 30)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=None, help="number of clusters (default floor(sqrt(n)))")
    p.add_argument("--threads", type=int, default=None,
                   help="BLAS/OpenMP threads (default: keep the environment's setting)")
    p.add_argument("--nprobe", type=int, default=8, help="IVF lists probed for recall@10 (default 8)")
    p.add_argument("--no-db", action="store_true", help="skip Davies-Bouldin")
    p.add_argument("--out", default=None, help="output folder (default results/scaling)")
    p.add_argument("--skip-existing", action="store_true", help="do nothing if the record already exists")
    return p.parse_args()


def main():
    args = parse_args()
    if args.threads:
        for v in THREAD_VARS:  # must happen before NumPy is imported
            os.environ[v] = str(args.threads)

    import numpy as np

    from arxiv_search import scaling
    from arxiv_search.data import DATA_DIR, dataset_dir, load_ground_truth, load_X

    n_arg = None if args.n == "full" else int(args.n)
    folder = dataset_dir(n_arg)
    out = Path(args.out) if args.out else DATA_DIR.parent / "results" / "scaling"

    X = load_X(n_arg)
    n = len(X)
    k = args.k or int(np.sqrt(n))
    rid = scaling.run_id(n, k, args.method, args.seed, args.T if args.method == "emeans" else None)
    if args.skip_existing and (out / f"{rid}.json").exists():
        print(f"{rid} exists, skipping")
        return

    gt = load_ground_truth(folder) if (folder / "gt_queries.npy").exists() else None
    if gt is None:
        print(f"no ground truth in {folder}: recall is not measured", file=sys.stderr)

    print(f"{rid}: n={n:,} k={k} threads={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    record = scaling.run_one(X, args.method, k, args.seed, n_iter=args.iters, n_epochs=args.T,
                             gt=gt, nprobe=args.nprobe, davies_bouldin=not args.no_db)
    path = scaling.save_record(record, out)
    q = record["quality"]
    print(f"  passes {record['n_passes']}, clustering {record['build_time_s']:.1f} s, "
          f"final MSE {record['final_mse']:.5f}, recall@10 {q.get('recall_at_10', float('nan')):.3f}, "
          f"peak memory {record['env']['peak_memory_mb']:.0f} MB")
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
