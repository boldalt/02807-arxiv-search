"""Step 3b: cut the nested subsets out of the full embedding (no re-embedding).

Usage:  uv run scripts/make_subsets.py                      (100k, 300k, 1M)
        uv run scripts/make_subsets.py --sizes 100000 300000

embed.py without --n writes data/processed/full/ in the same seeded shuffled order it
uses for every n, so subset n is exactly the first n rows of full/. This script slices
X, ids, categories and meta into data/processed/n{N}/, so one GPU embedding run gives
every subset.

Before writing anything it checks that full/ really continues the committed dev set:
full ids[:20000] must equal n20000/ids.npy and full X[:20000] must match n20000/X.npy
(atol 1e-3, since GPU and Apple MPS floats differ slightly). If not, the snapshot or
the cleaning differs from the one n20000 was made with, and it stops.

With --check-only it only runs the nesting check and writes nothing. That is what the
HPC job does: scaling.py and ground_truth.py read subset n straight from the first n
rows of full/X.npy (data.load_X), so the copies are only a convenience for the notebook.

Ground truth is not copied (the queries are drawn per subset): run
scripts/ground_truth.py --n N for each subset afterwards.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from arxiv_search.data import PROCESSED_DIR

DEFAULT_SIZES = [100_000, 300_000, 1_000_000]
CHECK_N = 20_000
ATOL = 1e-3


def check_nesting(full: Path, ref: Path, X_full: np.ndarray, ids_full: np.ndarray) -> bool:
    """True if the first rows of full/ are the reference subset (ids equal, X close)."""
    ids_ref = np.load(ref / "ids.npy")
    X_ref = np.load(ref / "X.npy")
    m = len(ids_ref)
    same_ids = len(ids_full) >= m and np.array_equal(ids_full[:m], ids_ref)
    max_diff = float(np.abs(X_full[:m] - X_ref).max()) if same_ids else float("nan")
    print(f"nesting check against {ref.name}: ids equal {same_ids}, max |X diff| {max_diff:.2e}")
    return bool(same_ids and max_diff <= ATOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--root", type=Path, default=PROCESSED_DIR,
                        help="folder holding full/ and the n*/ folders (default data/processed)")
    parser.add_argument("--check", type=Path, default=None,
                        help="reference subset for the nesting check (default <root>/n20000)")
    parser.add_argument("--skip-check", action="store_true", help="do not compare with the reference subset")
    parser.add_argument("--check-only", action="store_true", help="only run the nesting check, write nothing")
    parser.add_argument("--overwrite", action="store_true", help="replace subsets that already exist")
    args = parser.parse_args()

    full = args.root / "full"
    X = np.load(full / "X.npy", mmap_mode="r")  # memory-mapped: only the sliced rows are read
    ids = np.load(full / "ids.npy")
    categories = np.load(full / "categories.npy")
    print(f"full: {len(ids):,} papers, X {X.shape}")

    if not args.skip_check:
        ref = args.check or args.root / f"n{CHECK_N}"
        if not check_nesting(full, ref, X, ids):
            sys.exit("full/ does not start with the reference subset: wrong snapshot or cleaning? Nothing written.")
    if args.check_only:
        return

    meta = pq.read_table(full / "meta.parquet")
    for n in sorted(args.sizes):
        if n > len(ids):
            print(f"n{n}: larger than full ({len(ids):,}), skipped")
            continue
        out = args.root / f"n{n}"
        if (out / "X.npy").exists() and not args.overwrite:
            print(f"{out} exists, skipped (use --overwrite to replace)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "X.npy", np.ascontiguousarray(X[:n]))
        np.save(out / "ids.npy", ids[:n])
        np.save(out / "categories.npy", categories[:n])
        pq.write_table(meta.slice(0, n), out / "meta.parquet")
        print(f"wrote {out}  ({n:,} rows)")


if __name__ == "__main__":
    main()
