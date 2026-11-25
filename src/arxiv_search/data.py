"""Loading the shared data files.

Every dataset lives in its own folder, e.g. data/processed/n20000/, with:
    X.npy           float32 (n, 384), L2-normalised embeddings
    ids.npy         arXiv ids (str), row i of X belongs to ids[i]
    categories.npy  primary arXiv category (str), e.g. "cs.LG"
    gt_queries.npy  int (q,)     row indices into X used as queries
    gt_neighbors.npy int (q, 10) exact top-10 neighbours (query itself excluded)
    meta.parquet    id, title, abstract, categories for the same rows as X

data/processed/cleaning_stats.json holds what scripts/clean.py removed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def dataset_dir(n: int | None) -> Path:
    """Folder for a subset of size n (None = all papers)."""
    return PROCESSED_DIR / ("full" if n is None else f"n{n}")


def load_X(n: int | None) -> np.ndarray:
    """X for subset n (None = all papers).

    Uses the subset's own X.npy if it has one. Otherwise subset n is the first n rows of
    full/X.npy (embed.py writes every n in the same shuffled order, see make_subsets.py),
    read through a memory map so only those rows are loaded. On HPC this means the
    subsets need no copies of X on disk, only their ground truth files.
    """
    own = dataset_dir(n) / "X.npy"
    if own.exists():
        return np.load(own)
    X_full = np.load(dataset_dir(None) / "X.npy", mmap_mode="r")
    if n > len(X_full):
        raise ValueError(f"n={n:,} is larger than full/ ({len(X_full):,} rows)")
    return np.ascontiguousarray(X_full[:n])


def load_dataset(folder: str | Path):
    """Return X, ids, categories."""
    folder = Path(folder)
    X = np.load(folder / "X.npy")
    ids = np.load(folder / "ids.npy")
    categories = np.load(folder / "categories.npy")
    return X, ids, categories


def load_ground_truth(folder: str | Path):
    """Return query row indices and their exact top-10 neighbours."""
    folder = Path(folder)
    return np.load(folder / "gt_queries.npy"), np.load(folder / "gt_neighbors.npy")


def load_meta(folder: str | Path) -> pd.DataFrame:
    """Return id, title, abstract, categories, in the same row order as X."""
    return pd.read_parquet(Path(folder) / "meta.parquet")


def load_cleaning_stats() -> dict:
    """Return the counts and examples written by scripts/clean.py."""
    return json.loads((PROCESSED_DIR / "cleaning_stats.json").read_text())
