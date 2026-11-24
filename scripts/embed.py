"""Step 3: embed a subset of papers with all-MiniLM-L6-v2.

Usage:  uv run scripts/embed.py --n 20000     (dev set)
        uv run scripts/embed.py --n 300000
        uv run scripts/embed.py               (all papers)

Papers are shuffled once with a fixed seed and the first n are taken, so the
subsets are nested: n20000 is contained in n300000, and so on.
Text = title + ". " + abstract. Embeddings are L2-normalised, so cosine
similarity is a plain dot product.

Writes data/processed/n{N}/X.npy, ids.npy, categories.npy and meta.parquet
(id, title, abstract, categories of the same rows, for looking up titles).
"""

import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from arxiv_search.data import PROCESSED_DIR, dataset_dir

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="number of papers (default: all)")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    # sample in Arrow first: converting all 3M+ abstracts to pandas costs many GB of RAM
    table = pq.read_table(PROCESSED_DIR / "papers.parquet")
    # all abstracts together are more than 2 GB of text, more than Arrow's plain string
    # type can hold in one array, so take() would fail on the full set: use large_string
    table = table.cast(pa.schema([(f.name, pa.large_string()) for f in table.schema]))
    order = np.random.default_rng(SEED).permutation(table.num_rows)
    df = table.take(order[: args.n]).to_pandas()
    del table
    texts = (df["title"] + ". " + df["abstract"]).tolist()

    model = SentenceTransformer(MODEL)  # picks GPU / Apple MPS automatically if available
    print(f"embedding {len(texts):,} papers on {model.device}")
    t0 = time.perf_counter()
    X = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    elapsed = time.perf_counter() - t0

    out = dataset_dir(args.n)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "ids.npy", df["id"].to_numpy(dtype=str))
    np.save(out / "categories.npy", df["primary_category"].to_numpy(dtype=str))
    df.drop(columns="primary_category").to_parquet(out / "meta.parquet", index=False)
    print(f"embedded in {elapsed:.0f}s ({len(texts) / elapsed:.0f} papers/s)")
    print(f"wrote {out}  X shape {X.shape}")


if __name__ == "__main__":
    main()
