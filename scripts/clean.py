"""Step 2: clean the raw metadata into one table.

Usage:  uv run scripts/clean.py [--limit 50000]

Reads data/raw/arxiv-metadata-oai-snapshot.json (one JSON object per line)
and writes data/processed/papers.parquet with columns
    id, title, abstract, categories, primary_category

Cleaning:
  - collapse whitespace/newlines, turn simple LaTeX into plain text
    ($\\alpha$ -> alpha, \\emph{word} -> word)
  - drop withdrawn papers and abstracts under 20 words
  - drop duplicate abstracts (keep the first)
"""

import argparse
import json
import re

import pandas as pd
from tqdm import tqdm

from arxiv_search.data import PROCESSED_DIR, RAW_DIR

MIN_WORDS = 20


def clean_text(s: str) -> str:
    s = re.sub(r"\\(emph|textit|textbf|textrm|mathrm|mathbf|mathcal|cite)\b", "", s)  # formatting commands
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)  # \alpha -> alpha
    s = re.sub(r"[${}^_\\~]", " ", s)  # leftover LaTeX symbols
    return re.sub(r"\s+", " ", s).strip()


def is_withdrawn(abstract: str) -> bool:
    a = abstract.lower()
    return "withdrawn" in a and len(a.split()) < 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only read the first N lines (for testing)")
    args = parser.parse_args()

    rows = []
    with open(RAW_DIR / "arxiv-metadata-oai-snapshot.json") as f:
        for i, line in enumerate(tqdm(f, desc="reading", unit=" papers")):
            if args.limit and i >= args.limit:
                break
            p = json.loads(line)
            abstract = clean_text(p.get("abstract") or "")
            if len(abstract.split()) < MIN_WORDS or is_withdrawn(abstract):
                continue
            categories = (p.get("categories") or "").split()
            if not categories:
                continue
            rows.append({
                "id": p["id"],
                "title": clean_text(p.get("title") or ""),
                "abstract": abstract,
                "categories": " ".join(categories),
                "primary_category": categories[0],
            })

    df = pd.DataFrame(rows)
    n_before = len(df)
    df = df.drop_duplicates("abstract").drop_duplicates("id").reset_index(drop=True)
    print(f"kept {len(df):,} papers (read {i + 1:,}, dropped {n_before - len(df):,} duplicates)")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "papers.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
