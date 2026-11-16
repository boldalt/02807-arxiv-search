"""Step 2: clean the raw metadata into one table.

Usage:  uv run scripts/clean.py [--limit 50000]

Reads data/raw/arxiv-metadata-oai-snapshot.json (one JSON object per line) and writes
    data/processed/papers.parquet      id, title, abstract, categories, primary_category
    data/processed/cleaning_stats.json how many papers each rule removed + a few
                                       before/after examples (small, kept in git)

Cleaning (rules in src/arxiv_search/cleaning.py):
  - collapse whitespace/newlines, turn simple LaTeX into plain text
  - drop abstracts under 20 words, withdrawn papers and papers without a category
  - drop duplicate abstracts and duplicate ids (keep the first)

Papers are written in chunks, and for duplicates we only remember a hash of each
abstract, so memory stays low (well under 1 GB) even for all 3M+ papers.
"""

import argparse
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from arxiv_search.cleaning import MIN_WORDS, clean_text, is_withdrawn
from arxiv_search.data import PROCESSED_DIR, RAW_DIR

COLUMNS = ["id", "title", "abstract", "categories", "primary_category"]
CHUNK = 100_000
N_EXAMPLES = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only read the first N lines (for testing)")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "papers.parquet"
    schema = pa.schema([(c, pa.string()) for c in COLUMNS])
    writer = pq.ParquetWriter(out, schema)
    chunk = {c: [] for c in COLUMNS}

    def flush():
        writer.write_table(pa.table(chunk, schema=schema))
        for c in COLUMNS:
            chunk[c].clear()

    removed = {"too_short": 0, "withdrawn": 0, "no_category": 0, "duplicate_abstract": 0, "duplicate_id": 0}
    seen_abstracts, seen_ids = set(), set()
    examples, kept = [], 0
    with open(RAW_DIR / "arxiv-metadata-oai-snapshot.json") as f:
        for i, line in enumerate(tqdm(f, desc="reading", unit=" papers")):
            if args.limit and i >= args.limit:
                break
            p = json.loads(line)
            raw = p.get("abstract") or ""
            abstract = clean_text(raw)
            categories = (p.get("categories") or "").split()
            if len(abstract.split()) < MIN_WORDS:
                removed["too_short"] += 1
                continue
            if is_withdrawn(abstract):
                removed["withdrawn"] += 1
                continue
            if not categories:
                removed["no_category"] += 1
                continue
            h = hashlib.md5(abstract.encode()).digest()
            if h in seen_abstracts:
                removed["duplicate_abstract"] += 1
                continue
            seen_abstracts.add(h)
            if p["id"] in seen_ids:
                removed["duplicate_id"] += 1
                continue
            seen_ids.add(p["id"])
            if len(examples) < N_EXAMPLES and "$" in raw:
                examples.append({"id": p["id"], "before": raw, "after": abstract})

            for c, v in zip(COLUMNS, [p["id"], clean_text(p.get("title") or ""), abstract,
                                      " ".join(categories), categories[0]]):
                chunk[c].append(v)
            kept += 1
            if len(chunk["id"]) >= CHUNK:
                flush()
    flush()
    writer.close()

    stats = {"read": i + 1, "kept": kept, "removed": removed, "examples": examples}
    print(json.dumps({k: v for k, v in stats.items() if k != "examples"}, indent=2))
    (PROCESSED_DIR / "cleaning_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {out} and cleaning_stats.json")


if __name__ == "__main__":
    main()
