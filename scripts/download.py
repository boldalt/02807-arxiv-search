"""Step 1: download the arXiv metadata snapshot from Kaggle.

Usage:  uv run scripts/download.py

kagglehub downloads to its cache (~/.cache/kagglehub) and we symlink the
JSON file into data/raw/ so we don't keep two copies (~5 GB unzipped).
If Kaggle asks for credentials, put your API token in ~/.kaggle/kaggle.json
(Kaggle -> Settings -> Create New Token).
"""

from pathlib import Path

import kagglehub

from arxiv_search.data import RAW_DIR

FILENAME = "arxiv-metadata-oai-snapshot.json"

src = Path(kagglehub.dataset_download("Cornell-University/arxiv")) / FILENAME
dst = RAW_DIR / FILENAME
RAW_DIR.mkdir(parents=True, exist_ok=True)
if dst.is_symlink() or dst.exists():
    dst.unlink()
dst.symlink_to(src)
print(f"{dst} -> {src} ({src.stat().st_size / 1e9:.1f} GB)")
