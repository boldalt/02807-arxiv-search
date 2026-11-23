"""Step 1: download the arXiv metadata snapshot from Kaggle.

Usage:  uv run scripts/download.py

The dataset is pinned to version 312 (downloaded 16 Nov 2026), the snapshot the
committed n20000 dev set was made from. Kaggle publishes a new version every week,
and a newer one would change the shuffled order in embed.py, so the subsets made on
HPC would no longer contain n20000.

kagglehub downloads to its cache (~/.cache/kagglehub) and we symlink the
JSON file into data/raw/ so we don't keep two copies (~5 GB unzipped).
If Kaggle asks for credentials, put your API token in ~/.kaggle/kaggle.json
(Kaggle -> Settings -> Create New Token).
To put the cache somewhere else (e.g. scratch storage on HPC), set KAGGLEHUB_CACHE.
"""

from pathlib import Path

import kagglehub

from arxiv_search.data import RAW_DIR

FILENAME = "arxiv-metadata-oai-snapshot.json"
DATASET = "Cornell-University/arxiv/versions/312"  # <owner>/<dataset>/versions/<n>

src = Path(kagglehub.dataset_download(DATASET)) / FILENAME
dst = RAW_DIR / FILENAME
RAW_DIR.mkdir(parents=True, exist_ok=True)
if dst.is_symlink() or dst.exists():
    dst.unlink()
dst.symlink_to(src)
print(f"{dst} -> {src} ({src.stat().st_size / 1e9:.1f} GB)")
