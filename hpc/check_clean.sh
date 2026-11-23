#!/bin/bash
# After download+clean (data step 2b), check the snapshot is version 312
# (same number of kept papers as the committed cleaning_stats.json), then delete the raw
# download to save home-folder space. Exit 1 (so dependent jobs never start) if it differs.
set -euo pipefail
cd "${LS_SUBCWD:-$PWD}"
kept=$(python3 -c "import json; print(json.load(open(\"data/processed/cleaning_stats.json\"))[\"kept\"])")
echo "kept papers: $kept (expected 3235742 for version 312)"
ls -la data/processed/papers.parquet
if [ "$kept" != "3235742" ]; then echo "MISMATCH: not deleting anything" >&2; exit 1; fi
du -sh data/kagglehub data/raw 2>/dev/null || true
rm -rf data/kagglehub data/raw/arxiv-metadata-oai-snapshot.json
echo "raw download deleted; home now $(du -xsh ~ | cut -f1)"
