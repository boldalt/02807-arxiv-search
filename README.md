# 02807 – Similar arXiv papers: IVF (Lloyd / e-means) vs. LSH

DTU 02807 Computational Tools for Data Science, autumn 2026 ([course page](https://courses.compute.dtu.dk/02807/2026/)).

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync
```

This creates `.venv/` with Python 3.12 and all packages. Run everything with `uv run ...`.

## Data pipeline

| Step | Command | Output |
|---|---|---|
| 1. Download (~1.5 GB zip, ~5 GB unzipped) | `uv run scripts/download.py` | `data/raw/arxiv-metadata-oai-snapshot.json` |
| 2. Clean | `uv run scripts/clean.py` | `data/processed/papers.parquet` |
| 3. Embed | `uv run scripts/embed.py --n 20000` | `data/processed/n20000/{X,ids,categories}.npy` |
| 4. Ground truth | `uv run scripts/ground_truth.py --n 20000` | `data/processed/n20000/gt_{queries,neighbors}.npy` |

- Step 1 may need a Kaggle API token in `~/.kaggle/kaggle.json`.
- Step 2: use `--limit 50000` for a quick test run.
- Step 3: subsets are nested (`n20000` ⊂ `n300000` ⊂ …). Leave out `--n` to embed every paper. This step is slow on a CPU, so use DTU HPC for the large runs.

Load the data in code or notebooks like this:

```python
from arxiv_search.data import dataset_dir, load_dataset, load_ground_truth
X, ids, categories = load_dataset(dataset_dir(20000))
q_idx, gt = load_ground_truth(dataset_dir(20000))   # X[q_idx[i]] has true neighbours gt[i]
```

## Repo layout

```
src/arxiv_search/   shared code (import as arxiv_search.*)
  data.py           paths + loading of the shared files
scripts/            data pipeline, run in order
notebooks/          experiments + the final notebook for the appendix
report/             report and figures
data/               not in git (raw/ and processed/)
```

Planned modules in `src/arxiv_search/`: `lloyd.py`, `emeans.py`, `ivf.py`, `lsh.py`, `evaluate.py`.
Every method implements `build(X) -> index` and `search(index, Q, k) -> ids`.
