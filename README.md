# 02807 – Similar arXiv papers: IVF (Lloyd / e-means) vs. LSH

DTU 02807 Computational Tools for Data Science, autumn 2026 ([course page](https://courses.compute.dtu.dk/02807/2026/)).

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync
```

This creates `.venv/` with Python 3.12 and all packages. Run everything with `uv run ...`.

To reproduce the report's results, open `notebooks/02807_arxiv_search.ipynb` with the `.venv` kernel and run all cells, or run

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/02807_arxiv_search.ipynb --output-dir /tmp
```

It uses the committed 20k dev set and the HPC records in `results/scaling/`, so nothing has to be downloaded.

## Data pipeline

| Step | Command | Output |
|---|---|---|
| 1. Download (1.9 GB zip, 5.7 GB unzipped) | `uv run scripts/download.py` | `data/raw/arxiv-metadata-oai-snapshot.json` |
| 2. Clean | `uv run scripts/clean.py` | `data/processed/papers.parquet`, `cleaning_stats.json` |
| 3. Embed | `uv run scripts/embed.py --n 20000` | `data/processed/n20000/{X,ids,categories}.npy`, `meta.parquet` |
| 4. Ground truth | `uv run scripts/ground_truth.py --n 20000` | `data/processed/n20000/gt_{queries,neighbors}.npy` |
| 3b. Subsets from `full/` (HPC) | `uv run scripts/make_subsets.py` | `data/processed/n{100000,300000,1000000}/` |
| 5. Scaling run (HPC) | `uv run scripts/scaling.py --n 100000 --method emeans --T 5` | `results/scaling/<run_id>.json` |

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
  cleaning.py       text cleaning rules (used by scripts/clean.py)
  brute_force.py    exact search: ground truth and baseline
  lloyd.py          Lloyd's k-means (Mikkel)
  emeans.py         e-means (Albert)
  ivf.py            IVF index (Mikkel)
  lsh.py            random-hyperplane LSH (Anton)
  evaluate.py       recall@k, timing, k-means loss, Davies-Bouldin (Mikkel and Anton)
  scaling.py        scaling experiment: one run -> one JSON record, loading, time-to-target (Mathias)
  scaling_plots.py  figures for the scaling experiment (Mathias)
scripts/            data pipeline, run in order
hpc/                LSF job scripts for DTU HPC (see hpc/README.md)
results/scaling/    one JSON file per scaling run (small, kept in git)
notebooks/          02807_arxiv_search.ipynb = the appendix notebook (runs in about 3 minutes on a laptop)
data/               not in git, except data/processed/n20000/ (the dev set) and cleaning_stats.json
```

Write code in the modules and only call it from the notebook. That way four people can work at once without merge conflicts in the `.ipynb` file.
Indexes implement `build(X, ...) -> index` and `search(index, Q, k, ...) -> row indices into X`.
