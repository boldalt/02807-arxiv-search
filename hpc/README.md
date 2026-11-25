# Running the scaling experiment on DTU HPC

LSF job scripts for the data pipeline and the Lloyd vs e-means scaling grid. Every job
is submitted **from the repo root** on a login node and runs on the queues; never run the
heavy steps on the login node itself.

| File | What it does | Queue |
|---|---|---|
| `common.sh` | shared setup: activate `.venv`, pin BLAS threads to the cores reserved | – |
| `download_clean.lsf` | Kaggle snapshot version 312 → `papers.parquet` | `hpc` |
| `check_clean.sh` | checks the cleaned count is 3,235,742 (version 312), then deletes the raw download | `hpc` |
| `embed_full.lsf` | embeds all papers → `data/processed/full/` | `gpua100` (1 GPU) |
| `subsets_gt.lsf` | nesting check + ground truth for 100k, 300k, 1M and `full` (no copies of X) | `hpc` |
| `scaling.lsf` | one scaling run (settings via environment variables) | `hpc` |
| `submit_scaling.sh` | submits `smoke`, `grid` or `kcheck` as one job per run | – |

## One-time setup (login node)

The repo is private, so HPC cannot clone it without a GitHub login. Copy it from the laptop instead (run on the laptop, from the repo root):

```bash
rsync -az --exclude .venv/ --exclude __pycache__/ ./ dtu-hpc:02807-arxiv-search/
```

Then on HPC:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # only if ~/.local/bin/uv is missing
cd ~/02807-arxiv-search && ~/.local/bin/uv sync --frozen   # .venv is about 10 GB (torch + CUDA 13)
```

No Kaggle token is needed: kagglehub downloads public datasets without one.

**Memory rule at DTU:** `-M` (kill limit) may be at most 1 GB above `rusage[mem=…]`; both are per core. For large requests (GPU queues, and about 10 GB per core or more) it may be at most 5 % above. Otherwise `bsub` refuses the job.

**GPU:** the locked PyTorch is built for CUDA 13, which no longer supports V100 (`gpuv100`), so the embedding job uses `gpua100`.

**Disk:** the home quota is 30 GB and is shared with everything else in your home folder (it filled up on 24 Nov and stopped the subsets job). Keep the project small:
- The download (about 7 GB) and `papers.parquet` (2 GB) are only needed to embed. `check_clean.sh` deletes the download; delete `papers.parquet` once `full/X.npy` exists.
- `full/X.npy` (5 GB) is the only big file the scaling runs need. Subsets are read as its first n rows, so no copies are made (`make_subsets.py` without `--check-only` would add about 3 GB).
- `full/meta.parquet` (2 GB) is only for looking up titles; delete it on HPC.
- `.venv` is about 10 GB, of which torch, triton and the CUDA libraries are about 7.5 GB and only needed by the embedding job. After embedding, remove them:
  `~/.local/bin/uv pip uninstall torch triton sentence-transformers transformers $(~/.local/bin/uv pip list | awk '/^nvidia-/{print $1}')`
  (`uv sync --frozen` puts them back if you need to embed again).
- Clear the uv cache with `~/.local/bin/uv cache clean`.

That leaves about 6 GB for the scaling grid (X, ids/categories, ground truth and a 2 GB `.venv`).

## Order of jobs

Check each job's log in `hpc/logs/` before submitting the next (`bstat` shows running jobs).

```bash
mkdir -p hpc/logs
bsub < hpc/download_clean.lsf
bsub -w "done(<job id>)" bash hpc/check_clean.sh   # or run it by hand after the first job
bsub < hpc/embed_full.lsf          # after the check has passed
bsub < hpc/subsets_gt.lsf          # after embedding; stops if full/ does not continue n20000
bash hpc/submit_scaling.sh smoke   # 100k: one Lloyd and one e-means job
bash hpc/submit_scaling.sh grid    # the full grid, 76 jobs (runs already done are skipped)
bash hpc/submit_scaling.sh kcheck  # optional: k = 4*sqrt(n) at 300k
```

- To keep every timing on the same CPU model, look at `nodestat -F hpc`, then pass the model, e.g. `CPU_MODEL=XeonGold6226R bash hpc/submit_scaling.sh grid` (28 nodes with 32 cores; checked 23 Nov). Every record also stores its host and CPU, so mixed hardware can be spotted afterwards.
- `DRY=1 bash hpc/submit_scaling.sh grid` prints the `bsub` commands without submitting.

Results land in `results/scaling/<run_id>.json` (one small file per run). Copy them to the laptop and commit them there; the HPC clone never commits or pushes:

```bash
rsync -av dtu-hpc:02807-arxiv-search/results/scaling/ results/scaling/
```
