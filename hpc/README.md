# Running the scaling experiment on DTU HPC

LSF job scripts for the data pipeline and the Lloyd vs e-means scaling grid. Every job
is submitted **from the repo root** on a login node and runs on the queues; never run the
heavy steps on the login node itself.

| File | What it does | Queue |
|---|---|---|
| `common.sh` | shared setup: activate `.venv`, pin BLAS threads to the cores reserved | – |
| `download_clean.lsf` | Kaggle snapshot version 312 → `papers.parquet` | `hpc` |
| `embed_full.lsf` | embeds all papers → `data/processed/full/` | `gpuv100` (1 GPU) |
| `subsets_gt.lsf` | `n100000/`, `n300000/`, `n1000000/` + ground truth for each and for `full` | `hpc` |
| `scaling.lsf` | one scaling run (settings via environment variables) | `hpc` |
| `submit_scaling.sh` | submits `smoke`, `grid` or `kcheck` as one job per run | – |

## One-time setup (login node)

```bash
ssh dtu-hpc
git clone https://github.com/boldalt/02807-arxiv-search.git
cd 02807-arxiv-search
git switch feat/scaling-experiment        # until it is merged; then main
curl -LsSf https://astral.sh/uv/install.sh | sh   # installs uv to ~/.local/bin
~/.local/bin/uv sync                      # .venv with Python 3.12, torch etc. (several GB)
mkdir -p ~/.kaggle && chmod 700 ~/.kaggle  # copy your kaggle.json token here, then:
chmod 600 ~/.kaggle/kaggle.json
```

**Disk:** the home quota is about 30 GB. The pipeline needs roughly
- 7 GB for the download (zip + JSON);
- 3 GB for `papers.parquet`;
- 5 GB for `full/X.npy` plus about 2 GB for the subsets;
- several GB for `.venv`.

That is tight. Either ask for scratch space (`/work3/<user>`, request from support@cc.dtu.dk) and symlink `data/` there before step 1:

```bash
mv data /work3/$USER/arxiv-data && ln -s /work3/$USER/arxiv-data data
```

or delete `data/kagglehub/` and `data/raw/` once `papers.parquet` exists.

## Order of jobs

Check each job's log in `hpc/logs/` before submitting the next (`bstat` shows running jobs).

```bash
mkdir -p hpc/logs
bsub < hpc/download_clean.lsf
bsub < hpc/embed_full.lsf          # after the first job has finished
bsub < hpc/subsets_gt.lsf          # after embedding; stops if full/ does not continue n20000
bash hpc/submit_scaling.sh smoke   # 100k: one Lloyd and one e-means job
bash hpc/submit_scaling.sh grid    # the full grid, 76 jobs (runs already done are skipped)
bash hpc/submit_scaling.sh kcheck  # optional: k = 4*sqrt(n) at 300k
```

- To keep every timing on the same CPU model, look at `nodestat -F hpc`, then pass the model, e.g. `CPU_MODEL=XeonGold6226R bash hpc/submit_scaling.sh grid`. Every record also stores its host and CPU, so mixed hardware can be spotted afterwards.
- `DRY=1 bash hpc/submit_scaling.sh grid` prints the `bsub` commands without submitting.

Results land in `results/scaling/<run_id>.json` (one small file per run). Copy them to the laptop and commit them there; the HPC clone never commits or pushes:

```bash
rsync -av dtu-hpc:02807-arxiv-search/results/scaling/ results/scaling/
```
