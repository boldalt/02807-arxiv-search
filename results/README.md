# Scaling results: Lloyd vs e-means on arXiv embeddings

80 clustering runs on DTU HPC (25 Nov 2026). Every run clusters the 384-dimensional
MiniLM embeddings of n arXiv papers into k = √n clusters, then builds an IVF index from
the clusters and measures search quality on held-out queries.

| | |
|---|---|
| Sizes n | 20k, 100k, 300k, 1M and the full set (3,235,742 papers) |
| Lloyd | 30 iterations (fixed cap) |
| e-means | epoch budget T = 1, 2, 3, 5, 10 (T = 1, 3, 5 on the full set); batch size and step size α0 from the paper's scaling law, batch ÷ 8 above 2M |
| Seeds | 3 per setting up to 1M, 1 on the full set; Lloyd and e-means start from the same k centroids for a given seed |
| Extra check | k = 4·√n = 2190 at 300k (Lloyd, e-means T = 1, 3, 5) |
| Hardware | all 80 runs on Intel Xeon Gold 6226R nodes, 8 BLAS threads, same code version |
| Measured | clustering time only (evaluation excluded), loss after every pass, recall@10 with 8 lists probed, Davies-Bouldin, cluster sizes, peak memory |

All clustering together took 1.2 hours of compute (1.9 hours including evaluation).
The figures are made by `scripts/scaling_figures.py` from the JSON records in `scaling/`.

## Findings

### 1. e-means reaches Lloyd's quality 7–13× faster, and the lead does not shrink with n

![Time to reach Lloyd's loss against n](figures/fig1_time_to_quality.png)

The figure compares Lloyd's time for 30 iterations with the fastest e-means setting that
ends at the same loss or lower. The speed-up is 13× at 20k and 7–9× from 100k to the full
set. Both methods' times grow at almost the same rate, about n^1.2. That is less than the
n^1.5 you would expect from n·k work with k = √n, because matrix products run more
efficiently with more clusters. On the full set, Lloyd needs 21.5 minutes and e-means
2.7 minutes (T = 3).

### 2. Lloyd spends two thirds of its time on the last half percent of the loss

![Loss over time for every n](figures/fig2_convergence.png)

Lloyd's iterations 11–30 take 65–66 % of its total time at every n, and they improve the
loss by only 0.40–0.53 %. Lloyd has not converged after 30 iterations at any size: the
last iteration still improves the loss by 0.004–0.011 %. e-means gets to the same level
in a few passes and then goes slightly below it.

So the baseline here is "Lloyd after 30 iterations", not a fully converged Lloyd. A
converged Lloyd would get a slightly lower loss, but it would also take longer.

### 3. The stricter the quality target, the bigger e-means' lead

![Speed-up for stricter and looser targets](figures/fig3_tolerance.png)

To match Lloyd's 30-iteration loss exactly, e-means is 8× faster (median over the five
sizes). If a loss within 2 % of it is good enough, the speed-up drops to 4×.

This is the opposite of what one usually expects from mini-batch methods, which are
known to be fast at getting a rough answer and slow at polishing it. The reason is
Finding 2: Lloyd is quick at the start too, and it is its slow tail that e-means avoids.

### 4. The speed comes from fewer passes, not cheaper ones

![Passes needed and cost per pass](figures/fig4_passes_and_cost.png)

e-means needs about 3 passes over the data where Lloyd uses 30. One e-means pass is not
cheaper:

- At 20k and 100k it costs 0.8–0.9 of a Lloyd pass.
- From 300k up it costs 6–33 % more, because of the mini-batch updates and the larger
  batches (up to 131k rows at 1M with T = 10).

The tenfold reduction in passes outweighs this at every size.

### 5. T = 3–5 is the sweet spot

![Time vs final loss for every epoch budget](figures/fig5_tradeoff.png)

- **T = 1** is the fastest setting: 17–33× faster than Lloyd. It ends 0.2–1.3 % above
  Lloyd's loss, and the gap gets smaller as n grows (1.31 % at 20k, 0.22 % on the full set).
- **T = 3** matches Lloyd at 9–14 % of its time. Its loss is between 0.11 % better and
  0.03 % worse than Lloyd's.
- **T = 5** beats Lloyd at every n (0.07–0.27 % lower loss) at 14–22 % of its time.
- **T = 10** costs twice as much as T = 5 and gains at most 0.08 percentage points. At 1M
  it is slightly worse than T = 5, because the step-size schedule depends on T.

The batch-size rule that divides the batch by 8 above 2M points did no harm on the full
set: T = 1 there has its smallest gap to Lloyd of all sizes (0.22 %).

### 6. Search quality is set by how much you scan, not by which clustering you use

![Recall and share scanned](figures/fig6_search.png)

With 8 lists probed, recall@10 is the same for Lloyd and e-means T ≥ 2 within 0.3 points
at every n. Even T = 1 is at most 0.5 points behind.

As n grows from 20k to 3.24M, recall drops only from 0.948 to 0.924, while the share of
papers scanned per query falls 12-fold, from 6.1 % to 0.48 %. The IVF index scales well
with either clustering.

The other quality measures tell the same story:

- **Davies-Bouldin index** (lower = better separated clusters): from 300k up, e-means
  T ≥ 3 scores 3.75–3.79 and Lloyd 3.80–3.81. T = 1 is clearly worse (4.0–4.2).
- **Cluster sizes**: about equally balanced for both methods. The largest cluster is 2–3×
  the mean size, and no run has an empty cluster.

### 7. More clusters: same speed-up, lower recall at fixed probes

The k-check at 300k uses k = 2190 instead of 547:

- **Clustering time:** Lloyd 127 s, e-means T = 3 18 s (7×), T = 5 29 s with a 0.31 %
  lower loss.
- **Recall@10:** drops to 0.86–0.88 for every method. Probing 8 of 2190 lists scans only
  0.4 % of the data, against 1.6 % with k = 547. Recall depends on how much is scanned,
  not on the method (Finding 6).

## Numbers per size

Median over seeds; speed-up relative to Lloyd in brackets; loss relative to Lloyd's
30-iteration loss.

| n | k | Lloyd (30 it.) | e-means T = 1 | e-means T = 3 | e-means T = 5 | recall@10 Lloyd / T = 5 |
|---|---|---|---|---|---|---|
| 20,000 | 141 | 3.5 s | 0.1 s (33×), +1.31 % | 0.3 s (11×), −0.10 % | 0.5 s (7×), −0.27 % | 0.948 / 0.949 |
| 100,000 | 316 | 23.7 s | 0.9 s (26×), +0.85 % | 2.2 s (11×), +0.03 % | 3.5 s (7×), −0.07 % | 0.942 / 0.943 |
| 300,000 | 547 | 83.4 s | 3.1 s (27×), +0.60 % | 9.5 s (9×), −0.03 % | 14.8 s (6×), −0.14 % | 0.934 / 0.936 |
| 1,000,000 | 1000 | 322.0 s | 18.5 s (17×), +0.51 % | 44.6 s (7×), −0.08 % | 71.5 s (5×), −0.12 % | 0.928 / 0.928 |
| 3,235,742 | 1798 | 1293.0 s | 57.5 s (23×), +0.22 % | 160.9 s (8×), −0.11 % | 279.5 s (5×), −0.16 % | 0.924 / 0.927 |

**Peak memory.** It grows with the e-means batch size:

- At 1M: e-means T = 10 (batch 131k) needs 4.1 GB, Lloyd 2.2 GB, e-means T = 1 2.0 GB.
- On the full set: every method needs about 5.5 GB, most of which is the 5 GB data matrix.

## Caveats

- **Lloyd is capped at 30 iterations** and never converged. "Better than Lloyd" means
  better than 30 Lloyd iterations.
- **The full set has one seed.** The speed-ups there agree with the 3-seed sizes, but have
  no spread.
- **Short runs have noisy timings.** The nodes were shared with other users' jobs; only
  the cores were reserved, not the whole node. Lloyd times vary 4–9 % between seeds
  (standard deviation over the median). The shortest e-means runs (T = 1–2, under a
  second to 30 s) vary up to 50–70 %, which
  is why the 20k and 100k speed-ups move around. The runs that take minutes are stable.
- **Recall is measured at one setting:** nprobe = 8, on 5,000 random papers used as
  queries (2,000 on the full set), with the exact top 10 from brute force.
- **One embedding model.** All runs use `all-MiniLM-L6-v2` embeddings of title + abstract; other
  embeddings may cluster differently.

## Files and how to reproduce

- `scaling/` – one JSON record per run, named `n<N>_k<K>_<method>[_T<T>]_s<seed>.json`.
  Each record holds the settings, the loss and time after every pass, the quality
  measures, the cluster sizes and the environment (CPU, threads, code version).
- `figures/` – the six figures above.

Redraw the figures from the records:

```bash
uv run scripts/scaling_figures.py
```

To rerun the experiment on DTU HPC, see `hpc/README.md`.

Load the records in Python:

```python
from arxiv_search import scaling
runs, history = scaling.load_results("results/scaling")
```
