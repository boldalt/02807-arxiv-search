"""Scaling experiment: build cost of Lloyd vs e-means against n (Mathias).

One call of run_one() = one clustering run (n, method, setting, seed). It returns a plain
dict (a "record") that save_record() writes as one small JSON file per run, so jobs that
run at the same time on HPC never write to the same file. load_results() reads a folder
of records back into two DataFrames, which scaling_plots.py turns into figures.

Protocol, so the two methods are compared fairly:
  - same k and seed, so both start from the same k random data points
    (both call default_rng(seed).choice(n, k, replace=False) first; the record keeps a
    checksum of those indices to prove it);
  - the timer covers only the clustering (history time_s), not the loss;
  - the loss is the same for both: evaluate.kmeans_loss (nearest-centroid loss);
  - index quality is measured afterwards on an IVF index built from the final centroids.
"""

import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from arxiv_search import emeans as em
from arxiv_search import evaluate as ev
from arxiv_search import ivf
from arxiv_search import lloyd as ll

METHODS = ("lloyd", "emeans")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def setting_name(method: str, n_epochs: int | None = None) -> str:
    """Short label of a run's setting: 'lloyd' or 'emeans_T5'."""
    return "lloyd" if method == "lloyd" else f"emeans_T{n_epochs}"


def run_id(n: int, k: int, method: str, seed: int, n_epochs: int | None = None) -> str:
    """File name (without .json) of a run, e.g. 'n100000_k316_emeans_T5_s0'."""
    return f"n{n}_k{k}_{setting_name(method, n_epochs)}_s{seed}"


def init_checksum(n: int, k: int, seed: int) -> str:
    """Checksum of the k starting rows both methods draw with this seed."""
    idx = np.random.default_rng(seed).choice(n, size=k, replace=False)
    return hashlib.md5(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:12]


def _assignments_from_index(index, n: int) -> np.ndarray:
    """Each row's nearest centroid, read back from an IVF index (rows sorted by list)."""
    sizes = np.diff(index["offsets"])
    assign = np.empty(n, dtype=np.int64)
    assign[index["rows"]] = np.repeat(np.arange(len(sizes)), sizes)
    return assign


def _scanned_share(index, Q: np.ndarray, nprobe: int) -> float:
    """Mean share of the database an IVF search with nprobe lists has to scan per query."""
    C = index["centroids"]
    sizes = np.diff(index["offsets"])
    nprobe = min(nprobe, len(C))
    scores = Q @ C.T - 0.5 * np.sum(C ** 2, axis=1)
    probed = np.argpartition(-scores, kth=nprobe - 1, axis=1)[:, :nprobe]
    return float(sizes[probed].sum(axis=1).mean() / sizes.sum())


def peak_memory_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2 ** 20 if sys.platform == "darwin" else rss / 2 ** 10  # bytes on macOS, KB on Linux


def _cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _git_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "src", "scripts"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def environment() -> dict:
    """Where and how a run was made: host, CPU, threads, library versions, git commit."""
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas = f"{blas.get('name')} {blas.get('version')}"
    except Exception:
        blas = "unknown"
    try:  # optional: the number of threads BLAS really uses
        from threadpoolctl import threadpool_info
        blas_threads = [p.get("num_threads") for p in threadpool_info() if p.get("user_api") == "blas"]
    except Exception:
        blas_threads = None
    return {
        "host": socket.gethostname(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "thread_env": {v: os.environ.get(v) for v in THREAD_VARS},
        "blas_threads": blas_threads,
        "lsf_job_id": os.environ.get("LSB_JOBID"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas,
        "git_commit": _git_commit(),
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_one(X: np.ndarray, method: str, k: int, seed: int = 0, *, n_iter: int = 30,
            n_epochs: int = 5, batch_size: int | None = None, alpha0: float | None = None,
            gt: tuple[np.ndarray, np.ndarray] | None = None, nprobe: int = 8,
            davies_bouldin: bool = True) -> dict:
    """Cluster X with one method and return a record of everything the plots need.

    method   'lloyd' (stops at n_iter iterations or when no point changes cluster) or
             'emeans' (runs exactly n_epochs epochs; batch size and alpha0 from the paper's
             scaling laws unless given).
    gt       optional (query rows, true top-10 neighbours) from data.load_ground_truth;
             then IVF recall@10 at nprobe is measured on an index built from the centroids.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    X = np.asarray(X, dtype=np.float32)
    n, d = X.shape

    settings = {"n": n, "d": d, "k": k, "method": method, "seed": seed}
    if method == "lloyd":
        settings.update(setting="lloyd", n_epochs=None, max_iter=n_iter, batch_size=n, alpha0=None)
    else:
        B = batch_size or em.default_batch_size(n, k, n_epochs)
        a0 = alpha0 if alpha0 is not None else em.default_alpha0(n, k, B, n_epochs)
        settings.update(setting=setting_name(method, n_epochs), n_epochs=n_epochs, max_iter=None,
                        batch_size=int(B), alpha0=float(a0))
    settings["run_id"] = run_id(n, k, method, seed, settings["n_epochs"])
    settings["init_checksum"] = init_checksum(n, k, seed)

    # --- the clustering itself (each method times only its own work, per pass) ---
    wall = time.perf_counter()
    if method == "lloyd":
        C, _, hist = ll.lloyd(X, k, n_iter=n_iter, seed=seed)
    else:
        C, _, hist = em.emeans(X, k, n_epochs=n_epochs, batch_size=settings["batch_size"],
                               alpha0=settings["alpha0"], seed=seed)
    wall = time.perf_counter() - wall

    history, cum = [], 0.0
    for i, h in enumerate(hist, start=1):
        cum += h["time_s"]
        history.append({"pass": i, "loss": h["loss"], "time_s": h["time_s"], "cum_time_s": cum})

    result = {
        "build_time_s": cum,                # clustering only (sum of per-pass times)
        "wall_time_s": wall,                # incl. the per-pass loss evaluations
        "n_passes": len(history),
        "final_loss": history[-1]["loss"],
        "final_mse": history[-1]["loss"] / n,
        # Lloyd stops early only when no point changed cluster
        "converged": bool(len(history) < n_iter) if method == "lloyd" else None,
    }

    # --- index quality and cluster balance, from an IVF index on the final centroids ---
    t = time.perf_counter()
    index = ivf.build(X, C)
    sizes = np.diff(index["offsets"])
    quality = {
        "largest_over_mean_size": float(sizes.max() / sizes.mean()),
        "empty_clusters": int((sizes == 0).sum()),
        "cluster_sizes": sizes.tolist(),
    }
    if gt is not None:
        q_idx, gt_nb = gt
        Q = X[q_idx]
        ts = time.perf_counter()
        found = ivf.search(index, Q, k=gt_nb.shape[1], nprobe=nprobe, exclude_indices=q_idx)
        quality.update(
            nprobe=nprobe,
            n_queries=len(q_idx),
            recall_at_10=ev.recall_at_k(found, gt_nb),
            search_ms_per_query=1000 * (time.perf_counter() - ts) / len(q_idx),
            scanned_share=_scanned_share(index, Q, nprobe),
        )
    if davies_bouldin:
        ts = time.perf_counter()
        quality["davies_bouldin"] = ev.davies_bouldin(X, _assignments_from_index(index, n), C)
        quality["davies_bouldin_time_s"] = time.perf_counter() - ts
    quality["evaluation_time_s"] = time.perf_counter() - t

    env = environment()
    env["peak_memory_mb"] = peak_memory_mb()
    return {**settings, **result, "quality": quality, "history": history, "env": env}


def _to_json(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_record(record: dict, folder: str | Path) -> Path:
    """Write one run as <folder>/<run_id>.json (written to a temp file first, then renamed)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['run_id']}.json"
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=1, default=_to_json))
    tmp.replace(path)
    return path


def load_results(folder: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every run record in folder.

    Returns
        runs     one row per run: settings, build time, final loss, quality, a few env
                 fields, and gap_to_lloyd_pct = final loss / Lloyd's final loss (same n,
                 k, seed) - 1, in percent
        history  one row per pass: run_id, n, k, method, setting, seed, n_epochs,
                 pass, loss, time_s, cum_time_s
    """
    rows, hist = [], []
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        q, env = r["quality"], r["env"]
        row = {key: v for key, v in r.items() if key not in ("quality", "history", "env")}
        row.update({key: v for key, v in q.items() if key != "cluster_sizes"})
        row.update(cpu=env.get("cpu"), host=env.get("host"), git_commit=env.get("git_commit"),
                   omp_threads=(env.get("thread_env") or {}).get("OMP_NUM_THREADS"),
                   peak_memory_mb=env.get("peak_memory_mb"))
        rows.append(row)
        for h in r["history"]:
            hist.append({"run_id": r["run_id"], "n": r["n"], "k": r["k"], "method": r["method"],
                         "setting": r["setting"], "seed": r["seed"], "n_epochs": r["n_epochs"], **h})
    runs, history = pd.DataFrame(rows), pd.DataFrame(hist)
    if runs.empty:
        return runs, history

    lloyd_final = (runs[runs.method == "lloyd"].set_index(["n", "k", "seed"])["final_loss"]
                   .rename("lloyd_final_loss"))
    runs = runs.join(lloyd_final, on=["n", "k", "seed"])
    runs["gap_to_lloyd_pct"] = 100 * (runs["final_loss"] / runs["lloyd_final_loss"] - 1)
    runs = runs.sort_values(["n", "k", "method", "n_epochs", "seed"], na_position="first")
    return runs.reset_index(drop=True), history


def load_cluster_sizes(folder: str | Path, n: int | None = None) -> dict[str, np.ndarray]:
    """run_id -> cluster sizes (one per centroid), optionally only for runs with this n."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        if n is None or r["n"] == n:
            out[r["run_id"]] = np.asarray(r["quality"]["cluster_sizes"])
    return out


def time_to_target(runs: pd.DataFrame, history: pd.DataFrame, tol: float = 0.0) -> pd.DataFrame:
    """Passes and clustering time each run needs to reach Lloyd's final loss.

    The target for a run is (1 + tol) * the final loss of the Lloyd run with the same
    n, k and seed. Lloyd itself reaches it at the latest in its last pass. A run that
    never gets there has reached = False and NaN passes/time.
    """
    targets = runs[runs.method == "lloyd"].set_index(["n", "k", "seed"])["final_loss"] * (1 + tol)
    out = []
    for _, r in runs.iterrows():
        key = (r["n"], r["k"], r["seed"])
        if key not in targets.index:
            continue
        target = targets.loc[key]
        h = history[history.run_id == r["run_id"]].sort_values("pass")
        hit = h[h["loss"] <= target * (1 + 1e-12)]
        first = hit.iloc[0] if len(hit) else None
        out.append({
            "run_id": r["run_id"], "n": r["n"], "k": r["k"], "seed": r["seed"],
            "method": r["method"], "setting": r["setting"], "n_epochs": r["n_epochs"],
            "target_loss": target, "reached": first is not None,
            "passes_to_target": float(first["pass"]) if first is not None else np.nan,
            "time_to_target_s": float(first["cum_time_s"]) if first is not None else np.nan,
        })
    return pd.DataFrame(out)


def speedups(ttt: pd.DataFrame) -> pd.DataFrame:
    """Per (n, k, seed): Lloyd's time to its final loss, the fastest e-means setting that
    reaches it, and the speed-up factor Lloyd time / e-means time."""
    out = []
    for (n, k, seed), g in ttt.groupby(["n", "k", "seed"]):
        lloyd = g[g.method == "lloyd"]
        em_ok = g[(g.method == "emeans") & g.reached]
        row = {"n": n, "k": k, "seed": seed,
               "lloyd_time_s": lloyd["time_to_target_s"].iloc[0] if len(lloyd) else np.nan,
               "lloyd_passes": lloyd["passes_to_target"].iloc[0] if len(lloyd) else np.nan,
               "emeans_time_s": np.nan, "emeans_passes": np.nan, "emeans_T": np.nan}
        if len(em_ok):
            best = em_ok.loc[em_ok["time_to_target_s"].idxmin()]
            row.update(emeans_time_s=best["time_to_target_s"], emeans_passes=best["passes_to_target"],
                       emeans_T=best["n_epochs"])
        row["speedup"] = row["lloyd_time_s"] / row["emeans_time_s"]
        out.append(row)
    return pd.DataFrame(out)


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (n, setting): mean over seeds, with min-max range for the key numbers."""
    cols = ["build_time_s", "n_passes", "final_mse", "gap_to_lloyd_pct",
            "recall_at_10", "scanned_share", "davies_bouldin"]
    cols = [c for c in cols if c in runs]
    g = runs.groupby(["n", "k", "setting"], sort=False)
    table = g[cols].mean()
    for c in ("build_time_s", "gap_to_lloyd_pct", "recall_at_10"):
        if c in runs:
            table[c + "_range"] = (g[c].min().round(4).astype(str) + " - " + g[c].max().round(4).astype(str))
    table["seeds"] = g.size()
    return table
