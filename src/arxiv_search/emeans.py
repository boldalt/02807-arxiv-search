import time

import numpy as np


def assign(xb, C):
    """Index of the nearest centroid for each point in the batch."""
    # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, and ||x||^2 is the same for every centroid,
    # so the nearest centroid has the largest x.c - ||c||^2 / 2
    scores = xb @ C.T - 0.5 * np.sum(C ** 2, axis=1)
    return np.argmax(scores, axis=1)


def batch_counts(labels, k):
    """Number of batch points in each cluster."""
    return np.bincount(labels, minlength=k)


def batch_sums(xb, labels, k):
    """Sum of the batch points in each cluster."""
    sums = np.zeros((k, xb.shape[1]))
    np.add.at(sums, labels, xb)
    return sums


def ema_update(S, N, sums, counts, alpha):
    """Exponential moving average of each cluster's sum S and count N."""
    gamma = 1 - alpha  # how much of the old memory is kept
    N_new = gamma * N + alpha * counts # how many points that the cluster will remembers 
    S_new = gamma * S + alpha * sums # sum of the points the cluster remembers
    return S_new, N_new


def centroids_from(S, N):
    """Centroid of each cluster: remembered sum divided by remembered count."""
    return S / N[:, None] #divides the remembered sum by the remembered count. gives the average point (centroid) of each cluster


def scheduled_alpha(t, total_steps, alpha0):
    """Step size for batch t: cosine curve from alpha0 down to 0.1 * alpha0. 
    centroids take big steps in the beginning to find the right region.
    later it takes smaller steps to settle in a cluster.
    
    """
    cosine = 0.5 * (1 + np.cos(np.pi * t / total_steps))  # goes from 1 to 0
    return alpha0 * (0.1 + 0.9 * cosine) # this makes alpha go from high to low smoothly.


def nearest_power_of_two(x):
    """Power of two nearest to x on a log scale (e.g. 1491 -> 2048, 1400 -> 1024)."""
    return 2 ** int(round(np.log2(x)))


def default_batch_size(n, k, n_epochs):
    """Batch size from the paper's batch law (Eq. 7 and Table 2).

    B = 0.035 * k^0.135 * n^0.876 * T^0.813, rounded to the nearest power of two and
    capped at n. For n > 2M the paper divides the law by 8 (coefficient 0.0044),
    because at that scale smaller batches gave the same throughput.
    """
    B = 0.035134 * k ** 0.134749 * n ** 0.876473 * n_epochs ** 0.813344
    if n > 2_000_000:
        B /= 8
    return int(min(nearest_power_of_two(max(B, 1)), n))


def default_alpha0(n, k, batch_size, n_epochs):
    """Starting step size from the paper's scaling law, clipped to at most 1."""
    alpha0 = 0.8244 * k ** -0.4617 * batch_size ** 0.9003 * n ** -0.4498 * n_epochs ** -0.1057
    return min(alpha0, 1.0)


def revive_dead_clusters(S, N, rng, tau=0.1, delta=2.0 ** -7):
    """Replace dead clusters by splitting large ones.

    A cluster is dead when its count N is below tau * the mean count. For each dead
    cluster a donor is drawn with probability proportional to its count. The donor's
    centroid is copied twice, nudged in opposite directions by a tiny delta, and the two
    copies share the donor's count. Returns S, N and the (donor, revived) pairs.
    """
    S, N = S.copy(), N.copy()
    dead = np.flatnonzero(N < tau * N.mean())
    if len(dead) == 0:
        return S, N, []

    donors = rng.choice(len(N), size=len(dead), replace=False, p=N / N.sum())
    nudge = delta * np.where(np.arange(S.shape[1]) % 2 == 0, 1.0, -1.0)  # [+d, -d, +d, ...]

    pairs = []
    for donor, revived in zip(donors, dead):
        if donor in dead:  # very unlikely, dead clusters have almost no count
            continue
        c = S[donor] / N[donor]
        half = N[donor] / 2
        N[donor] = N[revived] = half
        S[donor] = c * (1 + nudge) * half
        S[revived] = c * (1 - nudge) * half
        pairs.append((donor, revived))
    return S, N, pairs


def run_epoch(X, S, N, batch_size, alpha0, t, total_steps, rng, tau=0.1):
    """One pass over the data in random batches, with one EMA update per batch.

    t counts batches over the whole run, so the step size keeps falling across epochs.
    Besides S, N and the updated t, it returns what each cluster got in this epoch
    (plain sums and counts, no EMA) and every point's cluster label (-1 = not in a batch).
    """
    k = len(N)
    order = rng.permutation(len(X))  # shuffle every epoch
    n_batches = len(X) // batch_size  # leftover points wait for the next epoch's shuffle
    epoch_sums = np.zeros_like(S)
    epoch_counts = np.zeros(k)
    epoch_labels = np.full(len(X), -1)

    for b in range(n_batches):
        idx = order[b * batch_size : (b + 1) * batch_size]
        xb = X[idx]
        labels = assign(xb, centroids_from(S, N))
        counts = batch_counts(labels, k)
        sums = batch_sums(xb, labels, k)
        alpha = scheduled_alpha(t, total_steps, alpha0)
        S, N = ema_update(S, N, sums, counts, alpha)
        t += 1

        # keep a plain record of this epoch, used for the final exact mean
        epoch_sums += sums
        epoch_counts += counts
        epoch_labels[idx] = labels

        # every 5 batches: check for dead clusters (tau=0 turns this off)
        if tau > 0 and t % 5 == 0:
            S, N, pairs = revive_dead_clusters(S, N, rng, tau)
            for donor, revived in pairs:
                # their old record no longer matches the new centroids
                epoch_sums[[donor, revived]] = 0
                epoch_counts[[donor, revived]] = 0

    return S, N, t, epoch_sums, epoch_counts, epoch_labels


def final_centroids(S, N, epoch_sums, epoch_counts):
    """Exact mean of the points each cluster got in the last epoch.

    A cluster that got no points in the last epoch keeps its EMA centroid S / N.
    """
    C = centroids_from(S, N)
    got_points = epoch_counts > 0
    C[got_points] = epoch_sums[got_points] / epoch_counts[got_points, None]
    return C




def kmeans_loss(X, C, chunk_size=4096):
    """Sum of squared distances from each point to its nearest centroid."""
    total = 0.0
    for start in range(0, len(X), chunk_size):
        x = X[start : start + chunk_size]
        labels = assign(x, C)
        total += np.sum((x - C[labels]) ** 2)
    return float(total)


def emeans(X: np.ndarray, k: int, n_epochs: int = 5, batch_size: int | None = None,
           alpha0: float | None = None, seed: int = 0, tau: float = 0.1, track_loss: bool = True):
    """Run e-means on X (n, d).

    Starts from the same k random points as lloyd() with the same seed.

    Returns
        centroids  (k, d) float32
        assign     (n,)   int, each point's cluster in the last epoch
        history    list of dicts per epoch: {"epoch", "loss", "time_s"}. The loss is
                   measured on all of X after the epoch, outside the timed part.
    """
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    rng = np.random.default_rng(seed)

    # settings from the scaling laws, unless given
    B = batch_size or default_batch_size(n, k, n_epochs)
    a0 = alpha0 if alpha0 is not None else default_alpha0(n, k, B, n_epochs)
    total_steps = n_epochs * (n // B)

    # start: k random points, a tiny count, and S = N * c so that S / N gives those points
    C0 = X[rng.choice(n, size=k, replace=False)].astype(np.float64)
    N = np.full(k, 1e-10)
    S = N[:, None] * C0

    t = 0
    history = []
    for epoch in range(1, n_epochs + 1):
        start = time.perf_counter()
        S, N, t, epoch_sums, epoch_counts, labels = run_epoch(X, S, N, B, a0, t, total_steps, rng, tau)
        if epoch == n_epochs:
            C = final_centroids(S, N, epoch_sums, epoch_counts)
        else:
            C = centroids_from(S, N)
        elapsed = time.perf_counter() - start

        history.append({
            "epoch": epoch,
            "loss": kmeans_loss(X, C) if track_loss else None,
            "time_s": elapsed,
        })

    # points that sat out the last epoch (n is not a multiple of B) get their nearest centroid
    missing = labels < 0
    labels[missing] = assign(X[missing], C)
    return C.astype(np.float32), labels, history
