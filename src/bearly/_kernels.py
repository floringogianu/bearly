"""Vectorized numpy bootstrap kernels shared by the pandas and polars
backends (`bearly._pandas`, `bearly._polars`).

All kernels operate on the `Tasks` domain type (list of per-task run
arrays) and are loop-free over bootstrap samples: resample indices are
drawn up front and statistics computed with broadcasts instead of
per-sample scipy calls or `np.vectorize` loops.
"""

from functools import partial
from typing import Literal

import numpy as np

from .stat import Tasks, iqm, mean, median, optimality_gap

# bootstrap samples per vectorized block; bounds the (samples, runs, taus)
# broadcast to a few MB regardless of input size
_CHUNK = 256


def poi_point(base: Tasks, other: Tasks) -> float:
    """P(other > base) averaged across tasks, ties counting 0.5.

    NaN runs propagate like `mannwhitneyu`: any NaN in a task pair makes
    that task's (and hence the whole) estimate NaN, never silently 0.
    """
    total = 0.0
    for runs_base, runs_other in zip(base, other):
        if np.isnan(runs_base).any() or np.isnan(runs_other).any():
            total += np.nan
            continue
        gt = np.greater.outer(runs_other, runs_base)
        eq = np.equal.outer(runs_other, runs_base)
        total += (gt + 0.5 * eq).mean()
    return total / len(base)


def poi_boot(base: Tasks, other: Tasks, n_samples: int, rng: np.random.Generator):
    """Per-sample probability of improvement for the whole bootstrap.

    Samples resampled run indices for every task up front, then computes
    one outer comparison per task instead of one `mannwhitneyu` per task
    per sample; equal to the U-statistic formulation
    (`mannwhitneyu_u / (n_x * n_y)`, ties count 0.5) for the same resample.
    """
    estimates = np.zeros(n_samples)
    for runs_base, runs_other in zip(base, other):
        if np.isnan(runs_base).any() or np.isnan(runs_other).any():
            estimates += np.nan  # NaN runs: every bootstrap sample is NaN
            continue
        idx_base = rng.integers(0, len(runs_base), size=(n_samples, len(runs_base)))
        idx_other = rng.integers(0, len(runs_other), size=(n_samples, len(runs_other)))
        resampled_base = runs_base[idx_base][:, None, :]  # (samples, 1, n_base)
        resampled_other = runs_other[idx_other][:, :, None]  # (samples, n_other, 1)
        gt = np.greater(resampled_other, resampled_base)
        eq = np.equal(resampled_other, resampled_base)
        estimates += (gt + 0.5 * eq).mean(axis=(1, 2))
    return estimates / len(base)


def resample_stacked(
    tasks: Tasks, n_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified-resample every task and stack into one (samples, S) matrix.

    Returns the gathered values and the per-task run counts (columns of the
    matrix are ordered by task).
    """
    sizes = np.array([len(t) for t in tasks])
    stacked = np.concatenate(
        [
            vals[rng.integers(0, len(vals), size=(n_samples, len(vals)))]
            for vals in tasks
        ],
        axis=1,
    )
    return stacked, sizes


def pp_boot(
    stacked: np.ndarray,
    sizes: np.ndarray,
    taus: np.ndarray,
    deviation: Literal["run_score", "mean_score"],
) -> np.ndarray:
    """Per-sample performance at every tau, one broadcast per chunk."""
    n_samples = len(stacked)
    out = np.empty((n_samples, len(taus)))
    for lo in range(0, n_samples, _CHUNK):
        block = stacked[lo : lo + _CHUNK]
        if deviation == "run_score":
            out[lo : lo + _CHUNK] = (block[:, :, None] > taus[None, None, :]).mean(
                axis=1
            )
        else:
            means = task_means(block, sizes)  # (chunk, M)
            out[lo : lo + _CHUNK] = (means[:, :, None] > taus[None, None, :]).mean(
                axis=1
            )
    return out


def pp_point(
    flat: np.ndarray, sizes: np.ndarray, taus: np.ndarray, deviation: str
) -> np.ndarray:
    if deviation == "run_score":
        return (flat[:, None] > taus[None, :]).mean(axis=0)
    means = task_means(flat, sizes)
    return (means[:, None] > taus[None, :]).mean(axis=0)


# ---------------------------------------------------------------------------
# interval-estimate stat kernels: f((samples, S) stacked, sizes) -> (samples,)
# ---------------------------------------------------------------------------


def task_means(stacked: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Per-task mean of each row: `(N, S) -> (N, M)`.

    Overflow-safe accumulation mirroring `bearly.stat`: each run is scaled
    by ``1/n`` before summing in ``np.longdouble``, so finite inputs (e.g.
    float64 ``1e308``, float32 ``3e38``) can never overflow to ``inf``.
    """
    bounds = np.r_[0, np.cumsum(sizes)[:-1]]
    # per-run-column 1/n scaling: each task's runs divide by its run count
    scaled = stacked.astype(np.longdouble) / np.repeat(sizes, sizes)
    return np.add.reduceat(scaled, bounds, axis=-1)


def iqm_all(stacked: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """trim_mean(stacked, 0.25) per row: sort, cut int(0.25*S) from both ends."""
    s = np.sort(stacked, axis=1)
    n = s.shape[1]
    k = int(0.25 * n)
    return s[:, k : n - k].mean(axis=1)


def mean_all(stacked: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    means = task_means(stacked, sizes)
    # divide before summing: equal task weighting, cannot overflow on
    # finite input (mirrors `bearly.stat.mean`)
    return np.sum(means / means.shape[1], axis=1)


def median_all(stacked: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    return np.median(task_means(stacked, sizes), axis=1)


def validate_finite_scores(flat: np.ndarray) -> None:
    """Mirror `bearly.stat.optimality_gap`: non-finite run scores are a
    ``ValueError``, since +/-inf cannot be ranked against gamma."""
    non_finite = int(flat.size - np.count_nonzero(np.isfinite(flat)))
    if non_finite:
        raise ValueError(
            f"optimality_gap() received {non_finite} non-finite run score(s); "
            "+/-inf cannot be ranked against gamma."
        )


def vectorized_stat(stat):
    """Return a kernel `(stacked, sizes) -> (samples,)` for a known built-in
    `AggregateStat`, else None (caller must fall back to the per-sample loop).

    ``functools.partial`` of a built-in is unwrapped so e.g.
    ``partial(optimality_gap, gamma=...)`` still takes the fast path. The
    optimality-gap kernel mirrors `bearly.stat.optimality_gap` validation:
    a non-finite ``gamma`` raises here, and its kernel rejects non-finite
    scores as well.
    """
    target = stat.func if isinstance(stat, partial) else stat
    if target is iqm:
        return iqm_all
    if target is mean:
        return mean_all
    if target is median:
        return median_all
    if target is optimality_gap:
        if isinstance(stat, partial):
            gamma = stat.args[0] if stat.args else stat.keywords.get("gamma", 1.0)
        else:
            gamma = 1.0
        if not np.isfinite(gamma):
            raise ValueError(
                f"optimality_gap() requires a finite gamma, got {gamma!r}."
            )

        def _optimality_gap_all(stacked: np.ndarray, sizes: np.ndarray) -> np.ndarray:
            validate_finite_scores(stacked)
            return (gamma - np.minimum(stacked, gamma)).mean(axis=1)

        return _optimality_gap_all
    return None
