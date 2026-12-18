"""Fast pandas implementations of the two heaviest estimators.

Same API, inputs and outputs as `core.get_paired_interval_estimates` and
`core.get_performance_profiles` (pandas DataFrames in and out), backed by
the vectorized bootstrap kernels in `bearly._kernels` — the same kernels
used by `bearly.polars`, so pandas and polars results are identical given
the same data.

- probability of improvement is computed as ``mean([Y > X] + 0.5 * [Y == X])``
  over all resampled runs at once; identical values to the U-statistic
  formulation in `core`, without the per-task per-sample scipy overhead,
- performance profiles broadcast over the whole tau grid on a single
  flattened score matrix instead of an `np.vectorize` loop that
  re-concatenates the scores per tau.
"""

from typing import Literal, cast

import numpy as np
import pandas as pd
from tqdm import tqdm

from ._kernels import (
    poi_boot,
    poi_point,
    pp_boot,
    pp_point,
    resample_stacked,
    vectorized_stat,
)
from .core import (
    _check_group_col_collisions,
    _compute_interval_estimates,
    _empty_aggregate_frame,
    _generate_stratified_bootstrap,
    _resolve_stat,
    _task_sort_key,
    _validate_confidence,
)
from .stat import AggregateStat, PairedStat, R, Tasks

__all__ = (
    "get_interval_estimates",
    "get_paired_interval_estimates",
    "get_performance_profiles",
)


def _tasks_by_group(
    df: pd.DataFrame,
    group_cols: list[str],
    task_col: str,
    metric_col: str,
) -> list[tuple[tuple[object, ...], Tasks]]:
    """Partition `df` by `group_cols` into (key_tuple, Tasks) pairs."""
    out = []
    for group_keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        sub = sub.sort_values(task_col)
        tasks = [
            vals.to_numpy() for _, vals in sub.groupby(task_col, sort=False)[metric_col]
        ]
        out.append((group_keys, tasks))
    return out


def get_interval_estimates(
    df: pd.DataFrame,
    stat: AggregateStat[R] | tuple["str", AggregateStat[R]],
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pd.DataFrame:
    """Interval estimates per group, with CIs, as a pandas DataFrame.

    Same contract and output as `bearly.core.get_interval_estimates`, but the
    bootstrap loop runs in batch when `stat` is one of the built-ins (`iqm`,
    `mean`, `median`, `optimality_gap`, including
    `partial(optimality_gap, gamma=...)`): resample indices for the whole
    bootstrap are drawn once into a (samples, runs) matrix and the statistic
    is computed over its rows with no Python loop. Any other stat falls back
    to the exact per-sample loop of the core implementation.

    Returns:
        DataFrame: containing y, ymin, ymax, stat_fn.
    """
    _validate_confidence(confidence)
    _check_group_col_collisions(group_cols)
    fname, stat_fn = _resolve_stat(stat)

    # rows with a missing task or metric value cannot take part in the
    # bootstrap, same as the core implementation
    df = df.dropna(subset=[task_col, metric_col])
    if df.empty:
        return _empty_aggregate_frame(group_cols)
    alpha = (1.0 - confidence) / 2.0
    kernel = vectorized_stat(stat_fn)

    results = []
    grouped = _tasks_by_group(df, group_cols, task_col, metric_col)
    for group_keys, tasks in tqdm(grouped, f"{fname:<16s}", disable=not progress):
        rng = np.random.default_rng()
        if kernel is not None:
            flat = np.concatenate(tasks)
            stacked, sizes = resample_stacked(tasks, n_samples, rng)
            estimates = kernel(stacked, sizes)
            point = float(kernel(flat[None, :], sizes)[0])
            lower = float(np.quantile(estimates, alpha))
            upper = float(np.quantile(estimates, 1.0 - alpha))
        else:
            agg = _compute_interval_estimates(
                tasks, stat_fn, n_samples=n_samples, confidence=confidence
            )
            point, lower, upper = agg.point_estimate, agg.ci_lower, agg.ci_upper

        row = dict(zip(group_cols, group_keys))
        row.update({"y": point, "ymin": lower, "ymax": upper, "stat_fn": fname})
        results.append(row)

    return pd.DataFrame(results, columns=[*group_cols, "y", "ymin", "ymax", "stat_fn"])


def get_paired_interval_estimates(
    df: pd.DataFrame,
    compared: tuple[str, str, str],
    task_col: str,
    metric_col: str,
    stat: PairedStat | tuple[str, PairedStat] | None = None,
    n_samples: int = 2000,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Probability of improvement of one algorithm over another, with CIs.

    Same contract as `bearly.core.get_paired_interval_estimates`, except
    `stat` is optional: with the default (None), a vectorized probability of
    improvement is used — equal values and results to
    `bearly.probability_of_improvement`, without the per-sample scipy
    overhead. Any other callable falls back to the plain per-sample
    bootstrap loop.

    Returns:
        DataFrame: columns [X, Y, y, ymin, ymax, stat_fn].
    """
    algo_col, baseline_algo, other_algo = compared
    _validate_confidence(confidence)

    # rows with a missing task cannot take part in label-based alignment and
    # must never silently match each other; metric NaNs are kept so NaN
    # semantics propagate through the paired stat (same as core).
    df_base = df.loc[df[algo_col] == baseline_algo].dropna(subset=[task_col])
    df_other = df.loc[df[algo_col] == other_algo].dropna(subset=[task_col])

    # task labels may be heterogeneous types: never apply a global '<' order
    common_tasks = sorted(
        set(df_base[task_col].unique()) & set(df_other[task_col].unique()),
        key=_task_sort_key,
    )
    if not common_tasks:
        raise ValueError(
            f"No common tasks found between {baseline_algo} and {other_algo}"
        )

    grouped_base = df_base.groupby(task_col)
    grouped_other = df_other.groupby(task_col)
    base_tasks = [
        cast(pd.Series, grouped_base.get_group(t)[metric_col]).to_numpy()
        for t in common_tasks
    ]
    other_tasks = [
        cast(pd.Series, grouped_other.get_group(t)[metric_col]).to_numpy()
        for t in common_tasks
    ]

    rng = np.random.default_rng()
    alpha = (1.0 - confidence) / 2.0

    if stat is None:
        fname = "probability_of_improvement"
        point_estimate = poi_point(base_tasks, other_tasks)
        estimates = poi_boot(base_tasks, other_tasks, n_samples, rng)
    else:
        fname, stat = _resolve_stat(stat)
        point_estimate = stat(base_tasks, other_tasks)
        estimates = np.array(
            [
                stat(
                    _generate_stratified_bootstrap(base_tasks, rng),
                    _generate_stratified_bootstrap(other_tasks, rng),
                )
                for _ in range(n_samples)
            ]
        )

    return pd.DataFrame(
        {
            "X": [baseline_algo],
            "Y": [other_algo],
            "y": [point_estimate],
            "ymin": [float(np.quantile(estimates, alpha))],
            "ymax": [float(np.quantile(estimates, 1.0 - alpha))],
            "stat_fn": [fname],
        }
    )


def get_performance_profiles(
    df: pd.DataFrame,
    tau_values: np.ndarray | None,
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    deviation: Literal["run_score", "mean_score"] = "run_score",
    n_samples: int = 2000,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Performance profiles per group, with CIs, as a pandas DataFrame.

    Same contract and output shape as
    `bearly.core.get_performance_profiles`. Each bootstrap sample is scored
    against the whole tau grid with a single broadcast comparison instead of
    an `np.vectorize` loop that re-concatenates the scores per tau.

    Returns:
        DataFrame: columns [group_cols..., y, ymin, ymax, stat_fn, tau],
            exploded to one row per (group, tau).
    """
    _validate_confidence(confidence)
    _check_group_col_collisions(group_cols, extra_reserved=("tau",))
    if tau_values is None:
        taus = np.linspace(0, 1.0, 101)
    else:
        taus = np.asarray(tau_values, dtype=float)
        if taus.size == 0:
            raise ValueError("tau_values must contain at least one threshold")

    # rows with a missing task or metric value cannot take part in the
    # bootstrap, same as the core implementation
    df = df.dropna(subset=[task_col, metric_col])
    if df.empty:
        return _empty_aggregate_frame(group_cols, extra_cols=("tau",))
    alpha = (1.0 - confidence) / 2.0

    rows = []
    for group_keys, tasks in _tasks_by_group(df, group_cols, task_col, metric_col):
        rng = np.random.default_rng()
        flat = np.concatenate(tasks)

        stacked, sizes = resample_stacked(tasks, n_samples, rng)
        boot = pp_boot(stacked, sizes, taus, deviation)
        point = pp_point(flat, sizes, taus, deviation)

        row = dict(zip(group_cols, group_keys))
        row.update(
            {
                "y": point,
                "ymin": np.quantile(boot, alpha, axis=0),
                "ymax": np.quantile(boot, 1.0 - alpha, axis=0),
                "stat_fn": "pp",
            }
        )
        rows.append(row)

    pp = pd.DataFrame(rows)
    pp["tau"] = [taus] * len(pp)
    pp = pp.explode(["y", "ymin", "ymax", "tau"])
    pp[["y", "ymin", "ymax", "tau"]] = pp[["y", "ymin", "ymax", "tau"]].astype(float)
    return pp
