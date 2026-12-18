"""Polars-native implementations of the core estimators.

Same semantics as `core.get_paired_interval_estimates` and
`core.get_performance_profiles`, backed by the vectorized bootstrap kernels
in `bearly._kernels`:

- probability of improvement is computed directly as
  ``mean([Y > X] + 0.5 * [Y == X])`` over all resampled runs at once, which
  is exactly ``mannwhitneyu_u / (n_x * n_y)`` without the per-task scipy
  call overhead,
- performance profiles broadcast the comparison over the whole tau grid on
  a single flattened score matrix, instead of re-concatenating the scores
  per tau via ``np.vectorize``.

Both functions take and return polars DataFrames. `bearly.fast` is the
pandas equivalent of this module.
"""

from typing import Literal

import numpy as np
import polars as pl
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


def _drop_missing(df: pl.DataFrame, *cols: str) -> pl.DataFrame:
    """Match pandas.dropna for both nulls and floating-point NaNs."""
    missing = pl.lit(False)
    for column in cols:
        predicate = pl.col(column).is_null()
        if df.schema[column] in (pl.Float32, pl.Float64):
            predicate = predicate | pl.col(column).is_nan()
        missing = missing | predicate
    return df.filter(~missing)


def _empty_frame(
    df: pl.DataFrame, group_cols: list[str], *, has_tau: bool = False
) -> pl.DataFrame:
    """Empty result with the full output schema; group columns keep their
    backend-native input dtypes, estimate columns are Float64 and the stat
    name is String (mirroring the core empty-frame contract)."""
    schema = {col: df.schema[col] for col in group_cols}
    schema.update(
        {
            "y": pl.Float64(),
            "ymin": pl.Float64(),
            "ymax": pl.Float64(),
            "stat_fn": pl.String(),
        }
    )
    if has_tau:
        schema["tau"] = pl.Float64()
    return pl.DataFrame(schema=schema)


def _tasks_by_group(
    df: pl.DataFrame,
    group_cols: list[str],
    task_col: str,
    metric_col: str,
) -> list[tuple[tuple[object, ...], Tasks]]:
    """Partition `df` into pandas-style sorted (key_tuple, Tasks) pairs."""
    df = df.sort(group_cols, nulls_last=True, maintain_order=True)
    grouped: dict[tuple[object, ...], pl.DataFrame] = df.partition_by(
        group_cols, maintain_order=True, as_dict=True
    )
    out = []
    for key, sub in grouped.items():
        sub = sub.sort(task_col)
        tasks = [
            vals.get_column(metric_col).to_numpy()
            for _, vals in sub.partition_by(
                task_col, maintain_order=True, as_dict=True
            ).items()
        ]
        out.append((key, tasks))
    return out


def get_interval_estimates(
    df: pl.DataFrame,
    stat: AggregateStat[R] | tuple[str, AggregateStat[R]],
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pl.DataFrame:
    """Interval estimates per group using the shared vectorized kernels.

    Built-in aggregate statistics run over the entire bootstrap in batches.
    Custom statistics retain the core implementation's per-sample fallback.
    """
    _validate_confidence(confidence)
    _check_group_col_collisions(group_cols)
    fname, stat_fn = _resolve_stat(stat)

    df = _drop_missing(df, task_col, metric_col)
    if df.is_empty():
        return _empty_frame(df, group_cols)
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

    return pl.DataFrame(results)


def get_paired_interval_estimates(
    df: pl.DataFrame,
    compared: tuple[str, str, str],
    task_col: str,
    metric_col: str,
    stat: PairedStat | tuple[str, PairedStat] | None = None,
    n_samples: int = 2000,
    confidence: float = 0.95,
) -> pl.DataFrame:
    """Probability of improvement of one algorithm over another, with CIs.

    Same contract as `bearly.core.get_paired_interval_estimates`, except it
    takes and returns polars DataFrames.

    Args:
        df: tabular data with at least the algorithm column, `task_col` and
            `metric_col`.
        compared: tuple of (algorithm column, baseline name, other name),
            eg. ("agent", "DQN", "Rainbow").
        task_col: column of tasks used to align the two algorithms.
        metric_col: column of the compared metric.
        stat: paired stat between the two aligned `Tasks`. If None (default),
            a vectorized probability-of-improvement is used; equal values and
            results to `bearly.probability_of_improvement`, but without the
            per-sample scipy overhead. Any other callable falls back to the
            plain per-sample bootstrap loop.
        n_samples: number of bootstrap samples.
        confidence: confidence interval value.

    Returns:
        DataFrame: columns [X, Y, y, ymin, ymax, stat_fn].
    """
    algo_col, baseline_algo, other_algo = compared
    _validate_confidence(confidence)

    # rows with a missing task cannot take part in label-based alignment and
    # must never silently match each other; metric NaNs are kept so NaN
    # semantics propagate through the paired stat (same as core).
    df_base = _drop_missing(df.filter(pl.col(algo_col) == baseline_algo), task_col)
    df_other = _drop_missing(df.filter(pl.col(algo_col) == other_algo), task_col)

    base_by_task = {
        key[0]: vals.get_column(metric_col).to_numpy()
        for key, vals in df_base.partition_by(
            task_col, maintain_order=True, as_dict=True
        ).items()
    }
    other_by_task = {
        key[0]: vals.get_column(metric_col).to_numpy()
        for key, vals in df_other.partition_by(
            task_col, maintain_order=True, as_dict=True
        ).items()
    }
    # task labels may be heterogeneous types: never apply a global '<' order
    common_tasks = sorted(set(base_by_task) & set(other_by_task), key=_task_sort_key)
    if not common_tasks:
        raise ValueError(
            f"No common tasks found between {baseline_algo} and {other_algo}"
        )

    base_tasks = [base_by_task[t] for t in common_tasks]
    other_tasks = [other_by_task[t] for t in common_tasks]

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

    return pl.DataFrame(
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
    df: pl.DataFrame,
    tau_values: np.ndarray | None,
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    deviation: Literal["run_score", "mean_score"] = "run_score",
    n_samples: int = 2000,
    confidence: float = 0.95,
) -> pl.DataFrame:
    """Performance profiles per group, with CIs, as a polars DataFrame.

    Same contract as `bearly.core.get_performance_profiles`, except it takes
    and returns polars DataFrames. Each bootstrap sample is scored against
    the whole tau grid with a single broadcast comparison instead of an
    `np.vectorize` loop that re-concatenates the scores per tau.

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

    df = _drop_missing(df, task_col, metric_col)
    if df.is_empty():
        return _empty_frame(df, group_cols, has_tau=True)
    alpha = (1.0 - confidence) / 2.0

    rows = []
    for key, tasks in _tasks_by_group(df, group_cols, task_col, metric_col):
        rng = np.random.default_rng()
        flat = np.concatenate(tasks)

        stacked, sizes = resample_stacked(tasks, n_samples, rng)
        boot = pp_boot(stacked, sizes, taus, deviation)
        point = pp_point(flat, sizes, taus, deviation)

        rows.append(
            {
                **dict(zip(group_cols, key)),
                "y": point.tolist(),
                "ymin": np.quantile(boot, alpha, axis=0).tolist(),
                "ymax": np.quantile(boot, 1.0 - alpha, axis=0).tolist(),
                "stat_fn": "pp",
                "tau": taus.tolist(),
            }
        )

    return pl.DataFrame(rows).explode(["y", "ymin", "ymax", "tau"])
