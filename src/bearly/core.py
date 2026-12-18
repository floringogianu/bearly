import functools
import sys
from time import monotonic
from typing import Literal, cast

import numpy as np
import pandas as pd
from tqdm import tqdm

from .stat import (
    AggregateStat,
    BootAggregate,
    PairedStat,
    R,
    Tasks,
    set_performance_at_tau_stat,
)

__all__ = (
    "get_interval_estimates",
    "get_paired_interval_estimates",
    "get_performance_profiles",
)

_OUTPUT_COLS = ("y", "ymin", "ymax", "stat_fn")


def _resolve_stat(stat):
    """Normalize a stat specification into a ``(name, callable)`` pair.

    Accepts any callable: plain functions use ``__name__``,
    ``functools.partial`` is named after the (recursively unwrapped)
    underlying callable, and other callable instances are named after their
    type. An explicit ``(name, stat)`` tuple always wins.
    """
    if isinstance(stat, tuple):
        return stat
    fn = stat
    while isinstance(fn, functools.partial):
        fn = fn.func
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str) or not name:
        name = type(fn).__name__
    return name, stat


def _validate_confidence(confidence: float) -> None:
    if not (0.0 < confidence < 1.0):
        raise ValueError(
            f"confidence must lie in the open interval (0, 1), got {confidence!r}"
        )


def _check_group_col_collisions(
    group_cols: list[str], extra_reserved: tuple[str, ...] = ()
) -> None:
    reserved = {*_OUTPUT_COLS, *extra_reserved}
    collisions = [col for col in group_cols if col in reserved]
    if collisions:
        raise ValueError(
            f"group_cols {collisions} collide with reserved output columns "
            f"{sorted(reserved)}; rename the grouping column(s)"
        )


def _task_sort_key(value) -> tuple[str, str]:
    """Deterministic global order for heterogeneous (but hashable and
    mutually comparable-by-equality) task labels."""
    return (type(value).__name__, repr(value))


def _empty_aggregate_frame(group_cols: list[str], extra_cols: tuple[str, ...] = ()):
    """Empty result with the full output schema and sensible dtypes."""
    cols = [*group_cols, *_OUTPUT_COLS, *extra_cols]
    float_cols = {"y", "ymin", "ymax", "tau"}
    return pd.DataFrame(
        {
            col: pd.Series(dtype=np.float64 if col in float_cols else object)
            for col in cols
        }
    )


def _generate_stratified_bootstrap(data: Tasks, rng: np.random.Generator) -> Tasks:
    """Resamples runs within each Task with replacement."""
    resampled_data = []
    for task_runs in data:
        n = len(task_runs)
        indices = rng.integers(0, n, size=n)
        resampled_data.append(task_runs[indices])
    return resampled_data


def _compute_interval_estimates(
    data: Tasks,
    metric_fn: AggregateStat[R],
    n_samples: int = 2000,
    confidence: float = 0.95,
) -> BootAggregate[R]:
    rng = np.random.default_rng()

    # TODO: can this be faster?
    boot_estimates = np.array(
        [metric_fn(_generate_stratified_bootstrap(data, rng)) for _ in range(n_samples)]
    )

    alpha = (1.0 - confidence) / 2.0
    lower = np.quantile(boot_estimates, alpha, axis=0)
    upper = np.quantile(boot_estimates, 1.0 - alpha, axis=0)

    point_estimate = metric_fn(data)

    return cast(BootAggregate[R], BootAggregate(point_estimate, lower, upper))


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
    """Uses stratified sampling over tasks to compute aggregates and confidence
    intervals using variouse statistical estimates.

    How it works:
        1. groups by `group_cols`.
        2. converts each group into `Tasks` (`list[np.ndarray]`).
        3. runs the bootstrap.
        4. returns a DataFrame with CIs.

    Args:
        df: tabular data with columns containing:

                - algorithms such as agents or models,
                - tasks such as games or datasets,
                - normalised_values such as accuracy, returns, etc.

            Optionaly, it can also contain columns such as:

                - ticks, suchs as steps or epochs
                - hyperparameters over which to group by

            !! We assume at least a column to be grouped over (such as
            algorithms or ticks).
            TODO: Maybe relax on this assumption?

        stat:       function (and its name) used for aggregating over runs and tasks.
        metric_col: column which contains the evaluations, eg.: `hns`, `val_acc`, etc.
        task_col:   column which contains the tasks, eg.: `game`, `dataset`, etc.
        group_cols: list of columns over which we want to apply this function
            independently, eg.: [`agent`, `step`] or [`model`, `epoch`].
        n_samples:  how many times we apply the procedure of sampling measurements of tasks.
        confidence: confidence interval value

        progress: whether to display tqdm progress bars. When False, prints
            periodic status updates and a final completion message (default: False).

    Returns:
        DataFrame: containing y, ymin, ymax, stat_fn
    """
    _validate_confidence(confidence)
    _check_group_col_collisions(group_cols)
    fname, stat = _resolve_stat(stat)
    results = []

    # rows with a missing task or metric value cannot take part in the bootstrap
    # and would silently corrupt NaN-sensitive stat functions (e.g. trim_mean).
    df = df.dropna(subset=[task_col, metric_col])

    # group by the high-level identifiers (e.g., algorithm, checkpoint)
    grouped = df.groupby(group_cols, dropna=False)
    last_status = monotonic()

    for group_index, (group_keys, sub_df) in enumerate(
        tqdm(grouped, f"{fname:<16s}", disable=not progress), start=1
    ):
        # handle single vs multiple group columns
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)

        # convert DataFrame to Tasks
        # sort by task to ensure deterministic ordering
        sub_df = sub_df.sort_values(task_col)

        # result is [Array(Run1, Run2...), Array(Run1...), ...]
        task_groups = sub_df.groupby(task_col, sort=False)[metric_col]
        benchmark_data: Tasks = [vals.to_numpy() for _, vals in task_groups]

        # 3. Call the Fast Pure Function
        stats = _compute_interval_estimates(
            benchmark_data, stat, n_samples=n_samples, confidence=confidence
        )

        # 4. Reconstruct Result Row
        row: dict[str, object] = dict(zip(group_cols, group_keys))
        row.update(
            {
                "y": stats.point_estimate,
                "ymin": stats.ci_lower,
                "ymax": stats.ci_upper,
                "stat_fn": fname,
            }
        )
        results.append(row)
        if not progress:
            now = monotonic()
            if group_index == len(grouped) or now - last_status >= 10:
                group_label = ", ".join(
                    f"{col}={value}" for col, value in zip(group_cols, group_keys)
                )
                print(
                    f"Processed {group_index}/{len(grouped)} groups "
                    f"(latest: {group_label})",
                    file=sys.stderr,
                    flush=True,
                )
                last_status = now

    if not results:
        return _empty_aggregate_frame(group_cols)
    return pd.DataFrame(results, columns=[*group_cols, *_OUTPUT_COLS])


def _compute_paired_estimates(
    baseline,
    other,
    stat_fn: PairedStat,
    n_samples: int = 2000,
    confidence: float = 0.95,
    pair_name: str = "",
    progress: bool = False,
) -> BootAggregate[float]:
    """Compute estimate on paired identifiers, such as two algorithms using a
    paired aggregation function. For example, the probability of improvement.
    """
    rng = np.random.default_rng()

    estimates = []
    comparison = pair_name or "paired comparison"
    last_status = monotonic()

    for sample_index, _ in enumerate(
        tqdm(range(n_samples), f"{pair_name:<16s}", disable=not progress), start=1
    ):
        # generate independent new bootstrap samples for both
        # TODO: think wether we would want to have the same indices for paired
        # seeds.
        boot_base = _generate_stratified_bootstrap(baseline, rng)
        boot_new = _generate_stratified_bootstrap(other, rng)

        # compute the stat on the resampled pair
        estimates.append(stat_fn(boot_base, boot_new))
        if not progress:
            now = monotonic()
            if sample_index == n_samples or now - last_status >= 10:
                print(
                    f"Processed {comparison}: {sample_index}/{n_samples} "
                    "bootstrap samples",
                    file=sys.stderr,
                    flush=True,
                )
                last_status = now

    # percentiles
    boot_estimates = np.array(estimates)
    alpha = (1.0 - confidence) / 2.0
    lower = np.quantile(boot_estimates, alpha)
    upper = np.quantile(boot_estimates, 1.0 - alpha)
    # point estimate
    point_estimate = stat_fn(baseline, other)

    return BootAggregate(point_estimate, lower, upper)


def get_paired_interval_estimates(
    df: pd.DataFrame,
    compared: tuple[str, str, str],
    task_col: str,
    metric_col: str,
    stat: PairedStat | tuple["str", PairedStat],
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pd.DataFrame:
    """Uses stratified sampling to compute probability of improvement of two
    algorithms.

    Args:
        df: tabular data with columns containing:

            - algorithms such as agents or models,
            - tasks such as games or datasets,
            - normalised_values such as accuracy, returns, etc.

        compared: a tuple specifying the column and the
            algorithms compared, eg.: (algo, quicksort, bubblesort)
        task_col: column of tasks
        metric_col: column of values for which we compute the stats

        progress: whether to display tqdm progress bars. When False, prints
            periodic status updates and a final completion message (default: False).

    Returns:
        DataFrame: containing columns [pair, y, ymin, ymax]
    """

    algo_col, baseline_algo, other_algo = compared
    _validate_confidence(confidence)
    fname, stat = _resolve_stat(stat)

    # rows with a missing task cannot take part in label-based alignment and
    # must never silently match each other; metric NaNs are kept so NaN
    # semantics propagate through the paired stat (rliable parity).
    df_base = df.loc[df[algo_col] == baseline_algo].dropna(subset=[task_col])
    df_other = df.loc[df[algo_col] == other_algo].dropna(subset=[task_col])

    # intersection of tasks (Alignment). Task labels may be heterogeneous
    # types, so never apply a global '<' ordering; use a deterministic
    # (type name, repr) key instead.
    base_task_set = set(pd.unique(df_base[task_col]))
    other_task_set = set(pd.unique(df_other[task_col]))
    common_tasks = sorted(base_task_set & other_task_set, key=_task_sort_key)

    if not common_tasks:
        raise ValueError(
            f"No common tasks found between {baseline_algo} and {other_algo}"
        )

    # convert to Tasks -> (list[Trials])
    base_tasks: Tasks = []
    other_tasks: Tasks = []
    grouped_base = df_base.groupby(task_col)
    grouped_new = df_other.groupby(task_col)

    for task in common_tasks:
        base_scores = cast(pd.Series, grouped_base.get_group(task)[metric_col])
        other_scores = cast(pd.Series, grouped_new.get_group(task)[metric_col])
        base_tasks.append(base_scores.to_numpy())
        other_tasks.append(other_scores.to_numpy())

    # compute the bootstrapped paired stats
    result: BootAggregate[float] = _compute_paired_estimates(
        baseline=base_tasks,
        other=other_tasks,
        stat_fn=stat,
        n_samples=n_samples,
        confidence=confidence,
        pair_name=f"p({other_algo} > {baseline_algo})",
        progress=progress,
    )

    return pd.DataFrame(
        {
            "X": [baseline_algo],
            "Y": [other_algo],
            "y": [result.point_estimate],
            "ymin": [result.ci_lower],
            "ymax": [result.ci_upper],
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
    progress: bool = False,
) -> pd.DataFrame:
    """Compute performance profiles over aggregates of tasks for each group.

    Performance profiles allows for visualising the fraction of tasks for which
    an algorithm achieves a normalized score at least equal to a threshold τ.
    This provides a comprehensive view of algorithm performance across the
    entire range of possible scores, capturing both the average performance and
    the robustness of an algorithm across tasks.

    Args:
        df: tabular data containing benchmark results with columns:
            - algorithms such as agents or models,
            - tasks such as games or datasets,
            - normalized values such as accuracy, returns, etc.
            Optionally, it can also contain columns such as:
            - ticks, such as steps or epochs
            - hyperparameters over which to group by
        tau_values: array of normalized score thresholds (τ) to evaluate performance
            at. If None, defaults to 101 evenly spaced values from 0 to 1.
        metric_col: column name containing the normalized scores (e.g., hns,
            val_acc, etc.).
        task_col: column name containing the task identifiers (e.g., game,
            dataset, etc.).
        group_cols: list of column names over which we want to apply this function
            independently, e.g., [agent, step] or [model, epoch].
        n_samples: number of bootstrap samples to use for confidence interval
            estimation (default: 2000).
        confidence: confidence level for the intervals (default: 0.95).

        progress: whether to display tqdm progress bars. When False, prints
            periodic status updates and a final completion message (default: False).

    Returns:
        DataFrame: containing columns [group_cols..., tau, y, ymin, ymax]
            - group_cols: the grouping columns from the input
            - tau: the normalized score threshold
            - y: the fraction of tasks achieving at least τ score
            - ymin, ymax: lower and upper confidence bounds for y
    """
    _validate_confidence(confidence)
    _check_group_col_collisions(group_cols, extra_reserved=("tau",))
    if tau_values is None:
        tau_values = np.linspace(0, 1.0, 101)
    else:
        tau_values = np.asarray(tau_values, dtype=float)
        if tau_values.size == 0:
            raise ValueError("tau_values must contain at least one threshold")
    stat = set_performance_at_tau_stat(tau_values, deviation)

    # y, ymin, ymax are lists now, one value for each tau
    pp = get_interval_estimates(
        df,
        ("pp", stat),
        metric_col,
        task_col,
        group_cols,
        n_samples,
        confidence,
        progress=progress,
    )
    if pp.empty:
        return _empty_aggregate_frame(group_cols, extra_cols=("tau",))
    # add tau as column
    pp["tau"] = [tau_values] * len(pp)
    # explode the lists to one value per row
    pp = pp.explode(["y", "ymin", "ymax", "tau"])
    # somehow these columns end up with dtype object (because of the numpy arrays)
    pp[["y", "ymin", "ymax", "tau"]] = pp[["y", "ymin", "ymax", "tau"]].astype(float)

    return pp
