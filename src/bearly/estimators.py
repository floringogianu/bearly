"""Public estimators dispatching to the optimized pandas and Polars backends.

The original pandas implementation is preserved as an independent oracle in
`bearly.reference`; normal dispatch never uses it.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Literal

from .stat import AggregateStat, PairedStat, R

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl

__all__ = (
    "get_interval_estimates",
    "get_paired_interval_estimates",
    "get_performance_profiles",
)


def _backend_for(df: object) -> ModuleType:
    """Return the optimized estimator module for a pandas or Polars DataFrame."""
    import pandas as pd

    if isinstance(df, pd.DataFrame):
        from . import _pandas

        return _pandas

    try:
        import polars as pl
    except ModuleNotFoundError as exc:
        if exc.name != "polars":
            raise
        raise TypeError(
            f"Unsupported frame type {type(df).__module__}.{type(df).__qualname__}; "
            "expected pandas.DataFrame or polars.DataFrame. "
            "Install Polars support with `pip install 'bearly[polars]'`."
        ) from None

    if isinstance(df, pl.DataFrame):
        from . import _polars

        return _polars

    raise TypeError(
        f"Unsupported frame type {type(df).__module__}.{type(df).__qualname__}; "
        "expected pandas.DataFrame or polars.DataFrame."
    )


def get_interval_estimates(
    df: pd.DataFrame | pl.DataFrame,
    stat: AggregateStat[R] | tuple[str, AggregateStat[R]],
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pd.DataFrame | pl.DataFrame:
    """Bootstrap confidence intervals for an aggregate statistic.

    Accepts a pandas or Polars DataFrame and returns a frame of the same
    family. Built-in statistics run through the optimized batch backend;
    custom callables are still supported.

    Args:
        df: Benchmark rows containing the task, metric and grouping columns.
        stat: Aggregate statistic or ``(name, callable)`` pair.
        metric_col: Column holding per-run scores.
        task_col: Column holding task identifiers.
        group_cols: Columns to group independently over.
        n_samples: Number of stratified bootstrap samples (default 2000).
        confidence: Confidence level in (0, 1) (default 0.95).
        progress: Show a tqdm progress bar (default False).

    Returns:
        Same-family DataFrame with columns
        ``[*group_cols, "y", "ymin", "ymax", "stat_fn"]``.
    """
    backend = _backend_for(df)
    return backend.get_interval_estimates(
        df,
        stat,
        metric_col=metric_col,
        task_col=task_col,
        group_cols=group_cols,
        n_samples=n_samples,
        confidence=confidence,
        progress=progress,
    )


def get_paired_interval_estimates(
    df: pd.DataFrame | pl.DataFrame,
    compared: tuple[str, str, str],
    task_col: str,
    metric_col: str,
    stat: PairedStat | tuple[str, PairedStat] | None = None,
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pd.DataFrame | pl.DataFrame:
    """Bootstrap confidence intervals for a paired comparison.

    Accepts a pandas or Polars DataFrame and returns a frame of the same
    family. The default statistic is probability of improvement,
    ``P(other > baseline)``.

    Args:
        df: Benchmark rows containing the compared algorithms, tasks and metric.
        compared: Tuple ``(algo_col, baseline_algo, other_algo)``.
        task_col: Column used to align tasks between the two algorithms.
        metric_col: Column holding per-run scores.
        stat: Paired statistic or ``(name, callable)``; None selects
            probability of improvement.
        n_samples: Number of bootstrap samples (default 2000).
        confidence: Confidence level in (0, 1) (default 0.95).
        progress: Show a tqdm progress bar (default False).

    Returns:
        Same-family DataFrame with columns
        ``["X", "Y", "y", "ymin", "ymax", "stat_fn"]``, where ``X`` is the
        baseline and ``Y`` the other algorithm.
    """
    backend = _backend_for(df)
    return backend.get_paired_interval_estimates(
        df,
        compared=compared,
        task_col=task_col,
        metric_col=metric_col,
        stat=stat,
        n_samples=n_samples,
        confidence=confidence,
        progress=progress,
    )


def get_performance_profiles(
    df: pd.DataFrame | pl.DataFrame,
    tau_values: np.ndarray | None,
    metric_col: str,
    task_col: str,
    group_cols: list[str],
    deviation: Literal["run_score", "mean_score"] = "run_score",
    n_samples: int = 2000,
    confidence: float = 0.95,
    progress: bool = False,
) -> pd.DataFrame | pl.DataFrame:
    """Bootstrap confidence intervals for performance profiles.

    Accepts a pandas or Polars DataFrame and returns a frame of the same
    family, exploded to one row per group and tau threshold.

    Args:
        df: Benchmark rows containing tasks, metric and grouping columns.
        tau_values: Threshold grid; None uses 101 evenly spaced values in [0, 1].
        metric_col: Column holding per-run scores.
        task_col: Column holding task identifiers.
        group_cols: Columns to group independently over.
        deviation: ``"run_score"`` over all runs (default) or
            ``"mean_score"`` over task means.
        n_samples: Number of bootstrap samples (default 2000).
        confidence: Confidence level in (0, 1) (default 0.95).
        progress: Show a tqdm progress bar (default False).

    Returns:
        Same-family DataFrame with columns
        ``[*group_cols, "y", "ymin", "ymax", "stat_fn", "tau"]``.
    """
    backend = _backend_for(df)
    return backend.get_performance_profiles(
        df,
        tau_values,
        metric_col=metric_col,
        task_col=task_col,
        group_cols=group_cols,
        deviation=deviation,
        n_samples=n_samples,
        confidence=confidence,
        progress=progress,
    )
