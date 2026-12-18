"""Deterministic equivalence tests for optimized interval/profile estimators.

The trusted ``core`` implementation and the installed ``rliable`` package are
independent references. Fixed bootstrap replicates make every bootstrap value
and confidence endpoint comparable without relying on synchronized RNG calls.

Grouping follows pandas: sorted keys, missing keys last and kept as a group.
Pandas may display that key as NaN and Polars as null; both are canonicalized
as missing when comparing results. Task/metric NaNs and nulls are both excluded.
"""

from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pytest
from rliable import metrics as rl_metrics

import bearly._pandas as bfast
from bearly import _polars as bpl
from bearly import iqm, mean, median, optimality_gap
from bearly import reference as core

from .reference import rliable_ref as rr

N_SAMPLES = 37
CONFIDENCE = 0.80
TAUS = np.array([-1.0, 0.0, 1.0, 2.0, 4.0])
OPTIMIZED_BACKENDS = [pytest.param(bfast, id="fast"), pytest.param(bpl, id="polars")]
AGGREGATES = [
    pytest.param(iqm, rl_metrics.aggregate_iqm, id="iqm"),
    pytest.param(mean, rl_metrics.aggregate_mean, id="mean"),
    pytest.param(median, rl_metrics.aggregate_median, id="median"),
    pytest.param(
        optimality_gap, rl_metrics.aggregate_optimality_gap, id="optimality_gap"
    ),
    pytest.param(
        ("optimality_gap_2", partial(optimality_gap, gamma=2.0)),
        lambda matrix: rl_metrics.aggregate_optimality_gap(matrix, 2),
        id="optimality_gap_custom_gamma",
    ),
]
RAGGED_TASKS = [
    np.array([0.0, 1.0, 1.0, 2.0]),
    np.array([3.0, 4.0]),
    np.array([1.0, 2.0, 4.0]),
]
HP_MATRIX = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 4.0]])
# Deliberately unsorted. Every retained group has two single-run tasks.
GROUPING_ROWS = [
    ("B", 1, "task_z", 2.0),
    (None, 0, "task_b", -1.0),
    ("A", 1, "task_z", 1.0),
    ("A", 0, "task_b", 0.0),
    ("B", 1, "task_a", 4.0),
    ("A", 0, "task_a", 1.0),
    (None, 0, "task_a", -3.0),
    ("A", 1, "task_y", 2.0),
    # These rows must not contribute to any group or task.
    ("A", 0, None, 100.0),
    ("A", 0, "task_a", np.nan),
    ("B", 1, "task_z", None),
]


@pytest.fixture(
    params=[
        pytest.param((1, 1, 1.0, False, False, 11), id="single_task_single_run"),
        pytest.param((1, 4, 1.0, True, False, 12), id="single_run_per_task"),
        pytest.param((6, 1, 1.0, True, False, 13), id="single_task_with_ties"),
        pytest.param((5, 4, 1.0, True, False, 14), id="individual_and_all_ties"),
        pytest.param((4, 3, 1.0, False, True, 15), id="constant_scores"),
        pytest.param((7, 6, 1e6, False, False, 16), id="large_magnitudes"),
        pytest.param((7, 5, 1e-6, False, False, 17), id="small_magnitudes"),
    ]
)
def matrix(request):
    runs, tasks, scale, ties, constant, seed = request.param
    rng = np.random.default_rng(seed)
    result = rng.uniform(-scale, scale, size=(runs, tasks))
    if ties:
        result = np.rint(result)
    if constant:
        result.fill(2.0)
    return result


def one_group_df(matrix: np.ndarray) -> pd.DataFrame:
    rows = [
        ("G", f"task_{task}", run, matrix[run, task])
        for run in range(matrix.shape[0])
        for task in range(matrix.shape[1])
    ]
    return pd.DataFrame(rows, columns=["agent", "task", "run", "score"])


def ragged_df() -> pd.DataFrame:
    rows = [
        ("G", f"task_{task}", run, score)
        for task, scores in enumerate(RAGGED_TASKS)
        for run, score in enumerate(scores)
    ]
    return pd.DataFrame(rows, columns=["agent", "task", "run", "score"])


def grouping_df() -> pd.DataFrame:
    return pd.DataFrame(
        GROUPING_ROWS, columns=["agent", "step", "task", "score"]
    ).assign(run=0)


def hyperparameter_df() -> pd.DataFrame:
    rows = [
        (agent, optimizer, width, step, f"task_{task}", run, HP_MATRIX[run, task])
        for agent in ("A", "B")
        for optimizer in ("adam", "sgd")
        for width in (32, 64)
        for step in (0, 1)
        for run in range(HP_MATRIX.shape[0])
        for task in range(HP_MATRIX.shape[1])
    ]
    return pd.DataFrame(
        rows,
        columns=["agent", "optimizer", "width", "step", "task", "run", "score"],
    )


def _tasks(matrix):
    return [matrix[:, task] for task in range(matrix.shape[1])]


def _resampled_tasks(tasks, seed=1234):
    """Generate replicates indexed [sample][task][run]."""
    rng = np.random.default_rng(seed)
    per_task = [
        task[rng.integers(0, len(task), size=(N_SAMPLES, len(task)))] for task in tasks
    ]
    return [
        [per_task[task_index][sample] for task_index in range(len(tasks))]
        for sample in range(N_SAMPLES)
    ]


def _patch_core_resamples(monkeypatch, samples):
    remaining = iter(samples)
    monkeypatch.setattr(
        core,
        "_generate_stratified_bootstrap",
        lambda data, rng: next(remaining),
    )


def _patch_backend_resamples(monkeypatch, backend, samples):
    remaining = iter(samples)

    def resample_stacked(tasks, n_samples, rng):
        group_samples = [next(remaining) for _ in range(n_samples)]
        sizes = np.array([len(task) for task in group_samples[0]])
        stacked = np.stack([np.concatenate(sample) for sample in group_samples])
        return stacked, sizes

    monkeypatch.setattr(backend, "resample_stacked", resample_stacked)


def _backend_frame(df, backend):
    return pl.from_pandas(df) if backend is bpl else df


def _call_interval(monkeypatch, backend, df, stat, samples, group_cols=None):
    _patch_core_resamples(monkeypatch, samples)  # Also drives fallback stats.
    if backend is not core:
        _patch_backend_resamples(monkeypatch, backend, samples)
    return backend.get_interval_estimates(
        _backend_frame(df, backend),
        stat,
        "score",
        "task",
        group_cols or ["agent"],
        n_samples=N_SAMPLES,
        confidence=CONFIDENCE,
    )


def _call_profiles(monkeypatch, backend, df, samples, deviation, group_cols=None):
    _patch_core_resamples(monkeypatch, samples)
    if backend is not core:
        _patch_backend_resamples(monkeypatch, backend, samples)
    return backend.get_performance_profiles(
        _backend_frame(df, backend),
        TAUS,
        "score",
        "task",
        group_cols or ["agent"],
        deviation=deviation,
        n_samples=N_SAMPLES,
        confidence=CONFIDENCE,
    )


def _estimate_values(result):
    return [result[column].to_numpy() for column in ("y", "ymin", "ymax")]


def _assert_estimates_match(result, expected):
    for actual, wanted in zip(_estimate_values(result), expected):
        np.testing.assert_allclose(actual, wanted, rtol=1e-12, atol=1e-12)


def _assert_estimates_equal(actual, expected):
    for actual_values, expected_values in zip(
        _estimate_values(actual), _estimate_values(expected)
    ):
        np.testing.assert_allclose(
            actual_values, expected_values, rtol=1e-12, atol=1e-12
        )


def _canonical_frame(result, group_cols):
    df = result.to_pandas() if isinstance(result, pl.DataFrame) else result.copy()
    # NaN (pandas) and null (Polars) are the same public missing-group concept.
    for column in group_cols:
        df[column] = df[column].map(
            lambda value: "__missing__" if pd.isna(value) else value
        )
    return df.reset_index(drop=True)


def _assert_frames_match(actual, expected, group_cols):
    actual = _canonical_frame(actual, group_cols)
    expected = _canonical_frame(expected, group_cols)
    assert actual.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def task_range(tasks):
    """A custom aggregate which must take the ordinary per-sample path."""
    return float(np.mean([np.ptp(task) for task in tasks]))


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize(("stat", "rliable_stat"), AGGREGATES)
def test_interval_estimates_match_core_and_rliable(
    monkeypatch, matrix, backend, stat, rliable_stat
):
    df = one_group_df(matrix)
    samples = _resampled_tasks(_tasks(matrix))
    matrices = [np.column_stack(sample) for sample in samples]
    boot_estimates = np.array([rliable_stat(sample) for sample in matrices])
    alpha = (1.0 - CONFIDENCE) / 2.0
    expected = (
        rliable_stat(matrix),
        *np.quantile(boot_estimates, [alpha, 1.0 - alpha]),
    )

    core_result = _call_interval(monkeypatch, core, df, stat, samples)
    optimized_result = _call_interval(monkeypatch, backend, df, stat, samples)

    _assert_estimates_match(core_result, expected)
    _assert_estimates_match(optimized_result, expected)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("stat", [mean, median], ids=["mean", "median"])
def test_ragged_interval_estimates_match_core(monkeypatch, backend, stat):
    df = ragged_df()
    samples = _resampled_tasks(RAGGED_TASKS)

    core_result = _call_interval(monkeypatch, core, df, stat, samples)
    optimized_result = _call_interval(monkeypatch, backend, df, stat, samples)

    _assert_estimates_equal(optimized_result, core_result)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
def test_custom_interval_stat_fallback_matches_core(monkeypatch, matrix, backend):
    df = one_group_df(matrix)
    samples = _resampled_tasks(_tasks(matrix))

    core_result = _call_interval(monkeypatch, core, df, task_range, samples)
    optimized_result = _call_interval(monkeypatch, backend, df, task_range, samples)

    _assert_estimates_equal(optimized_result, core_result)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("deviation", ["run_score", "mean_score"])
def test_performance_profiles_match_core_and_rliable(
    monkeypatch, matrix, backend, deviation
):
    df = one_group_df(matrix)
    samples = _resampled_tasks(_tasks(matrix))
    matrices = [np.column_stack(sample) for sample in samples]
    profile_fn = (
        rr.rliable_perf_profile
        if deviation == "run_score"
        else rr.rliable_avg_perf_profile
    )
    boot_estimates = np.stack([profile_fn(sample, TAUS) for sample in matrices])
    alpha = (1.0 - CONFIDENCE) / 2.0
    expected = (
        profile_fn(matrix, TAUS),
        *np.quantile(boot_estimates, [alpha, 1.0 - alpha], axis=0),
    )

    core_result = _call_profiles(monkeypatch, core, df, samples, deviation)
    optimized_result = _call_profiles(monkeypatch, backend, df, samples, deviation)

    _assert_estimates_match(core_result, expected)
    _assert_estimates_match(optimized_result, expected)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("deviation", ["run_score", "mean_score"])
def test_ragged_performance_profiles_match_core(monkeypatch, backend, deviation):
    df = ragged_df()
    samples = _resampled_tasks(RAGGED_TASKS)

    core_result = _call_profiles(monkeypatch, core, df, samples, deviation)
    optimized_result = _call_profiles(monkeypatch, backend, df, samples, deviation)

    _assert_estimates_equal(optimized_result, core_result)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("group_cols", [["agent"], ["agent", "step"]])
@pytest.mark.parametrize("estimator", ["interval", "profiles"])
def test_grouping_order_keys_and_unsorted_inputs_match_core(
    backend, group_cols, estimator
):
    """Grouping must not depend on row order or Polars partition ordering."""
    df = grouping_df()
    if estimator == "interval":
        core_result = core.get_interval_estimates(
            df,
            mean,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            n_samples=19,
            confidence=CONFIDENCE,
        )
        optimized_result = backend.get_interval_estimates(
            _backend_frame(df, backend),
            mean,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            n_samples=19,
            confidence=CONFIDENCE,
        )
    else:
        core_result = core.get_performance_profiles(
            df,
            TAUS,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            n_samples=19,
            confidence=CONFIDENCE,
        )
        optimized_result = backend.get_performance_profiles(
            _backend_frame(df, backend),
            TAUS,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            n_samples=19,
            confidence=CONFIDENCE,
        )

    # Every retained task has one run, so both CIs collapse independently of RNG.
    _assert_frames_match(optimized_result, core_result, group_cols)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("estimator", ["interval", "profiles"])
def test_nan_task_null_and_nan_metric_rows_match_core(backend, estimator):
    """Polars drop_nulls alone is insufficient: pandas also drops NaNs."""
    df = pd.DataFrame(
        {
            "agent": ["A"] * 5,
            "task": [2.0, np.nan, 1.0, 1.0, 2.0],
            "run": [0, 0, 0, 1, 1],
            "score": [7.0, 100.0, 5.0, np.nan, None],
        }
    )
    if estimator == "interval":
        core_result = core.get_interval_estimates(
            df,
            mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=19,
            confidence=CONFIDENCE,
        )
        optimized_result = backend.get_interval_estimates(
            _backend_frame(df, backend),
            mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=19,
            confidence=CONFIDENCE,
        )
    else:
        core_result = core.get_performance_profiles(
            df,
            TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=19,
            confidence=CONFIDENCE,
        )
        optimized_result = backend.get_performance_profiles(
            _backend_frame(df, backend),
            TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=19,
            confidence=CONFIDENCE,
        )

    _assert_frames_match(optimized_result, core_result, ["agent"])


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
def test_supported_empty_interval_input_matches_core(backend):
    df = pd.DataFrame(
        {
            "agent": pd.Series(dtype=str),
            "task": pd.Series(dtype=str),
            "run": pd.Series(dtype=int),
            "score": pd.Series(dtype=float),
        }
    )
    expected = core.get_interval_estimates(
        df, mean, metric_col="score", task_col="task", group_cols=["agent"]
    )
    actual = backend.get_interval_estimates(
        _backend_frame(df, backend),
        mean,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
    )

    assert len(actual) == 0
    assert list(actual.columns) == list(expected.columns)


@pytest.mark.parametrize("backend", OPTIMIZED_BACKENDS)
@pytest.mark.parametrize("estimator", ["interval", "profiles"])
def test_cis_support_arbitrary_hyperparameter_grouping(monkeypatch, backend, estimator):
    """Additional HP columns must not change task resampling within groups."""
    df = hyperparameter_df()
    group_cols = ["agent", "optimizer", "width", "step"]
    num_groups = df[group_cols].drop_duplicates().shape[0]
    samples = _resampled_tasks(_tasks(HP_MATRIX)) * num_groups

    if estimator == "interval":
        core_result = _call_interval(
            monkeypatch, core, df, mean, samples, group_cols=group_cols
        )
        optimized_result = _call_interval(
            monkeypatch, backend, df, mean, samples, group_cols=group_cols
        )
    else:
        core_result = _call_profiles(
            monkeypatch, core, df, samples, "run_score", group_cols=group_cols
        )
        optimized_result = _call_profiles(
            monkeypatch, backend, df, samples, "run_score", group_cols=group_cols
        )

    _assert_frames_match(optimized_result, core_result, group_cols)
