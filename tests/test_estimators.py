"""Public estimator API: pandas and Polars dispatch, results and errors."""

import builtins

import numpy as np
import pandas as pd
import polars as pl
import pytest

import bearly

from .conftest import make_df

TAUS = np.array([0.0, 1.0, 3.0, 4.0, 5.0])


@pytest.fixture
def final_df() -> pd.DataFrame:
    df = make_df()
    return df[df["step"] == 0]


def _frame(df: pd.DataFrame, backend: str):
    return df if backend == "pandas" else pl.from_pandas(df)


def _columns(result) -> list[str]:
    return list(result.columns)


def _records(result) -> list[dict]:
    if isinstance(result, pl.DataFrame):
        return result.to_dicts()
    return result.to_dict(orient="records")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_interval_estimates_hand_known_and_same_family(backend, final_df):
    result = bearly.get_interval_estimates(
        _frame(final_df, backend),
        bearly.mean,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=100,
    )
    assert isinstance(result, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert _columns(result) == ["agent", "y", "ymin", "ymax", "stat_fn"]

    rows = {row["agent"]: row for row in _records(result)}
    assert set(rows) == {"A", "B"}
    # A task means: t1=(3+4+5)/3=4.0, t2=(1+3)/2=2.0 -> y=3.0
    assert rows["A"]["y"] == pytest.approx(3.0)
    assert rows["B"]["y"] == pytest.approx(4.0)
    assert rows["A"]["stat_fn"] == "mean"
    # B is constant 4.0, so every resample is 4.0 and its CI pins there
    assert rows["B"]["ymin"] == pytest.approx(4.0)
    assert rows["B"]["ymax"] == pytest.approx(4.0)
    assert 1.0 <= rows["A"]["ymin"] <= rows["A"]["ymax"] <= 5.0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_paired_interval_estimates_default_stat(backend, final_df):
    result = bearly.get_paired_interval_estimates(
        _frame(final_df, backend),
        compared=("agent", "A", "B"),
        task_col="task",
        metric_col="score",
        n_samples=100,
    )
    assert isinstance(result, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert _columns(result) == ["X", "Y", "y", "ymin", "ymax", "stat_fn"]

    row = _records(result)[0]
    assert row["X"] == "A"
    assert row["Y"] == "B"
    assert row["stat_fn"] == "probability_of_improvement"
    # t1: B={4} vs A={3,4,5} -> (1 + 0.5 + 0)/3 = 0.5
    # t2: B={4} vs A={1,3} -> 1.0; mean over tasks = 0.75
    assert row["y"] == pytest.approx(0.75)
    assert 0.0 <= row["ymin"] <= row["ymax"] <= 1.0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_performance_profiles_hand_known_and_same_family(backend, final_df):
    result = bearly.get_performance_profiles(
        _frame(final_df, backend),
        tau_values=TAUS,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=100,
    )
    assert isinstance(result, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert _columns(result) == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]

    records = _records(result)
    assert len(records) == 2 * len(TAUS)
    assert {row["stat_fn"] for row in records} == {"pp"}

    a = sorted((r for r in records if r["agent"] == "A"), key=lambda r: r["tau"])
    b = sorted((r for r in records if r["agent"] == "B"), key=lambda r: r["tau"])
    # A runs: {1,3,3,4,5}; B runs: {4,4,4}; profile is fraction > tau
    np.testing.assert_allclose(
        [row["y"] for row in a], [1.0, 0.8, 0.4, 0.2, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        [row["y"] for row in b], [1.0, 1.0, 1.0, 0.0, 0.0], atol=1e-12
    )
    assert all(0.0 <= row["ymin"] <= row["ymax"] <= 1.0 for row in records)
    # B is constant, so every bootstrap sample has the same profile
    assert all(row["ymin"] == pytest.approx(row["y"]) for row in b)
    assert all(row["ymax"] == pytest.approx(row["y"]) for row in b)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_progress_true_enables_tqdm_for_all_estimators(backend, final_df, capsys):
    frame = _frame(final_df, backend)

    interval = bearly.get_interval_estimates(
        frame,
        bearly.mean,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=10,
        progress=True,
    )
    assert "%" in capsys.readouterr().err

    paired = bearly.get_paired_interval_estimates(
        frame,
        compared=("agent", "A", "B"),
        task_col="task",
        metric_col="score",
        n_samples=10,
        progress=True,
    )
    assert "%" in capsys.readouterr().err

    profiles = bearly.get_performance_profiles(
        frame,
        tau_values=TAUS,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=10,
        progress=True,
    )
    assert "%" in capsys.readouterr().err

    assert isinstance(interval, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert _records(paired)[0]["y"] == pytest.approx(0.75)
    assert len(_records(profiles)) == 2 * len(TAUS)


def test_paired_custom_stat_and_profile_deviation(final_df):
    def mean_difference(baseline, other):
        return float(np.mean(np.concatenate(other)) - np.mean(np.concatenate(baseline)))

    paired = bearly.get_paired_interval_estimates(
        final_df,
        compared=("agent", "A", "B"),
        task_col="task",
        metric_col="score",
        stat=mean_difference,
        n_samples=10,
    )
    assert paired.loc[0, "stat_fn"] == "mean_difference"
    # B is always 4.0; A pooled runs {1,3,3,4,5} average 3.2 -> 0.8
    assert paired.loc[0, "y"] == pytest.approx(0.8)

    profiles = bearly.get_performance_profiles(
        final_df,
        tau_values=np.array([0.0, 2.0, 4.0]),
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        deviation="mean_score",
        n_samples=10,
    )
    a = profiles[profiles["agent"] == "A"].sort_values("tau")
    # A task means are 4.0 (t1) and 2.0 (t2)
    np.testing.assert_allclose(a["y"].to_numpy(), [1.0, 0.5, 0.0], atol=1e-12)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("emptiness", ["empty", "all_missing"])
def test_empty_interval_estimates_keep_schema(backend, emptiness):
    df = make_df()
    df = df.iloc[0:0] if emptiness == "empty" else df.assign(score=np.nan)

    result = bearly.get_interval_estimates(
        _frame(df, backend),
        bearly.mean,
        metric_col="score",
        task_col="task",
        group_cols=["agent", "step"],
        n_samples=10,
    )
    assert isinstance(result, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert len(result) == 0
    assert _columns(result) == ["agent", "step", "y", "ymin", "ymax", "stat_fn"]
    if backend == "polars":
        assert result.schema["agent"] == pl.String
        assert result.schema["step"] == pl.Int64
        assert result.schema["y"] == pl.Float64
        assert result.schema["ymin"] == pl.Float64
        assert result.schema["ymax"] == pl.Float64
        assert result.schema["stat_fn"] == pl.String
    else:
        assert pd.api.types.is_float_dtype(result["y"])
        assert pd.api.types.is_float_dtype(result["ymin"])
        assert pd.api.types.is_float_dtype(result["ymax"])


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("emptiness", ["empty", "all_missing"])
def test_empty_performance_profiles_keep_schema(backend, emptiness):
    df = make_df()
    df = df.iloc[0:0] if emptiness == "empty" else df.assign(score=np.nan)

    result = bearly.get_performance_profiles(
        _frame(df, backend),
        tau_values=TAUS,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=10,
    )
    assert isinstance(result, pl.DataFrame if backend == "polars" else pd.DataFrame)
    assert len(result) == 0
    assert _columns(result) == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]
    if backend == "polars":
        assert result.schema["agent"] == pl.String
        assert result.schema["y"] == pl.Float64
        assert result.schema["ymin"] == pl.Float64
        assert result.schema["ymax"] == pl.Float64
        assert result.schema["stat_fn"] == pl.String
        assert result.schema["tau"] == pl.Float64
    else:
        assert pd.api.types.is_float_dtype(result["y"])
        assert pd.api.types.is_float_dtype(result["ymin"])
        assert pd.api.types.is_float_dtype(result["ymax"])
        assert pd.api.types.is_float_dtype(result["tau"])


@pytest.mark.parametrize("bad_input", [None, [1.0, 2.0], pd.Series([1.0, 2.0])])
def test_unsupported_frame_type_raises_type_error(bad_input):
    message = r"pandas\.DataFrame or polars\.DataFrame"
    with pytest.raises(TypeError, match=message):
        bearly.get_interval_estimates(
            bad_input,
            bearly.mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=1,
        )
    with pytest.raises(TypeError, match=message):
        bearly.get_paired_interval_estimates(
            bad_input,
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            n_samples=1,
        )
    with pytest.raises(TypeError, match=message):
        bearly.get_performance_profiles(
            bad_input,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=1,
        )


def test_unsupported_input_without_polars_mentions_extra(monkeypatch):
    real_import = builtins.__import__

    def missing_polars(name, *args, **kwargs):
        if name == "polars" or name.startswith("polars."):
            raise ModuleNotFoundError("No module named 'polars'", name="polars")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_polars)
    with pytest.raises(TypeError, match=r"bearly\[polars\]"):
        bearly.get_interval_estimates(
            [1.0, 2.0],
            bearly.mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=1,
        )


def test_pandas_path_forbids_importing_polars(monkeypatch, final_df):
    real_import = builtins.__import__

    def forbid_polars(name, *args, **kwargs):
        if name == "polars" or name.startswith("polars."):
            raise AssertionError("polars must not be imported for pandas frames")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_polars)

    interval = bearly.get_interval_estimates(
        final_df,
        bearly.mean,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=10,
    )
    paired = bearly.get_paired_interval_estimates(
        final_df,
        compared=("agent", "A", "B"),
        task_col="task",
        metric_col="score",
        n_samples=10,
    )
    profiles = bearly.get_performance_profiles(
        final_df,
        tau_values=TAUS,
        metric_col="score",
        task_col="task",
        group_cols=["agent"],
        n_samples=10,
    )
    assert isinstance(interval, pd.DataFrame)
    assert isinstance(paired, pd.DataFrame)
    assert isinstance(profiles, pd.DataFrame)
