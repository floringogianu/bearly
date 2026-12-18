"""Tests for the fast pandas estimators in `bearly.fast`.

Same semantics as `bearly.core` (point estimates must be identical, CI
structure only), sharing the vectorized kernels with `bearly.polars`, which
already has its own parity suite.
"""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.stats import trim_mean

import bearly.fast as bfast
from bearly import (
    get_interval_estimates,
    get_paired_interval_estimates,
    get_performance_profiles,
    iqm,
    mean,
    median,
    optimality_gap,
    probability_of_improvement,
)

from .conftest import make_df

TAUS = np.linspace(0, 1.0, 11)


@pytest.fixture
def final_df():
    df = make_df()
    return df[df["step"] == 0]


class TestFastIntervalEstimates:
    @pytest.mark.parametrize("stat", [iqm, mean, median, optimality_gap])
    def test_point_estimate_parity_with_core(self, stat):
        df = make_df()
        core = get_interval_estimates(
            df,
            stat,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=50,
        )
        fast = bfast.get_interval_estimates(
            df,
            stat,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=50,
        )
        assert core.shape == fast.shape
        assert list(core.columns) == list(fast.columns)
        assert list(core["stat_fn"]) == list(fast["stat_fn"])
        assert np.allclose(core["y"].to_numpy(), fast["y"].to_numpy())

    def test_tuple_stat_keeps_name(self):
        df = make_df()
        fast = bfast.get_interval_estimates(
            df,
            ("robust_avg", iqm),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        assert set(fast["stat_fn"]) == {"robust_avg"}

    def test_optimality_gap_partial_gamma(self):
        df = make_df()
        gap2 = partial(optimality_gap, gamma=2.0)
        # core can't take a bare partial (no __name__), so name it via tuple;
        # fast resolves the name from partial.func
        core = get_interval_estimates(
            df,
            ("optimality_gap", gap2),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        fast = bfast.get_interval_estimates(
            df,
            gap2,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        assert np.allclose(core["y"].to_numpy(), fast["y"].to_numpy())
        assert set(fast["stat_fn"]) == {"optimality_gap"}

    def test_custom_stat_falls_back_with_parity(self):
        def score_std(data):
            return float(np.std(np.concatenate(data)))

        df = make_df()
        core = get_interval_estimates(
            df,
            score_std,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=100,
        )
        fast = bfast.get_interval_estimates(
            df,
            score_std,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=100,
        )
        assert np.allclose(core["y"].to_numpy(), fast["y"].to_numpy())

    def test_iqm_small_group_no_trimming(self):
        # 3 runs -> int(0.25 * 3) == 0, trim_mean performs no cut
        df = pd.DataFrame(
            {
                "agent": ["A"] * 3,
                "task": ["t1", "t1", "t1"],
                "score": [1.0, 2.0, 9.0],
            }
        )
        fast = bfast.get_interval_estimates(
            df,
            iqm,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert fast["y"].item() == pytest.approx(
            float(trim_mean(np.array([1.0, 2.0, 9.0]), 0.25))
        )

    def test_nan_rows_dropped_like_core(self, nan_df):
        core = get_interval_estimates(
            nan_df,
            iqm,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=50,
        )
        fast = bfast.get_interval_estimates(
            nan_df,
            iqm,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=50,
        )
        assert np.allclose(core["y"].to_numpy(), fast["y"].to_numpy())

    def test_ci_structure(self):
        fast = bfast.get_interval_estimates(
            make_df(),
            median,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=200,
        )
        assert np.all(fast["ymin"].to_numpy() <= fast["ymax"].to_numpy())


class TestFastPaired:
    def test_outperforms_core_point_estimate_parity(self, final_df):
        core = get_paired_interval_estimates(
            final_df,
            compared=("agent", "A", "B"),
            stat=probability_of_improvement,
            task_col="task",
            metric_col="score",
            n_samples=100,
        )
        fast = bfast.get_paired_interval_estimates(
            final_df,
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            n_samples=100,
        )
        assert np.isclose(core["y"].item(), fast["y"].item())
        assert list(fast.columns) == ["X", "Y", "y", "ymin", "ymax", "stat_fn"]
        assert fast["ymin"].item() <= fast["ymax"].item()

    def test_no_common_tasks_raises(self):
        df = pd.DataFrame(
            {
                "agent": ["X", "X", "Y", "Y"],
                "task": ["a", "b", "c", "d"],
                "score": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="No common tasks"):
            bfast.get_paired_interval_estimates(
                df,
                compared=("agent", "X", "Y"),
                task_col="task",
                metric_col="score",
                n_samples=10,
            )


class TestFastPerformanceProfiles:
    @pytest.mark.parametrize("deviation", ["run_score", "mean_score"])
    def test_point_estimate_parity_with_core(self, deviation):
        df = make_df()
        core = get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            deviation=deviation,
            n_samples=50,
        )
        fast = bfast.get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            deviation=deviation,
            n_samples=50,
        )
        assert core.shape == fast.shape
        assert list(core.columns) == list(fast.columns)
        assert np.allclose(
            core["y"].astype(float).to_numpy(),
            fast["y"].astype(float).to_numpy(),
        )

    def test_nan_rows_dropped_like_core(self, nan_df):
        core = get_performance_profiles(
            nan_df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        fast = bfast.get_performance_profiles(
            nan_df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        assert np.allclose(core["y"].to_numpy(), fast["y"].to_numpy())

    def test_ci_structure_and_dtypes(self):
        fast = bfast.get_performance_profiles(
            make_df(),
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=200,
        )
        assert fast["y"].dtype == np.float64
        assert np.all(fast["ymin"].to_numpy() <= fast["ymax"].to_numpy())


class _CallableMean:
    """A callable instance with no __name__; the type name must be used."""

    def __call__(self, data):
        return float(np.mean([np.mean(task) for task in data]))


class TestFastContracts:
    """Shared estimator contracts mirrored from `bearly.core`/`bearly.stat`."""

    def test_callable_instance_stat_uses_type_name(self):
        res = bfast.get_interval_estimates(
            make_df(),
            _CallableMean(),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=20,
        )
        assert set(res["stat_fn"]) == {"_CallableMean"}

    def test_partial_stat_uses_underlying_name(self):
        res = bfast.get_interval_estimates(
            make_df(),
            partial(iqm),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=20,
        )
        assert set(res["stat_fn"]) == {"iqm"}

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_interval(self, confidence):
        with pytest.raises(ValueError, match="confidence"):
            bfast.get_interval_estimates(
                make_df(),
                mean,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_paired(self, confidence, final_df):
        with pytest.raises(ValueError, match="confidence"):
            bfast.get_paired_interval_estimates(
                final_df,
                compared=("agent", "A", "B"),
                task_col="task",
                metric_col="score",
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_profiles(self, confidence):
        with pytest.raises(ValueError, match="confidence"):
            bfast.get_performance_profiles(
                make_df(),
                tau_values=TAUS,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("output_col", ["y", "ymin", "ymax", "stat_fn"])
    def test_group_col_collision_interval(self, output_col):
        df = make_df().assign(**{output_col: 0})
        with pytest.raises(ValueError, match=output_col):
            bfast.get_interval_estimates(
                df,
                mean,
                metric_col="score",
                task_col="task",
                group_cols=["agent", output_col],
                n_samples=10,
            )

    @pytest.mark.parametrize("output_col", ["y", "ymin", "ymax", "stat_fn", "tau"])
    def test_group_col_collision_profiles(self, output_col):
        df = make_df().assign(**{output_col: 0})
        with pytest.raises(ValueError, match=output_col):
            bfast.get_performance_profiles(
                df,
                tau_values=TAUS,
                metric_col="score",
                task_col="task",
                group_cols=["agent", output_col],
                n_samples=10,
            )

    def test_empty_tau_values_raise(self):
        with pytest.raises(ValueError, match="tau"):
            bfast.get_performance_profiles(
                make_df(),
                tau_values=np.array([]),
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )

    def test_empty_input_interval_schema(self):
        df = make_df().iloc[0:0]
        res = bfast.get_interval_estimates(
            df,
            mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=10,
        )
        assert len(res) == 0
        assert list(res.columns) == ["agent", "step", "y", "ymin", "ymax", "stat_fn"]

    def test_all_dropped_interval_schema(self):
        df = make_df()
        df["score"] = np.nan
        res = bfast.get_interval_estimates(
            df,
            mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert list(res.columns) == ["agent", "y", "ymin", "ymax", "stat_fn"]

    def test_empty_input_profiles_schema(self):
        df = make_df().iloc[0:0]
        res = bfast.get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert list(res.columns) == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]

    def test_all_dropped_profiles_schema(self):
        df = make_df()
        df["score"] = np.nan
        res = bfast.get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert list(res.columns) == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]

    def test_paired_mixed_task_key_types(self):
        df = pd.DataFrame(
            {
                "agent": ["X", "X", "Y", "Y", "X", "Y"],
                "task": ["a", 1, "a", 1, "a", 1],
                "score": [1.0, 2.0, 2.0, 3.0, 1.5, 2.5],
            }
        )
        res = bfast.get_paired_interval_estimates(
            df,
            compared=("agent", "X", "Y"),
            task_col="task",
            metric_col="score",
            n_samples=20,
        )
        assert 0.0 <= res["y"].item() <= 1.0

    def test_paired_missing_tasks_never_match(self):
        df = pd.DataFrame(
            {
                "agent": ["X", "Y", "X", "Y"],
                "task": [None, None, np.nan, np.nan],
                "score": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="No common tasks"):
            bfast.get_paired_interval_estimates(
                df,
                compared=("agent", "X", "Y"),
                task_col="task",
                metric_col="score",
                n_samples=10,
            )

    def test_paired_metric_nan_propagates(self):
        df = pd.DataFrame(
            {
                "agent": ["X", "X", "Y", "Y"],
                "task": ["a", "b", "a", "b"],
                "score": [np.nan, 2.0, 1.0, 3.0],
            }
        )
        res = bfast.get_paired_interval_estimates(
            df,
            compared=("agent", "X", "Y"),
            task_col="task",
            metric_col="score",
            n_samples=10,
        )
        assert np.isnan(res["y"].item())

    def test_paired_tuple_stat_names(self, final_df):
        res = bfast.get_paired_interval_estimates(
            final_df,
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            stat=("poi", probability_of_improvement),
            n_samples=20,
        )
        assert res["stat_fn"].item() == "poi"

    def test_mean_does_not_overflow_float64(self):
        df = pd.DataFrame(
            {
                "agent": ["A"] * 4,
                "task": ["t1", "t1", "t2", "t2"],
                "score": [1e308, 1e308, 1e308, 1e308],
            }
        )
        res = bfast.get_interval_estimates(
            df,
            mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        values = res[["y", "ymin", "ymax"]].to_numpy(dtype=float)
        assert np.all(np.isfinite(values))
        assert res["y"].item() == pytest.approx(1e308)

    def test_median_does_not_overflow_float32(self):
        df = pd.DataFrame(
            {
                "agent": ["A"] * 4,
                "task": ["t1", "t1", "t2", "t2"],
                "score": np.array([3e38] * 4, dtype=np.float32),
            }
        )
        res = bfast.get_interval_estimates(
            df,
            median,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        values = res[["y", "ymin", "ymax"]].to_numpy(dtype=float)
        assert np.all(np.isfinite(values))
        assert res["y"].item() == pytest.approx(np.float32(3e38), rel=1e-6)

    def test_optimality_gap_rejects_non_finite_gamma(self):
        with pytest.raises(ValueError, match="gamma"):
            bfast.get_interval_estimates(
                make_df(),
                partial(optimality_gap, gamma=np.inf),
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )

    def test_optimality_gap_rejects_non_finite_scores(self):
        df = make_df()
        df.loc[0, "score"] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            bfast.get_interval_estimates(
                df,
                optimality_gap,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )
