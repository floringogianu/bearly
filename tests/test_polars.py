"""Parity and edge-case tests for the polars estimators in `bearly._polars`.

Point estimates must be identical to the pandas implementations (same
statistic on the same data); bootstrap CIs are only checked structurally
because each call draws its own samples.
"""

import numpy as np
import polars as pl
import pytest

import bearly
from bearly import _polars as bpl
from bearly import reference

from .conftest import ROWS, make_df

TAUS = np.linspace(0, 1.0, 11)


def _pl(df):
    return pl.from_pandas(df)


# -- paired estimates (probability of improvement) ----------------------------


@pytest.fixture
def final_df():
    df = make_df()
    return df[df["step"] == 0]


class TestPairedPointEstimates:
    def test_matches_pandas(self, final_df):
        pd_res = reference.get_paired_interval_estimates(
            final_df,
            compared=("agent", "A", "B"),
            stat=bearly.probability_of_improvement,
            task_col="task",
            metric_col="score",
            n_samples=100,
        )
        pl_res = bpl.get_paired_interval_estimates(
            _pl(final_df),
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            n_samples=100,
        )
        assert np.isclose(pd_res["y"].item(), pl_res["y"].item())

    def test_hand_computed(self, final_df):
        # t1: A={3,4,5}, B={4} -> (1 + 0.5 + 0) / 3 = 0.5 (one win, one tie)
        # t2: A={1,3},   B={4} -> 1.0
        # mean over tasks = 0.75
        res = bpl.get_paired_interval_estimates(
            _pl(final_df),
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            n_samples=50,
        )
        assert res["y"].item() == pytest.approx(0.75)

    def test_perfect_tie_is_a_half(self, final_df):
        # B vs B: every run identical -> all pairs tie -> P = 0.5
        res = bpl.get_paired_interval_estimates(
            _pl(final_df),
            compared=("agent", "B", "B"),
            task_col="task",
            metric_col="score",
            n_samples=50,
        )
        assert res["y"].item() == pytest.approx(0.5)

    def test_output_shape_and_ci(self, final_df):
        res = bpl.get_paired_interval_estimates(
            _pl(final_df),
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            n_samples=200,
        )
        assert res.columns == ["X", "Y", "y", "ymin", "ymax", "stat_fn"]
        assert len(res) == 1
        assert res["X"].item() == "A" and res["Y"].item() == "B"
        assert res["stat_fn"].item() == "probability_of_improvement"
        assert res["ymin"].item() <= res["ymax"].item()

    def test_custom_paired_stat(self, final_df):
        def mean_diff(baseline, Y):
            diff = np.mean(np.concatenate(Y)) - np.mean(np.concatenate(baseline))
            return float(diff)

        res = bpl.get_paired_interval_estimates(
            _pl(final_df),
            compared=("agent", "A", "B"),
            task_col="task",
            metric_col="score",
            stat=mean_diff,
            n_samples=100,
        )
        # B is constant 4.0 on both tasks; A runs are {3,4,5,1,3} -> mean 3.2
        assert res["y"].item() == pytest.approx(4.0 - 3.2)
        assert res["stat_fn"].item() == "mean_diff"
        assert not np.isnan(res["ymin"].item())

    def test_no_common_tasks_raises(self):
        df = pl.DataFrame(
            {
                "agent": ["X", "X", "Y", "Y"],
                "task": ["a", "b", "c", "d"],
                "score": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with pytest.raises(ValueError, match="No common tasks"):
            bpl.get_paired_interval_estimates(
                df,
                compared=("agent", "X", "Y"),
                task_col="task",
                metric_col="score",
                n_samples=10,
            )


# -- performance profiles -------------------------------------------------------


def _pp_by_group_tau(res, group_cols):
    """Normalise a profiles frame to a {(group..., tau): y} mapping."""
    df = res.to_pandas() if isinstance(res, pl.DataFrame) else res
    return {
        tuple([row[c] for c in group_cols] + [round(row["tau"], 8)]): row["y"]
        for _, row in df.iterrows()
    }


class TestPerformanceProfilesPointEstimates:
    @pytest.mark.parametrize("deviation", ["run_score", "mean_score"])
    @pytest.mark.parametrize("group_cols", [["agent"], ["agent", "step"]])
    def test_matches_pandas(self, deviation, group_cols):
        df_pd = make_df()
        pd_res = reference.get_performance_profiles(
            df_pd,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            deviation=deviation,
            n_samples=50,
        )
        pl_res = bpl.get_performance_profiles(
            _pl(df_pd),
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=group_cols,
            deviation=deviation,
            n_samples=50,
        )
        got = _pp_by_group_tau(pl_res, group_cols)
        want = _pp_by_group_tau(pd_res, group_cols)
        assert got.keys() == want.keys()
        assert np.allclose(list(got.values()), list(want.values()))

    def test_nan_rows_dropped_like_pandas(self, nan_df):
        pd_res = reference.get_performance_profiles(
            nan_df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        pl_res = bpl.get_performance_profiles(
            _pl(nan_df),
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        got = _pp_by_group_tau(pl_res, ["agent"])
        want = _pp_by_group_tau(pd_res, ["agent"])
        assert np.allclose(list(got.values()), list(want.values()))

    def test_output_shape_and_ci(self):
        df = make_df(ROWS)
        res = bpl.get_performance_profiles(
            _pl(df),
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=200,
        )
        assert isinstance(res, pl.DataFrame)
        assert res.columns == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]
        # 2 agents x 11 taus, exploded
        assert len(res) == 2 * len(TAUS)
        assert set(res["agent"].unique()) == {"A", "B"}
        assert np.all(res["ymin"].to_numpy() <= res["ymax"].to_numpy())
        # B is constant 4.0, so its profile pins at 1.0 for every tau <= 1
        b_rows = res.filter(pl.col("agent") == "B").sort("tau")
        assert np.allclose(b_rows["y"].to_numpy(), np.ones(len(TAUS)))

    def test_default_tau_grid(self):
        df = make_df()
        res = bpl.get_performance_profiles(
            _pl(df),
            tau_values=None,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=50,
        )
        assert res["tau"].n_unique() == 101


class _CallableMean:
    """A callable instance with no __name__; the type name must be used."""

    def __call__(self, data):
        return float(np.mean([np.mean(task) for task in data]))


class TestPolarsContracts:
    """Shared estimator contracts mirrored from `bearly.reference`/`bearly.stat`."""

    def test_callable_instance_stat_uses_type_name(self):
        res = bpl.get_interval_estimates(
            _pl(make_df()),
            _CallableMean(),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=20,
        )
        assert set(res["stat_fn"].unique()) == {"_CallableMean"}

    def test_partial_stat_uses_underlying_name(self):
        from functools import partial

        res = bpl.get_interval_estimates(
            _pl(make_df()),
            partial(bearly.mean),
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=20,
        )
        assert set(res["stat_fn"].unique()) == {"mean"}

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_interval(self, confidence):
        with pytest.raises(ValueError, match="confidence"):
            bpl.get_interval_estimates(
                _pl(make_df()),
                bearly.mean,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_paired(self, confidence, final_df):
        with pytest.raises(ValueError, match="confidence"):
            bpl.get_paired_interval_estimates(
                _pl(final_df),
                compared=("agent", "A", "B"),
                task_col="task",
                metric_col="score",
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_confidence_validated_profiles(self, confidence):
        with pytest.raises(ValueError, match="confidence"):
            bpl.get_performance_profiles(
                _pl(make_df()),
                tau_values=TAUS,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
                confidence=confidence,
            )

    @pytest.mark.parametrize("output_col", ["y", "ymin", "ymax", "stat_fn"])
    def test_group_col_collision_interval(self, output_col):
        df = _pl(make_df()).with_columns(pl.lit(0).alias(output_col))
        with pytest.raises(ValueError, match=output_col):
            bpl.get_interval_estimates(
                df,
                bearly.mean,
                metric_col="score",
                task_col="task",
                group_cols=["agent", output_col],
                n_samples=10,
            )

    @pytest.mark.parametrize("output_col", ["y", "ymin", "ymax", "stat_fn", "tau"])
    def test_group_col_collision_profiles(self, output_col):
        df = _pl(make_df()).with_columns(pl.lit(0).alias(output_col))
        with pytest.raises(ValueError, match=output_col):
            bpl.get_performance_profiles(
                df,
                tau_values=TAUS,
                metric_col="score",
                task_col="task",
                group_cols=["agent", output_col],
                n_samples=10,
            )

    def test_empty_tau_values_raise(self):
        with pytest.raises(ValueError, match="tau"):
            bpl.get_performance_profiles(
                _pl(make_df()),
                tau_values=np.array([]),
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )

    def test_empty_input_interval_schema(self):
        df = _pl(make_df()).head(0)
        res = bpl.get_interval_estimates(
            df,
            bearly.mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent", "step"],
            n_samples=10,
        )
        assert len(res) == 0
        assert res.columns == ["agent", "step", "y", "ymin", "ymax", "stat_fn"]
        assert res.schema["agent"] == pl.String
        assert res.schema["y"] == pl.Float64

    def test_all_dropped_interval_schema(self):
        df = _pl(make_df()).with_columns(pl.lit(None, dtype=pl.Float64).alias("score"))
        res = bpl.get_interval_estimates(
            df,
            bearly.mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert res.columns == ["agent", "y", "ymin", "ymax", "stat_fn"]

    def test_empty_input_profiles_schema(self):
        df = _pl(make_df()).head(0)
        res = bpl.get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert res.columns == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]

    def test_all_dropped_profiles_schema(self):
        df = _pl(make_df()).with_columns(pl.lit(None, dtype=pl.Float64).alias("score"))
        res = bpl.get_performance_profiles(
            df,
            tau_values=TAUS,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert len(res) == 0
        assert res.columns == ["agent", "y", "ymin", "ymax", "stat_fn", "tau"]

    def test_paired_null_tasks_never_match(self):
        df = pl.DataFrame(
            {
                "agent": ["X", "Y", "X", "Y"],
                "task": [None, None, "a", "a"],
                "score": [1.0, 2.0, 3.0, 4.0],
            }
        )
        # only "a" may align; the null-task rows must not match each other
        res = bpl.get_paired_interval_estimates(
            df,
            compared=("agent", "X", "Y"),
            task_col="task",
            metric_col="score",
            n_samples=10,
        )
        assert res["y"].item() == pytest.approx(1.0)

        df_null_only = df.filter(pl.col("task").is_null())
        with pytest.raises(ValueError, match="No common tasks"):
            bpl.get_paired_interval_estimates(
                df_null_only,
                compared=("agent", "X", "Y"),
                task_col="task",
                metric_col="score",
                n_samples=10,
            )

    def test_paired_metric_nan_propagates(self):
        df = pl.DataFrame(
            {
                "agent": ["X", "X", "Y", "Y"],
                "task": ["a", "b", "a", "b"],
                "score": [float("nan"), 2.0, 1.0, 3.0],
            }
        )
        res = bpl.get_paired_interval_estimates(
            df,
            compared=("agent", "X", "Y"),
            task_col="task",
            metric_col="score",
            n_samples=10,
        )
        assert np.isnan(res["y"].item())

    def test_mean_does_not_overflow_float64(self):
        df = pl.DataFrame(
            {
                "agent": ["A"] * 4,
                "task": ["t1", "t1", "t2", "t2"],
                "score": [1e308, 1e308, 1e308, 1e308],
            }
        )
        res = bpl.get_interval_estimates(
            df,
            bearly.mean,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=10,
        )
        assert np.all(np.isfinite(res[["y", "ymin", "ymax"]].to_numpy()))
        assert res["y"].item() == pytest.approx(1e308)

    def test_optimality_gap_rejects_non_finite_gamma(self):
        from functools import partial

        with pytest.raises(ValueError, match="gamma"):
            bpl.get_interval_estimates(
                _pl(make_df()),
                partial(bearly.optimality_gap, gamma=np.inf),
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )

    def test_optimality_gap_rejects_non_finite_scores(self):
        df = pl.DataFrame(
            {
                "agent": ["A"] * 3,
                "task": ["t1", "t1", "t2"],
                "score": [0.5, float("inf"), 0.7],
            }
        )
        with pytest.raises(ValueError, match="non-finite"):
            bpl.get_interval_estimates(
                df,
                bearly.optimality_gap,
                metric_col="score",
                task_col="task",
                group_cols=["agent"],
                n_samples=10,
            )
