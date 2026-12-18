"""Benchmark: trusted reference pandas vs vectorized pandas and Polars.

The optimized backends share the same NumPy bootstrap kernels.

Covers the two heaviest estimators:

1. ``get_paired_interval_estimates`` (probability of improvement)
2. ``get_performance_profiles``

Point estimates must match across all three implementations (same statistic,
same data); bootstrap CIs differ since each call draws its own samples.

Run with: ``uv run python bench.py``
"""

import time

import numpy as np
import pandas as pd
import polars as pl

import bearly
import bearly._pandas
import bearly.reference

from bearly import _polars as bpl

N_AGENTS = 3
N_STEPS = 11
N_TASKS = 57
N_RUNS = 10
N_SAMPLES = 5000
SEED = 42


def make_frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = (
        (agent, step, f"task{t}", run, score)
        for agent in ("DQN", "Rainbow", "PPO")
        for step in range(N_STEPS)
        for t in range(N_TASKS)
        for run in range(N_RUNS)
        for score in (float(rng.random() * (1 + 0.1 * step)),)
    )
    return pd.DataFrame(rows, columns=["agent", "step", "task", "run", "score"])


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main() -> None:
    taus = np.linspace(0, 1.5, 101)
    df_pd = make_frame()
    df_pl = pl.from_pandas(df_pd)
    final_pd = df_pd[df_pd["step"] == N_STEPS - 1]
    final_pl = pl.from_pandas(final_pd)

    # --- performance profiles ------------------------------------------------
    pp_pd, t_pp_pd = timed(
        lambda: bearly.reference.get_performance_profiles(
            df_pd,
            tau_values=taus,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=N_SAMPLES,
        )
    )
    pp_fast, t_pp_fast = timed(
        lambda: bearly._pandas.get_performance_profiles(
            df_pd,
            tau_values=taus,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=N_SAMPLES,
        )
    )
    pp_pl, t_pp_pl = timed(
        lambda: bpl.get_performance_profiles(
            df_pl,
            tau_values=taus,
            metric_col="score",
            task_col="task",
            group_cols=["agent"],
            n_samples=N_SAMPLES,
        )
    )
    ys = [np.sort(r["y"].to_numpy()) for r in (pp_pd, pp_fast, pp_pl)]
    pp_match = np.allclose(ys[0], ys[1]) and np.allclose(ys[0], ys[2])

    # --- paired estimates (probability of improvement) -----------------------
    pi_pd, t_pi_pd = timed(
        lambda: bearly.reference.get_paired_interval_estimates(
            final_pd,
            compared=("agent", "DQN", "Rainbow"),
            stat=bearly.probability_of_improvement,
            task_col="task",
            metric_col="score",
            n_samples=N_SAMPLES,
        )
    )
    pi_fast, t_pi_fast = timed(
        lambda: bearly._pandas.get_paired_interval_estimates(
            final_pd,
            compared=("agent", "DQN", "Rainbow"),
            task_col="task",
            metric_col="score",
            n_samples=N_SAMPLES,
        )
    )
    pi_pl, t_pi_pl = timed(
        lambda: bpl.get_paired_interval_estimates(
            final_pl,
            compared=("agent", "DQN", "Rainbow"),
            task_col="task",
            metric_col="score",
            n_samples=N_SAMPLES,
        )
    )
    pi_ys = [r["y"].item() for r in (pi_pd, pi_fast, pi_pl)]
    pi_match = np.allclose(pi_ys[0], pi_ys[1:])

    # --- interval estimates (iqm, mean) --------------------------------------
    ie_rows = []
    for stat_name, stat_fn in (("iqm", bearly.iqm), ("mean", bearly.mean)):
        ie_pd, t_ie_pd = timed(
            lambda s=stat_fn: bearly.reference.get_interval_estimates(
                df_pd, s, metric_col="score", task_col="task",
                group_cols=["agent", "step"], n_samples=N_SAMPLES,
            )
        )
        ie_fast, t_ie_fast = timed(
            lambda s=stat_fn: bearly._pandas.get_interval_estimates(
                df_pd, s, metric_col="score", task_col="task",
                group_cols=["agent", "step"], n_samples=N_SAMPLES,
            )
        )
        match = np.allclose(
            np.sort(ie_pd["y"].to_numpy()), np.sort(ie_fast["y"].to_numpy())
        )
        ie_rows.append((f"interval ({stat_name})", t_ie_pd, t_ie_fast, None, match))

    print(f"data: {N_AGENTS} agents x {N_STEPS} steps x {N_TASKS} tasks x "
          f"{N_RUNS} runs ({len(df_pd)} rows), {N_SAMPLES} bootstrap samples\n")
    header = (
        f"{'estimator':<24} {'pandas':>9} {'pd fast':>9} {'polars':>9} "
        f"{'speedup':>9}  point estimates"
    )
    print(header)
    print("-" * len(header))
    for name, t_pd, t_fast, t_pl, match in [
        ("performance_profiles", t_pp_pd, t_pp_fast, t_pp_pl, pp_match),
        ("paired P(improvement)", t_pi_pd, t_pi_fast, t_pi_pl, pi_match),
        *ie_rows,
    ]:
        t_pl_str = f"{t_pl:>8.3f}s" if t_pl is not None else f"{'--':>9}"
        print(
            f"{name:<24} {t_pd:>8.3f}s {t_fast:>8.3f}s {t_pl_str} "
            f"{t_pd / t_fast:>8.1f}x  {'match' if match else 'MISMATCH'}"
        )


if __name__ == "__main__":
    main()
