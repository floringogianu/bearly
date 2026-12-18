"""Aggregate stats, of the form f((runs x task)) = g(h(runs) for each task),
where g an h can be the same function or the function is applied to all runs x
tasks measurements.
"""

import warnings
from dataclasses import dataclass
from functools import partial
from typing import (
    Annotated,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    cast,
    runtime_checkable,
)

import numpy as np
from scipy.stats import mannwhitneyu, trim_mean

__all__ = (
    "iqm",
    "mean",
    "median",
    "optimality_gap",
    "probability_of_improvement",
    "set_performance_at_tau_stat",
)


# domain types
R = TypeVar("R", bound=float | np.ndarray, covariant=True)
type Trials = Annotated[np.ndarray, "Shape: (N,)"]  # one datapoint per task over trials
type Tasks = list[Trials]  # an aggregate of many tasks and their trials


@runtime_checkable
class AggregateStat(Protocol[R]):
    def __call__(self, data: Tasks) -> R: ...


class PairedStat(Protocol):
    def __call__(self, baseline: Tasks, Y: Tasks) -> float: ...


# and container objects


@dataclass(slots=True)
class BootAggregate(Generic[R]):
    point_estimate: R
    ci_lower: R
    ci_upper: R


# finally, the statistical estimators


_DEGENERATE_POLICY = """
Degenerate inputs follow one shared policy:

- an empty outer list raises ``ValueError``;
- a task with 0 runs emits a ``RuntimeWarning`` naming its index and is
  skipped, as long as at least one task has runs; if every task is empty,
  ``ValueError`` is raised;
- a non-1-D task raises ``ValueError``, and so does a bare 2-D
  (runs x tasks) matrix, which rliable accepts but which is ambiguous here
  rather than being silently reinterpreted as tasks.
"""


def _validated_tasks(data: Tasks, *, caller: str) -> list[np.ndarray]:
    """Enforce the shared degenerate-input policy, returning live tasks."""
    if isinstance(data, np.ndarray) and data.ndim == 2:
        raise ValueError(
            f"{caller}() expects a list of per-task 1-D arrays, got a bare 2-D "
            f"{data.shape} matrix; a (runs x tasks) matrix is ambiguous here, "
            "pass list(matrix.T) or similar instead."
        )
    tasks = [np.asarray(task) for task in data]
    if not tasks:
        raise ValueError(f"{caller}() requires at least one task, got an empty list.")
    for i, task in enumerate(tasks):
        if task.ndim != 1:
            raise ValueError(
                f"{caller}() task {i} is {task.ndim}-D; each task must be a 1-D "
                "array of run scores."
            )
    empty = [i for i, task in enumerate(tasks) if task.size == 0]
    if len(empty) == len(tasks):
        raise ValueError(
            f"{caller}() received only zero-run tasks (indices {empty}); "
            "at least one task must have runs."
        )
    if empty:
        warnings.warn(
            f"{caller}(): tasks at indices {empty} have 0 runs and were skipped.",
            RuntimeWarning,
            stacklevel=3,
        )
    skip = frozenset(empty)
    return [task for i, task in enumerate(tasks) if i not in skip]


def _task_means(tasks: list[np.ndarray]) -> np.ndarray:
    """Per-task means with overflow-safe accumulation.

    Accumulating in ``np.longdouble`` after scaling each sample by ``1/n``
    keeps finite inputs (e.g. float64 ``1e308`` run scores, float32 ``3e38``)
    from overflowing to ``inf`` even on platforms where ``longdouble`` is
    no wider than ``float64``: every scaled term has magnitude at most
    ``max(|x|) / n``, so the sum cannot exceed ``max(|x|)``.
    """
    return np.array(
        [
            np.sum(task.astype(np.longdouble) / task.size, dtype=np.longdouble)
            for task in tasks
        ],
        dtype=np.longdouble,
    )


def mean(data: Tasks) -> float:
    """Mean over runs per task, then mean over tasks.

    Task means and the final average use overflow-safe ``np.longdouble``
    accumulation; large finite scores cannot silently become ``inf``."""
    tasks = _validated_tasks(data, caller="mean")
    means = _task_means(tasks)
    return float(np.sum(means / means.size, dtype=np.longdouble))


def median(data: Tasks) -> float:
    """**Mean** over runs per task, then **median** over tasks.

    Task means use the same overflow-safe accumulation as :func:`mean`."""
    tasks = _validated_tasks(data, caller="median")
    return float(np.median(_task_means(tasks)))


def iqm(data: Tasks) -> float:
    """Interquartile Mean over **all** runs, ignoring task boundaries.

    This is exactly scipy ``trim_mean(pooled, 0.25)`` on the pooled runs
    (rliable's convention), so:

    - pooling is **run-count weighted**: tasks with more runs contribute
      proportionally more samples; and
    - ``trim_mean`` cuts ``floor(0.25 * n)`` values from each end, so with
      3 or fewer pooled runs nothing is cut and IQM equals the plain pooled
      mean."""
    tasks = _validated_tasks(data, caller="iqm")
    return float(trim_mean(np.concatenate(tasks), proportiontocut=0.25))


def optimality_gap(data: Tasks, gamma: float = 1.0) -> float:
    """Optimality Gap over **all** runs, ignoring task boundaries.

    ``gamma`` and every run score must be finite; otherwise ``ValueError``
    is raised, since ``+inf`` scores would silently masquerade as optimal
    (clipped to ``gamma``), ``-inf`` as an infinite gap, and NaN would
    propagate into the whole estimate."""
    if not np.isfinite(gamma):
        raise ValueError(
            f"optimality_gap() requires a finite gamma, got {gamma!r}."
        )
    tasks = _validated_tasks(data, caller="optimality_gap")
    flat = np.concatenate(tasks)
    non_finite = int(np.size(flat) - np.count_nonzero(np.isfinite(flat)))
    if non_finite:
        raise ValueError(
            f"optimality_gap() received {non_finite} non-finite run score(s); "
            "+/-inf cannot be ranked against gamma."
        )
    return float(gamma - np.mean(np.minimum(flat, gamma)))

for _fn in (mean, median, iqm, optimality_gap):
    _fn.__doc__ = (_fn.__doc__ or "") + _DEGENERATE_POLICY
del _fn


def probability_of_improvement(baseline: Tasks, Y: Tasks) -> float:
    """Computes P(Y > Baseline) averaged across tasks.

    Mind the argument order: bearly asks "does Y improve on the baseline?",
    ``probability_of_improvement(baseline, Y) == P(Y > baseline)``, whereas
    rliable computes ``probability_of_improvement(scores_x, scores_y) ==
    P(X > Y)`` **positionally** — bearly's ``(baseline, Y)`` therefore
    corresponds to rliable's ``(Y, baseline)``.

    Per task the estimate is the Mann-Whitney U statistic
    ``U / (n_Y * n_baseline)`` with ``alternative="greater"`` — rliable's
    exact convention, equivalent to pairwise wins plus half credit for
    ties. Point-mass-identical tasks short-circuit to 0.5, the same value
    produced by the U statistic for all-tied arrays.

    Degenerate inputs: empty outer inputs raise ``ValueError``; a task pair
    with 0 runs on either side emits a ``RuntimeWarning`` naming the pair
    and is skipped as long as one scoreable pair remains; if none remains,
    ``ValueError`` is raised.
    """

    if len(baseline) != len(Y):
        raise ValueError("Baseline and Y must have the same number of Tasks.")
    if not baseline:
        raise ValueError(
            "probability_of_improvement() requires at least one (baseline, Y) "
            "task pair, got empty inputs."
        )

    task_probs = []

    for i, (runs_base, runs_Y) in enumerate(zip(baseline, Y)):
        rb0, rn0 = len(runs_base) == 0, len(runs_Y) == 0
        if rb0 or rn0:
            faulty = "both sides" if rb0 and rn0 else "baseline" if rb0 else "Y"
            warnings.warn(
                f"probability_of_improvement(): task pair {i} has 0 runs on "
                f"{faulty} and was skipped.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        if np.array_equal(runs_base, runs_Y):
            task_probs.append(0.5)
            continue

        u_stat, _ = mannwhitneyu(runs_Y, runs_base, alternative="greater")

        prob = cast(float, u_stat) / (len(runs_Y) * len(runs_base))
        task_probs.append(prob)

    if not task_probs:
        raise ValueError(
            "probability_of_improvement(): no scoreable task pairs; every "
            "pair had 0 runs on at least one side."
        )

    return float(np.mean(task_probs))


def set_performance_at_tau_stat(
    taus: np.ndarray,
    deviation: Literal["run_score", "mean_score"],
) -> AggregateStat[np.ndarray]:
    """Configures a performance@tau estimator based on deviation type. It does
    partial application of the τ list to preserve the signature of
    AggregateStat.

    Importantly, it returns an AggregateStat[np.ndarray], unlike most of the
    other stats here which are AggregateStat[float].
    """

    def _run_score_deviation(data: Tasks, tau: float) -> float:
        """Average of how many scores are above τ."""
        scores = np.concatenate(data)
        return np.mean(scores > tau)

    def _mean_score_deviation(data: Tasks, tau: float) -> float:
        """Average of how many task averages are above τ."""
        task_scores = np.array([np.mean(task) for task in data])
        return np.mean(task_scores > tau)

    if deviation == "run_score":
        return partial(np.vectorize(_run_score_deviation, excluded=[0]), tau=taus)
    elif deviation == "mean_score":
        return partial(np.vectorize(_mean_score_deviation, excluded=[0]), tau=taus)
