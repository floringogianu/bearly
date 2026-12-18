<p align="center"><img src="img/bearly_logo_512.png" alt="bearly_logo" width="25%" margin="0 auto"/></p>

# beaRLy

Unofficial, unsanctioned and unholy implementation of [rliable](https://github.com/google-research/rliable) for `pandas` and Polars tabular data.

## motivation

`rliable` has long been one of my favorite selection of statistical tools for evaluating RL algorithms and noisy deep learning methods in general.

However, since I am using `pandas` a lot, I found it a bit tiresome to switch between pandas and the array-based API of `rliable` so I reimplemented some of the methods with `pandas`-first in mind.

The core library requires `pandas`, `numpy`, `scipy` and `tqdm`; Polars support is optional.

**Disclaimer:** This is still work in progress, bugs are expected. The reference implementation should remain [rliable](https://github.com/google-research/rliable)!


## installation

```bash
# Core only (pandas)
uv pip install git+https://github.com/floringogianu/bearly.git

# Core + optional Polars DataFrame support
uv pip install git+https://github.com/floringogianu/bearly.git#[polars]

# Core plus the popular plotting stack
uv pip install git+https://github.com/floringogianu/bearly.git#[plots]

# Development tools, in a repository checkout
uv sync --all-groups
```

## functionality (so far)

| Function | Purpose |
|----------|---------|
| `get_interval_estimates` | Bootstrap‑based confidence intervals using stratified sampling with replacement |
| `get_paired_interval_estimates` | Estimate the probability that one algorithm beats another |
| `get_performance_profiles` | The fraction of runs or task means that strictly exceed each threshold τ |

All three estimators accept a `pandas.DataFrame` or a `polars.DataFrame` and
return a frame of the same family (`pandas` in → `pandas` out, Polars in →
Polars out). Normal dispatch uses the built-in optimized pandas and Polars
backends; custom statistics and paired stats remain supported. The original
pandas implementation is preserved as an independent reference oracle in
`bearly.reference`.

All three accept `progress=False` by default; pass `progress=True` to show
`tqdm` progress bars. The pandas reference implementation additionally prints
periodic status updates to stderr when `progress=False`.

Metrics:

| Function | Purpose |
|----------|---------|
| `iqm` | Inter‑quartile mean (robust average) |
| `mean` | Average of task averages |
| `median` | Median of task averages |
| `optimality_gap` | Quantify how far a set of scores is from the ceiling |

### missing:
- [ ] bootstrapping over tasks and runs
- [ ] ranking plots


## show me the code!

For complete examples, check the `marimo` [notebook](p9_demo.py) included with the repo.

```python
import bearly
import pandas as pd

# load experiments (columns: step, agent, game, trial, (normalised) score)
df = pd.read_csv("./some_data.csv")

# confidence intervals for IQM
ci = bearly.get_interval_estimates(
    df,
    ("iqm", bearly.iqm),
    metric_col="score",
    task_col="game",
    group_cols=["agent", "step"],
    n_samples=2_000,
)
```

Will return a DataFrame containing confidence intervals for each agent, at every step.

With it you can then plot **sample efficiency curves**:

![Sample Efficiency Curves](img/sample_efficiency.png)

*Shows how the mean human normalised score (HNS) of each agent evolves over training steps. 95% confidence intervals shows the sensitivity of the aggregate if we were to use a larger number of trials per task (training runs per game).*

---

```python
# get the final scores
ci_final = ci.groupby(["agent", "stat_fn"]).tail(1)
```

With it we can then plot **final score estimates**:

![Final Performance Comparison](img/final_performance.png)

*Cross‑bar plot of final HNS estimates for each agent, with 95 % confidence intervals.*

---

We can also compute the **probability of improvement** over some baseline:

```python
# get the final scores
df_final = df.groupby(["agent", "game", "trial"]).tail(1).reset_index()

# probability that Rainbow beats DQN on final step: baseline first, then other
p_rainbow_vs_dqn = bearly.get_paired_interval_estimates(
    df_final,
    compared=("agent", "DQN", "Rainbow"),
    task_col="game",
    metric_col="hns",
    n_samples=2_000,
)
```

`compared` is `(algorithm_column, baseline, other)`. The default paired
statistic is probability of improvement, `P(other > baseline)`; pass
`stat=(name, callable)` to use another paired statistic.

<img src="img/probability_of_improvement.png" alt="Probability of Improvement" width="50%"/>

*Cross‑bar visualisation of the probability that one algorithm outperforms another on aggregate. The y‑axis shows the estimated probability (`p(Y > X)`), while the bars encode the 95 % confidence interval around this estimate.*


---

Performance profiles:

```python
pp = bearly.get_performance_profiles(
    cnn_final,
    tau_values=np.linspace(0, 12, 101),
    metric_col="hns",
    task_col="rom",
    group_cols=["agent"],
)
```

<img src="img/performance_profiles.png" alt="Performance Profiles" width="60%"/>

*Performance profiles allows for visualizing the fraction of tasks for which an algorithm achieves a normalized score at least equal to a threshold τ. This provides a comprehensive view of algorithm performance across the entire range of possible scores, capturing both the average performance and the robustness of an algorithm across tasks.*



### supervised learning

`beaRLy` is not restricted to evaluating RL algorithms! Whenever you have a fairly stochastic algorithm you want to evaluate in aggregate over a distribution of tasks, you can use the same tools: 

```python

# load results (columns: epoch, model, dataset, trial, val_acc)
df = pd.read_csv("not_rl_results.csv")

ci = bearly.get_interval_estimates(
    df,
    ("median", bearly.median),
    metric_col="val_acc",
    task_col="dataset",
    group_cols=["model", "epoch"],
    n_samples=2_000,
)

# probability that ResNet beats LeNet on the last epoch
df_final = df.groupby(["model", "dataset", "trial"]).tail(1).reset_index()
p_resnet_vs_lenet = bearly.get_paired_interval_estimates(
    df_final,
    compared=("model", "LeNet", "ResNet"),
    task_col="dataset",
    metric_col="val_acc",
    n_samples=2_000,
)
```

## committing and releasing

Stage your changes and use Commitizen to create a [Conventional Commit](https://www.conventionalcommits.org/):

```bash
uv run cz commit
```

Pushing to `main` runs the release workflow automatically. `fix` commits create
patch releases, `feat` commits create minor releases, and commits marked with
`!` or a `BREAKING CHANGE` footer create major releases. Other commit types do
not trigger a release. Each release updates the package version and
`CHANGELOG.md`, creates a `vX.Y.Z` tag, and publishes GitHub release notes.

To preview the next release locally without changing files:

```bash
uv run cz bump --dry-run --yes --changelog
```

## testing

```bash
uv run pytest            # full suite (~10 s)
uv run pytest -m "not slow"   # skip the real-data integration tests
```

The suite (pytest + pytest-sugar) checks every aggregate metric for parity
against the installed `rliable` package, hand-computed oracles for edge cases
(uneven runs per task, ties, NaNs, single-run/single-task groups, task
misalignment in paired estimates), and runs the README scenarios end-to-end on
the bundled Atari data. Seeded re-implementations of rliable's stratified and
independent bootstrap CIs live in `tests/reference/` as oracles.

## credits
- [rliable](https://github.com/google-research/rliable) – original statistical framework for RL evaluation.
- [plotnine](https://github.com/has2k1/plotnine) – ggplot‑style charting for Python.
- [marimo](https://github.com/marimo-team/marimo) – interactive notebook framework.
- Python ecosystem (pandas, Polars, numpy, scipy) – essential data‑science stack.
