from typing import cast

from pandas import DataFrame, Series

__all__ = ("min_max_normalisation",)


def min_max_normalisation(
    df: DataFrame,
    min_max: DataFrame,
    col: str,
    metric: str,
) -> Series:
    """Group by `col` and normalise values in `metric` using min and max values
    in `min_max`.

    Args:
        df (DataFrame): must contain a `col` with values present in min_max's
            index.
        min_max (DataFrame): is required to have a special structure comprised
            of index `{col}` and columns `max`, `min`. For example: `game`, `max`,
            `min`, where `min` could be the performance of the random policy.
        col (str): the column we groupby, usually something along the lines of
            "game", "rom", "task", "dataset".
        metric (str): the column containing measurements.
    """

    if set(min_max.columns) != {"min", "max"}:
        raise ValueError(
            f"Improper columns: {min_max.columns}, should be [min, max]."
        )
    if min_max.index.name != col:
        raise ValueError(
            f"Name of the min_max index is required to match `{col}`."
        )
    vals_in_df = set(df[col].unique())
    idxs_in_min_max = set(min_max.index.values)
    if not vals_in_df.issubset(idxs_in_min_max):
        raise ValueError(
            f"All `{col}` values in `df` are rquired to be preset in the index of `min_max`!"
            f" {vals_in_df - idxs_in_min_max} missing from `df`."
        )
    reversed_bounds = min_max[min_max["min"] > min_max["max"]]
    if not reversed_bounds.empty:
        raise ValueError(
            f"All `min` values in `min_max` must be less than or equal to `max`; "
            f"reversed for: {list(reversed_bounds.index)}."
        )

    # map is vectorized, preserves row order, and returns a Series for any
    # group shape (unlike groupby-apply, which changes its output layout with
    # equal vs unequal group sizes). Casting ensures categorical mappings
    # become numeric for subtraction.
    groups = cast(Series, df[col])
    mn = groups.map(cast(Series, min_max["min"])).astype(float)
    mx = groups.map(cast(Series, min_max["max"])).astype(float)
    res = (cast(Series, df[metric]) - mn) / (mx - mn)
    res.name = metric
    return res
