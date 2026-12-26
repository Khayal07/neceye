"""Helpers that separate a simple relation from the one between similar cars."""
import numpy as np
import pandas as pd

from duplicates import CAR


def in_varied_group(df: pd.DataFrame, column: str, min_size: int = 5) -> pd.Series:
    """Mark listings whose brand, model and year has enough listings and at least two values of column."""
    groups = df.groupby(CAR)[column]
    return groups.transform("count").ge(min_size) & groups.transform("nunique").ge(2)


def log_difference(df: pd.DataFrame, columns: list[str], same_car: bool) -> pd.DataFrame:
    """Return the log of the columns minus its mean.

    With same_car=True the mean is taken over the same brand, model and year, so only
    the differences between similar cars are left. Otherwise it is the mean of all rows.
    """
    logs = np.log(df[columns].astype("float64"))
    return logs - (logs.groupby([df[key] for key in CAR]).transform("mean") if same_car else logs.mean())


def price_effect(df: pd.DataFrame, columns: list[str], same_car: bool, change: float = 0.10) -> pd.Series:
    """Return the % change of price that goes with a rise of each column by change.

    Least squares on logs. With several columns, each effect holds the others fixed.
    """
    values = log_difference(df, columns + ["price_azn"], same_car)
    slopes, *_ = np.linalg.lstsq(values[columns].to_numpy(), values["price_azn"].to_numpy(), rcond=None)
    return pd.Series(((1 + change) ** slopes - 1) * 100, index=columns)


def spread_within_cars(df: pd.DataFrame, column: str, min_size: int = 5) -> pd.Series:
    """Describe how much column varies among all cars and inside the same brand, model and year."""
    groups = df.groupby(CAR)[column].agg(["size", "mean", "std", "nunique"])
    groups = groups[groups["size"].ge(min_size)]
    rows = df[df.groupby(CAR)[column].transform("size").ge(min_size)]
    inside = log_difference(rows, [column], same_car=True)[column].pow(2).sum()
    total = log_difference(rows, [column], same_car=False)[column].pow(2).sum()
    return pd.Series({
        "std_all_cars_pct": df[column].std() / df[column].mean() * 100,
        "std_in_median_group_pct": (groups["std"] / groups["mean"]).median() * 100,
        "groups_without_change_pct": groups["nunique"].eq(1).mean() * 100,
        "variation_inside_groups_pct": inside / total * 100,
    })


def one_year_newer(df: pd.DataFrame, min_size: int = 5) -> pd.DataFrame:
    """Compare the median price of each year with the year before, in %.

    all_cars uses every listing. same_model first compares each brand and model with
    itself, if it has min_size listings in both years, then takes the median of models.
    """
    all_cars = df.groupby("Year")["price_azn"].median()
    models = df.groupby(["Band", "Model", "Year"])["price_azn"].agg(["median", "size"])
    models = models.loc[models["size"].ge(min_size), "median"].reset_index()
    before = models.assign(Year=models["Year"] + 1)
    pairs = models.merge(before, on=["Band", "Model", "Year"], suffixes=("", "_before"))
    change = (pairs["median"] / pairs["median_before"] - 1).groupby(pairs["Year"])
    return pd.DataFrame({
        "all_cars": (all_cars / all_cars.shift().where(all_cars.index.to_series().diff().eq(1)) - 1) * 100,
        "same_model": change.median() * 100,
        "models": change.size(),
    })
