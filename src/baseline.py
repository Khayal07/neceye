"""Baselines: the median price of similar cars, and one price for every car."""
import numpy as np
import pandas as pd

from duplicates import CAR

LEVELS = (
    "brand, model, year",
    "brand, model, year +-2",
    "brand, model",
    "brand",
    "all cars",
)


class OverallMedian:
    """Give every car the median price of the training data."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "OverallMedian":
        self.median_ = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.median_)


class MedianBaseline:
    """Give a car the median price of the closest group that is large enough.

    The groups are tried in the order of LEVELS. A group counts if it has at least
    min_size training listings. Only brand, model and year are used.
    """

    def __init__(self, min_size: int = 3, years: int = 2):
        self.min_size = min_size
        self.years = years

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MedianBaseline":
        cars = X[CAR].assign(price=np.asarray(y, dtype="float64"))
        # Each listing is counted for every year it is close enough to.
        near = pd.concat([cars.assign(Year=cars["Year"] + shift) for shift in range(-self.years, self.years + 1)])
        self.groups_ = [
            (keys, self._medians(data, keys))
            for keys, data in ((CAR, cars), (CAR, near), (CAR[:2], cars), (CAR[:1], cars))
        ]
        self.median_ = float(cars["price"].median())
        return self

    def _medians(self, data: pd.DataFrame, keys: list[str]) -> pd.Series:
        table = data.groupby(keys)["price"].agg(["median", "size"])
        return table.loc[table["size"].ge(self.min_size), "median"].rename("price")

    def _candidates(self, X: pd.DataFrame) -> np.ndarray:
        """Return one row per car and one column per level, NaN where the group is too small."""
        columns = [X[keys].join(medians, on=keys)["price"].to_numpy() for keys, medians in self.groups_]
        return np.column_stack([*columns, np.full(len(X), self.median_)])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prices = self._candidates(X)
        return prices[np.arange(len(X)), (~np.isnan(prices)).argmax(axis=1)]

    def levels(self, X: pd.DataFrame) -> pd.Series:
        """Return the name of the group each price comes from."""
        first = (~np.isnan(self._candidates(X))).argmax(axis=1)
        return pd.Series(pd.Categorical.from_codes(first, LEVELS, ordered=True), index=X.index, name="level")
