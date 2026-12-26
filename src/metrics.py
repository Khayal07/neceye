"""Error measures that every model is judged by."""
import numpy as np
import pandas as pd


def evaluate(actual: pd.Series, predicted) -> dict[str, float]:
    """Return the number of listings and the error of the predictions.

    mae is in AZN. mape is the mean and median_ape the median error in % of the actual price.
    """
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted have different lengths")
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series) and not actual.index.equals(predicted.index):
        raise ValueError("actual and predicted have a different order of rows")
    y, guess = np.asarray(actual, dtype="float64"), np.asarray(predicted, dtype="float64")
    if len(y) == 0 or not (np.isfinite(y).all() and np.isfinite(guess).all()):
        raise ValueError("There are no prices or some of them are missing")
    if (y <= 0).any():
        raise ValueError("Actual prices must be above 0")

    error = np.abs(y - guess)
    total = ((y - y.mean()) ** 2).sum()
    return {
        "listings": len(y),
        "mae": error.mean(),
        "mape": (error / y).mean() * 100,
        "median_ape": np.median(error / y) * 100,
        "r2": 1 - (error**2).sum() / total if total > 0 else np.nan,
    }


def evaluate_by(actual: pd.Series, predicted, groups: pd.Series) -> pd.DataFrame:
    """Return the same measures for each group, one line per group."""
    if len(groups) != len(actual):
        raise ValueError("groups and actual have different lengths")
    evaluate(actual, predicted)  # the same checks as for a single result
    table = pd.DataFrame({"y": np.asarray(actual), "guess": np.asarray(predicted)})
    labels = groups.reset_index(drop=True)
    parts = {name: evaluate(part["y"], part["guess"]) for name, part in table.groupby(labels, observed=True)}
    return pd.DataFrame(parts).T.astype({"listings": int})
