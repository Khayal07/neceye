"""Cleaning rules shared by the notebooks, the training code and the API.

Only fixed values are used here. Anything computed from the data, such as a
median, has to be learned on the training split only.
"""
import pandas as pd

from data_check import hidden_missing

UNKNOWN = "unknown"


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing values replaced by fixed values.

    No row is dropped. An empty Supply means that no feature was selected.
    """
    missing = df.isna() | hidden_missing(df)
    out = df.copy()

    out["supply_missing"] = missing["Supply"]
    for col in ("Owners count", "Seats count", "Condition"):
        out[col] = df[col].mask(missing[col], UNKNOWN)
    for col in ("Supply", "Description"):
        out[col] = df[col].mask(missing[col], "")
    out["Horsepower"] = df["Horsepower"].astype("float64").mask(missing["Horsepower"])

    return out
