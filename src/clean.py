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


def add_price_azn(df: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with price_azn, the price in whole manats.

    rates has one row per CBAR bulletin: date, USD, EUR. A day without a
    bulletin uses the last one published before it.
    """
    table = rates.set_index("date").sort_index().assign(AZN=1.0)
    days = pd.to_datetime(df["Classified Date"], format="%d.%m.%Y")

    unknown = set(df["Currency"]) - set(table.columns)
    if unknown:
        raise ValueError(f"No exchange rate for: {sorted(unknown)}")
    if days.min() < table.index.min():
        raise ValueError("Some listings are older than the first exchange rate")

    daily = table.reindex(table.index.union(days.unique())).ffill()
    rate = pd.Series(0.0, index=df.index)
    for code in df["Currency"].unique():
        rows = df["Currency"].eq(code)
        rate[rows] = days[rows].map(daily[code])

    out = df.copy()
    out["price_azn"] = (df["Price"] * rate).round().astype("int64")
    return out


def exclude_listings(df: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    """Return df without the reviewed listings whose price is not a car price.

    excluded comes from reference/excluded_listings.csv, where row is the
    0-based row number in the raw file. Every entry is checked against df
    first, so a different raw file fails instead of losing the wrong rows.
    """
    rows = excluded["row"]
    if rows.duplicated().any():
        raise ValueError("The exclusion list has duplicate rows")
    absent = rows[~rows.isin(df.index)]
    if len(absent):
        raise ValueError(f"Rows not found in the data: {absent.tolist()}")

    columns = ["Band", "Model", "Year", "Price"]
    expected = excluded.set_index("row")[columns].astype(str)
    actual = df.loc[rows, columns].astype(str)
    wrong = expected.index[(expected.to_numpy() != actual.to_numpy()).any(axis=1)]
    if len(wrong):
        raise ValueError(f"Rows do not match the exclusion list: {wrong.tolist()}")

    return df.drop(index=rows)
