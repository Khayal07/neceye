"""Cleaning rules shared by the notebooks, the training code and the API.

Only fixed values are used here. Anything computed from the data, such as a
median, has to be learned on the training split only.
"""
import pandas as pd

from data_check import hidden_missing
from duplicates import group_listings

UNKNOWN = "unknown"

OUT_OF_SCOPE_BODIES = (
    "Yük maşını", "Dartqı", "Avtobus", "Motosiklet", "Moped", "Kvadrosikl", "Karvan", "Qolfkar",
)
# Trucks and motorcycles whose body type was entered as a car or a van.
OUT_OF_SCOPE_MODELS = (
    ("KamAz", "53212"), ("Mercedes", "Atego 818"), ("Muravey", "Muravey- 2 01"), ("Tufan", "S 150"),
)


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


def in_scope_body(df: pd.DataFrame) -> pd.Series:
    """Return True for passenger cars, vans, minibuses and pickups."""
    models = pd.MultiIndex.from_frame(df[["Band", "Model"]]).isin(OUT_OF_SCOPE_MODELS)
    return ~df["Ban type"].isin(OUT_OF_SCOPE_BODIES) & ~models


def impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a boolean frame: True where a technical value cannot be real.

    Hybrids have no upper limit per litre, because their power includes the
    electric motor. Electric cars have no limits at all.
    """
    volume, power = df["Engine volume"], df["Horsepower"]
    electric = df["Fuel type"].eq("Elektro")
    hybrid = df["Fuel type"].isin(["Hibrid", "Plug-in Hibrid"])

    # A 1971 microcar has 300 cm3 and 12 hp, so a small engine alone is possible.
    bad_volume = volume.between(1, 399) & power.ge(50)

    per_litre = (power / volume * 1000).where(volume.gt(0) & ~bad_volume)
    too_weak = per_litre.lt(15)
    too_strong = (per_litre.gt(300) & ~hybrid) | power.gt(1000)
    bad_power = (too_weak | too_strong) & ~electric

    return pd.DataFrame({"Engine volume": bad_volume, "Horsepower": bad_power})


def clear_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with impossible technical values set to NaN. No row is dropped.

    An electric car has no engine, so its impossible engine volume becomes 0.
    """
    bad = impossible_values(df)
    out = df.copy()
    for col in bad:
        out[col] = df[col].astype("float64").mask(bad[col])
    out.loc[bad["Engine volume"] & df["Fuel type"].eq("Elektro"), "Engine volume"] = 0
    return out


def clean_listings(raw: pd.DataFrame, rates: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    """Return the clean used car listings from the raw file.

    raw keeps its original row numbers as the index, because excluded and car_id
    refer to them. Listings are grouped before the scope rules, so that dealer
    templates are recognised with all the texts.
    """
    df = add_price_azn(raw, rates)
    df = exclude_listings(df, excluded)
    df = group_listings(df)
    df = df[in_scope_body(df) & df["Is new"].eq("No")]
    df = clear_impossible_values(df)
    return fill_missing(df)
