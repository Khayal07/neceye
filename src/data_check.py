"""Find explicit and hidden missing values in the raw turbo.az listings."""
import pandas as pd

PLACEHOLDERS = {"", "null", "none", "nan", "n/a", "na", "-", "--", "?"}


def hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return a boolean frame: True where a filled cell carries no real value.

    Nothing is changed in df. Implausible but informative values (typos such as
    3 hp on a van) are not counted here, they belong to the wrong-value check.
    """
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            text = df[col].astype("string").str.strip().str.lower()
            mask[col] = text.isin(PLACEHOLDERS) & df[col].notna()

    # An electric car has no engine volume, so 0 is a real value there.
    mask["Engine volume"] = df["Engine volume"].eq(0) & df["Fuel type"].ne("Elektro")

    # 0 or 1 hp is a filler for a required field, not a measurement.
    mask["Horsepower"] = df["Horsepower"].le(1)

    # A used car has had at least one owner.
    mask["Owners count"] = df["Owners count"].eq("0") & df["Is new"].eq("No")

    # A description without a single letter (".", "----", emoji) says nothing.
    has_letter = df["Description"].str.contains(r"[^\W\d_]", regex=True, na=False)
    mask["Description"] |= df["Description"].notna() & ~has_letter

    for col in ("Year", "Price"):
        if col in df.columns:  # the API has no price to check
            mask[col] = df[col].le(0)

    return mask


def price_vs_similar(df: pd.DataFrame, price: pd.Series, min_size: int = 10) -> pd.Series:
    """Return price divided by the median price of the same brand, model and year.

    The result is NaN where the group has fewer than min_size prices.
    """
    group = price.groupby([df["Band"], df["Model"], df["Year"]])
    return (price / group.transform("median")).where(group.transform("count") >= min_size)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count explicit and hidden missing values for every column."""
    report = pd.DataFrame({"isna": df.isna().sum(), "hidden": hidden_missing(df).sum()})
    report["total"] = report["isna"] + report["hidden"]
    report["total_pct"] = (report["total"] / len(df) * 100).round(2)
    return report.sort_values("total", ascending=False, kind="stable")
