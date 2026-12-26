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


def price_vs_similar(
    df: pd.DataFrame, price: pd.Series, min_size: int = 10, years: int = 0
) -> pd.Series:
    """Return price divided by the median price of the same brand, model and year.

    With years=2 the group also holds cars up to two years older or newer. The
    result is NaN where the group has fewer than min_size prices.
    """
    car = ["Band", "Model", "Year"]
    cars = df[car].assign(price=price)
    # Each price is counted for every year it is close enough to.
    window = pd.concat(
        [cars.assign(Year=cars["Year"] + shift) for shift in range(-years, years + 1)]
    )
    similar = cars[car].join(window.groupby(car)["price"].agg(["median", "count"]), on=car)
    return (price / similar["median"]).where(similar["count"] >= min_size)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count explicit and hidden missing values for every column."""
    report = pd.DataFrame({"isna": df.isna().sum(), "hidden": hidden_missing(df).sum()})
    report["total"] = report["isna"] + report["hidden"]
    report["total_pct"] = (report["total"] / len(df) * 100).round(2)
    return report.sort_values("total", ascending=False, kind="stable")


# Sellers write without Azerbaijani letters too, so both spellings are matched.
CREDIT_TEXT = r"ilkin|haz[ıi]r\s*kredit"
PLATE_TEXT = r"n[öo]mr[əe]si\s*sat[ıi]l"
DAMAGE_TEXT = r"q[əe]za|yan[ıi]b|zap[cç]ast|hiss[əe]\s*hiss[əe]"


def mentions(df: pd.DataFrame, pattern: str) -> pd.Series:
    """Return True where the description matches the pattern."""
    # "İ".lower() leaves a combining dot behind, so it is replaced first.
    text = df["Description"].fillna("").str.replace("İ", "i").str.lower()
    return text.str.contains(pattern, regex=True)


def suspicious_prices(df: pd.DataFrame, factor: float = 3.0) -> pd.DataFrame:
    """Return listings priced more than factor times away from similar cars.

    likely_reason is a hint for a manual review, not a verified label.
    """
    ratio = price_vs_similar(df, df["price_azn"])
    found = df[(ratio < 1 / factor) | (ratio > factor)].copy()
    found["ratio"] = ratio
    low = found["ratio"] < 1

    reason = pd.Series("unexplained", index=found.index)
    reason[low & (found["Condition"].str.startswith("Vuruğu var", na=False) | mentions(found, DAMAGE_TEXT))] = "damaged or for parts"
    reason[low & mentions(found, CREDIT_TEXT)] = "down payment"
    reason[low & mentions(found, PLATE_TEXT)] = "number plate only"
    reason[found["ratio"].between(8, 12)] = "extra zero"
    found["likely_reason"] = reason
    return found.sort_values("ratio")
