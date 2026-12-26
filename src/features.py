"""Turn cleaned listings into model features."""
import pandas as pd

SUPPLY_OPTIONS = (
    "ABS",
    "Arxa görüntü kamerası",
    "Dəri salon",
    "Kondisioner",
    "Ksenon lampalar",
    "Lyuk",
    "Mərkəzi qapanma",
    "Oturacaqların isidilməsi",
    "Oturacaqların ventilyasiyası",
    "Park radarı",
    "Yan pərdələr",
    "Yağış sensoru",
    "Yüngül lehimli disklər",
)


def supply_columns(supply: pd.Series) -> pd.DataFrame:
    """Return one 0/1 column per option, plus supply_count.

    0 means that the seller did not tick the option, not that the car lacks it.
    """
    listed = supply.str.split(";").map(lambda options: {option.strip() for option in options} - {""})
    unknown = set().union(*listed) - set(SUPPLY_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown supply options: {sorted(unknown)}")
    columns = pd.DataFrame(
        {option: listed.map(lambda options, option=option: int(option in options)) for option in SUPPLY_OPTIONS},
        index=supply.index,
    )
    columns["supply_count"] = columns.sum(axis=1)
    return columns


CATEGORIES = (
    "Fuel type",
    "Box",
    "Gear",
    "Ban type",
    "Condition",
    "Owners count",
    "Seats count",
    "Color",
)


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the columns every model learns from.

    Nothing is learned from the data here, so an unknown brand or model passes through
    and each model decides how to handle it. Prices and texts are never included.
    """
    cars = df[["Band", "Model", "Year", "Engine volume", "Horsepower", *CATEGORIES]]
    return cars.join(supply_columns(df["Supply"]))
