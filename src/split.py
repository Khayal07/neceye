"""Split the clean listings into train, validation and test, and read the split back."""
from pathlib import Path

import numpy as np
import pandas as pd

from clean import clean_listings

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "reference" / "split.csv"

SEED = 42
BLOCK_SIZE = 20
PERCENT = {"train": 70, "validation": 15, "test": 15}


def read_clean_listings() -> pd.DataFrame:
    """Return the clean listings, built from the files in data/ and reference/."""
    return clean_listings(
        raw=pd.read_parquet(ROOT / "data" / "raw" / "turbo_az.parquet"),
        rates=pd.read_csv(ROOT / "reference" / "cbar_rates.csv", parse_dates=["date"]),
        excluded=pd.read_csv(ROOT / "reference" / "excluded_listings.csv"),
    )


def block_labels(size: int) -> list[str]:
    """Return size labels as close to 70/15/15 as whole numbers allow.

    Every part first gets its share rounded down. The places left over go to the
    parts that lost most by rounding, and validation goes before test in a tie.
    A block of 20 gives 14/3/3 and a block of 17 gives 12/3/2.
    """
    counts = {part: size * percent // 100 for part, percent in PERCENT.items()}
    lost = {part: size * percent % 100 for part, percent in PERCENT.items()}
    left_over = size - sum(counts.values())
    for part in sorted(lost, key=lost.get, reverse=True)[:left_over]:
        counts[part] += 1
    return [part for part, count in counts.items() for _ in range(count)]


def make_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return one line per listing with the columns row and split.

    The unit is a car_id, so its listings always stay together. Units are sorted
    by median price and cut into blocks of 20 neighbours. The labels are shuffled
    inside each block, which gives all parts a similar price distribution.
    """
    units = df.groupby("car_id")["price_azn"].median().reset_index()
    # car_id decides between equal prices, so the order never depends on the computer.
    units = units.sort_values(["price_azn", "car_id"], ignore_index=True)

    # RandomState is slower than default_rng, but NumPy keeps its results fixed.
    random = np.random.RandomState(seed)
    labels = []
    for start in range(0, len(units), BLOCK_SIZE):
        size = min(BLOCK_SIZE, len(units) - start)
        labels.extend(random.permutation(block_labels(size)).tolist())

    split = df["car_id"].map(dict(zip(units["car_id"], labels)))
    return split.rename("split").rename_axis("row").reset_index().sort_values("row", ignore_index=True)


def load_split(df: pd.DataFrame, include_test: bool = False, path: Path = SPLIT_FILE) -> dict[str, pd.DataFrame]:
    """Return the parts of df saved in the split file: train and validation.

    The test part is returned only with include_test=True. It is meant for the
    final evaluation. If the listings no longer match the file, this fails
    instead of making a new split.
    """
    saved = pd.read_csv(path).set_index("row")["split"]
    if saved.index.has_duplicates or set(saved.index) != set(df.index):
        raise ValueError("The listings do not match the split file")
    if not saved.isin(list(PERCENT)).all():
        raise ValueError("The split file has an unknown part name")

    split = saved.reindex(df.index)
    if split.groupby(df["car_id"]).nunique().gt(1).any():
        raise ValueError("A car_id is in more than one part")

    parts = [part for part in PERCENT if part != "test" or include_test]
    return {part: df[split.eq(part)].copy() for part in parts}


def main() -> None:
    split = make_split(read_clean_listings())
    if SPLIT_FILE.exists():
        if not split.equals(pd.read_csv(SPLIT_FILE)):
            raise ValueError(f"{SPLIT_FILE.name} differs from a new split and was not changed")
        print(f"{SPLIT_FILE.name} already exists and is identical")
        return
    split.to_csv(SPLIT_FILE, index=False, lineterminator="\n")
    print(f"Saved {len(split):,} rows to {SPLIT_FILE.name}")


if __name__ == "__main__":
    main()
