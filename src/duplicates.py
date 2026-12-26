"""Find listings that may describe the same car, so a split can keep them together."""
import re
from collections import defaultdict
from itertools import combinations

import pandas as pd

SPEC = ["Band", "Model", "Year", "Color", "Engine volume", "Horsepower", "Box", "Gear", "Ban type"]
CAR = ["Band", "Model", "Year"]
PHRASE_WORDS = 3
LATIN = str.maketrans("əıöüğşçw", "eiougscs")


def is_exact_duplicate(df: pd.DataFrame, keep: str | bool = "first") -> pd.Series:
    """Return True where every column except the link and the date repeats."""
    return df.duplicated(df.columns.difference(["Link", "Classified Date"]).tolist(), keep=keep)


def normalised_words(text: str) -> list[str]:
    """Return the words of a text without case, punctuation and spelling variants.

    Sellers write the same word as "vəziyyət", "veziyyet" or "veziyet".
    """
    if not isinstance(text, str):
        return []
    text = text.replace("İ", "i").lower().translate(LATIN)
    return re.findall(r"[^\W_]+", re.sub(r"([^\W\d_])\1+", r"\1", text))


def phrases(text: str) -> set[tuple[str, ...]]:
    """Return all runs of three normalised words."""
    words = normalised_words(text)
    return set(zip(*(words[i:] for i in range(PHRASE_WORDS))))


def own_phrases(df: pd.DataFrame) -> dict[int, set]:
    """Return the phrases of each listing that no other brand, model or year uses.

    This removes dealer templates and common sentences such as "no problems".
    """
    found = {row: phrases(text) for row, text in df["Description"].items()}
    seen, common = set(), set()
    for rows in df.groupby(CAR).groups.values():
        car_phrases = set().union(*(found[row] for row in rows))
        common |= car_phrases & seen
        seen |= car_phrases
    return {row: items - common for row, items in found.items()}


def similar_text_pairs(own: dict[int, set], group: pd.Series) -> pd.DataFrame:
    """Return pairs of rows from the same group that share own phrases.

    overlap is the share of the shorter listing's own phrases found in the other.
    """
    rows_of = defaultdict(list)
    for row, items in own.items():
        for phrase in items:
            rows_of[phrase].append(row)

    group = group.to_dict()
    shared = defaultdict(int)
    for rows in rows_of.values():
        for a, b in combinations(rows, 2):
            if group[a] == group[b]:
                shared[a, b] += 1

    return pd.DataFrame(
        [(a, b, n, n / min(len(own[a]), len(own[b]))) for (a, b), n in shared.items()],
        columns=["a", "b", "shared", "overlap"],
    )


def repost_pairs(df: pd.DataFrame, min_shared: int = 3, min_overlap: float = 0.5) -> pd.DataFrame:
    """Return pairs of used cars with the same specification and the same own text.

    New cars are left out: a dealer sells many identical ones with one text.
    """
    used = df["Is new"].eq("No")
    # Phrases are compared with all listings, new ones too, to recognise templates.
    own = {row: items for row, items in own_phrases(df).items() if used[row]}
    pairs = similar_text_pairs(own, df.groupby(SPEC).ngroup())
    enough = pairs["shared"].ge(min_shared) & pairs["overlap"].ge(min_overlap)
    return pairs[enough].sort_values(["a", "b"], ignore_index=True)


def same_text_pairs(df: pd.DataFrame, min_words: int = 3) -> pd.DataFrame:
    """Return pairs of used cars with the same specification and the same whole text.

    Dealer templates count too, so a pair is only possibly the same car. Each
    listing is paired with the first one of its group, which is enough to join them.
    """
    words = df.loc[df["Is new"].eq("No"), "Description"].map(normalised_words)
    text = words[words.str.len().ge(min_words)].str.join(" ")
    listings = df.loc[text.index, SPEC].assign(text=text)
    row = listings.index.to_series()
    first = row.groupby([listings[col] for col in listings]).transform("first")
    return pd.DataFrame({"a": first, "b": row})[first.ne(row)].reset_index(drop=True)


def add_car_id(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with car_id, equal for listings that may be the same car.

    Exact duplicates and the given pairs are joined, also through a third listing.
    car_id is the smallest row number of the group. No row is dropped.
    """
    car_id = {row: row for row in df.index}

    def root(row: int) -> int:
        while car_id[row] != row:
            row = car_id[row]
        return row

    columns = df.columns.difference(["Link", "Classified Date"]).tolist()
    exact = df[is_exact_duplicate(df, keep=False)].groupby(columns, dropna=False).groups.values()
    links = [(rows[0], row) for rows in exact for row in rows[1:]]
    links += zip(pairs["a"], pairs["b"])
    for a, b in links:
        low, high = sorted((root(a), root(b)))
        car_id[high] = low

    out = df.copy()
    out["car_id"] = [root(row) for row in df.index]
    return out


def group_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with car_id from all rules, to be used for the split.

    car_id means "may be the same car", not "is the same car". Joining too much
    is almost harmless, because no row is dropped. A missed repost is a leak.
    """
    return add_car_id(df, pd.concat([repost_pairs(df), same_text_pairs(df)]))
