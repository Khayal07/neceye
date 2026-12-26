"""Try to read the mileage from a listing text. Used only to measure how often this works.

The rules were fixed before the 200 finds in reference/mileage_review.csv were read and
were not changed after it. Known weak point: a number under 1,000 before "km" is taken
as thousands, so "350 km" becomes 350,000.
"""
import re

import pandas as pd

LETTERS = str.maketrans("əöüğışç", "eougisc")

WORD = r"(?:pr[oa]b[ei]r?\w{0,2}[gqk]|yur[uy]\w{0,3}[swh]|yuruy)\w*"
NUMBER = r"(?<!\d)(?<!\d[.,/+-])(?P<number>\d{1,3}(?:[ .,]\d{3})+|\d{1,6})(?!\d)"
THOUSAND = r"(?:\s*-?\s*(?P<thousand>min|k)(?=\w{0,3}\b))?"
UNIT = r"(?:\s*-?\s*(?P<unit>km|kilomet\w*|mil|mile|miles|ml)(?:[- ]?(?:de|di|dir|dedi|dedir|le|da|dadir))?\b)?"
AMOUNT = NUMBER + THOUSAND + UNIT

# Between the word and the number: a few words, but no other number and no new sentence.
AFTER_WORD = re.compile(WORD + r"[^\d.!?;%]{0,25}?" + AMOUNT)
BEFORE_WORD = re.compile(AMOUNT + r"[^\d.!?;,%]{0,15}?" + WORD)

# Guarantee, service intervals, consumption, cameras, prices and warnings are not mileage.
OTHER_MEANING = re.compile(
    r"zemanet|zamanet|q[ae]rant|garant|\byag|servis|deyis|serf|litr|kamera|kredit|azn|manat|\bher\b|yalan|silin|bur[ad]*da"
)
# The range of an electric car on one charge.
RANGE_BEFORE = re.compile(r"(?:maksimal|maximal|maksimum|elektrik\w*|sarj\w*|zaryad\w*)\W*$")
RANGE_AFTER = re.compile(r"^.{0,15}(?:sarj|zaryad|imkan)")
# The mileage on the day the car was bought or brought, or the mileage of other cars.
OLD_VALUE = re.compile(r"^\W*(?:\w+\W+){0,4}?(?:alin|alm[ia]s|alib|getir|getdir|gelib|gelmis|mended|bizded|olanlar)")
WITH_MILEAGE = re.compile(r"(?:le|la|len|lan|nen|den|dan|de|da)$")
OTHER_UNIT = re.compile(r"\s*-?\s*(?:%|faiz|azn|manat|man\b|\$|usd|eur|litr|lt|ay\b|il\b|ci\b|cu\b|motor|at\b|a\.g|hp|kub)")

KM_PER_MILE = 1.609344


def normalise(text: str) -> str:
    """Return the text in lower case, with Latin letters and single spaces."""
    text = text.replace("İ", "i").replace("I", "i").lower().translate(LETTERS)
    return re.sub(r"\s+", " ", text)


def read_mileage(text: str) -> float | None:
    """Return the mileage in km if a number stands next to a mileage word, else None."""
    text = normalise(text)
    for pattern in (AFTER_WORD, BEFORE_WORD):
        for match in pattern.finditer(text):
            if OTHER_MEANING.search(match.group()) or OTHER_UNIT.match(text, match.end("number")):
                continue
            before, after = text[max(0, match.start() - 15):match.start()], text[match.end():match.end() + 45]
            if RANGE_BEFORE.search(before) or RANGE_AFTER.search(after):
                continue
            if OLD_VALUE.search(after) and (WITH_MILEAGE.search(match.group()) or "olanlar" in after[:25]):
                continue
            value = int(re.sub(r"\D", "", match["number"]))
            if match["thousand"] and value < 1000:
                value *= 1000
            is_year = 1950 <= value <= 2030 and not match["unit"]
            if (match["unit"] or "").startswith("m"):
                value *= KM_PER_MILE
            if 1_000 <= value <= 1_000_000 and not is_year:
                return round(value)
    return None


def mileage_column(description: pd.Series) -> pd.Series:
    """Return the mileage in km of each text, NaN where none was read."""
    return description.map(read_mileage).astype("float64")
