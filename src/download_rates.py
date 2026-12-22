"""Download the official CBAR exchange rates for the listing dates into reference/."""
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URL = "https://www.cbar.az/currencies/{:%d.%m.%Y}.xml"
CURRENCIES = ("USD", "EUR")
# Listings run from 2024-03-15 to 2024-04-15. The earlier days make sure that
# the first listing date has a previous rate to fall back on.
START, END = "2024-03-11", "2024-04-15"
OUT = Path(__file__).resolve().parents[1] / "reference" / "cbar_rates.csv"


def fetch(day: pd.Timestamp) -> dict:
    """Return the bulletin CBAR serves for a day.

    On a day without a bulletin CBAR serves an earlier one, so the date is
    taken from the bulletin itself and not from the request.
    """
    with urlopen(URL.format(day), timeout=30) as response:
        root = ET.fromstring(response.read())
    row = {"date": pd.to_datetime(root.get("Date"), format="%d.%m.%Y")}
    for code in CURRENCIES:
        node = root.find(f".//Valute[@Code='{code}']")
        row[code] = float(node.findtext("Value")) / float(node.findtext("Nominal"))
    return row


def main() -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, pd.date_range(START, END)))
    rates = pd.DataFrame(rows).drop_duplicates().sort_values("date")
    if rates["date"].duplicated().any():
        raise ValueError("CBAR returned different rates for the same date")
    OUT.parent.mkdir(exist_ok=True)
    rates.to_csv(OUT, index=False)
    print(f"Saved {len(rates)} bulletins to {OUT.name}")


if __name__ == "__main__":
    main()
