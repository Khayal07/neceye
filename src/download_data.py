"""Download the turbo.az listings from Hugging Face into data/raw/."""
from pathlib import Path

from datasets import load_dataset

DATASET = "vrashad/turbo_az"
# Row numbers in reference/excluded_listings.csv depend on this exact version.
REVISION = "0889691a829308519b13aef0e194c81e0a7e1741"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "turbo_az.parquet"


def main() -> None:
    if OUT.exists():
        print(f"Already downloaded: {OUT}")
        return
    df = load_dataset(DATASET, split="train", revision=REVISION).to_pandas()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Saved {len(df):,} rows, {df.shape[1]} columns to {OUT}")


if __name__ == "__main__":
    main()
