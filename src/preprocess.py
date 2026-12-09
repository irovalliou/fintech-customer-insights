"""
Clean raw reviews: drop short reviews and keep English only.

Why drop reviews with < 5 words?
- They carry little information for topic classification ("good", "super").
- Language detection is unreliable on them (e.g. "good" was detected as Somali).
"""
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0  # reproducible language detection

RAW_PATH = Path("data/raw/reviews.csv")
OUTPUT_PATH = Path("data/processed/reviews_clean.csv")
MIN_WORDS = 5


def safe_detect(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "unknown"


def main():
    df = pd.read_csv(RAW_PATH, parse_dates=["date"])
    print(f"Raw reviews: {len(df)}")

    df["n_words"] = df["text"].str.split().str.len()
    df = df[df["n_words"] >= MIN_WORDS].copy()
    print(f"After dropping reviews with < {MIN_WORDS} words: {len(df)}")

    df["lang"] = df["text"].apply(safe_detect)
    df = df[df["lang"] == "en"].drop(columns="lang")
    print(f"After keeping English only: {len(df)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")
    print(df.groupby("app")["rating"].agg(["count", "mean"]).round(2))


if __name__ == "__main__":
    main()