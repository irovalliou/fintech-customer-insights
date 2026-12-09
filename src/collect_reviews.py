"""
Collect public Google Play reviews for fintech/payment apps.
Usernames and profile images are dropped to avoid storing personal data (PII).
"""
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews

# App name -> Google Play app ID
APPS = {
    "PayPal": "com.paypal.android.p2pmobile",
    "Revolut": "com.revolut.revolut",
    "Wise": "com.transferwise.android",
}

REVIEWS_PER_APP = 2000
BATCH_SIZE = 200
OUTPUT_PATH = Path("data/raw/reviews.csv")


def fetch_app_reviews(app_name: str, app_id: str, n_reviews: int) -> list[dict]:
    """Fetch the newest English reviews for one app, in batches."""
    collected = []
    token = None

    while len(collected) < n_reviews:
        batch, token = reviews(
            app_id,
            lang="en",
            country="gb",
            sort=Sort.NEWEST,
            count=BATCH_SIZE,
            continuation_token=token,
        )
        if not batch:
            break

        for r in batch:
            collected.append({
                "review_id": r["reviewId"],
                "app": app_name,
                "text": r["content"],
                "rating": r["score"],
                "thumbs_up": r["thumbsUpCount"],
                "app_version": r.get("appVersion"),
                "date": r["at"],
                "company_replied": r.get("replyContent") is not None,
            })

        print(f"  {app_name}: {len(collected)} reviews")
        time.sleep(1)  # be polite to the server

    return collected[:n_reviews]


def main():
    all_reviews = []
    for app_name, app_id in APPS.items():
        print(f"Fetching {app_name}...")
        all_reviews.extend(fetch_app_reviews(app_name, app_id, REVIEWS_PER_APP))

    df = pd.DataFrame(all_reviews)

    # Basic cleaning: drop empty texts and duplicates
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset="review_id")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved {len(df)} reviews to {OUTPUT_PATH}")
    print(df.groupby("app")["rating"].agg(["count", "mean"]).round(2))


if __name__ == "__main__":
    main()
    