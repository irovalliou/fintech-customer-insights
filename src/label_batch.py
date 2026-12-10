"""Label all cleaned reviews with the LLM, in batches, with resume support."""
import sys
import time
from pathlib import Path

import pandas as pd
from google.genai import errors
from pydantic import BaseModel

from label_llm import MODEL, client
from schemas import ReviewLabel
from taxonomy import LABELING_RULES, TOPICS

INPUT_PATH = Path("data/processed/reviews_clean.csv")
OUTPUT_PATH = Path("data/processed/llm_labels.csv")
BATCH_SIZE = 20
PAUSE_SECONDS = 4  # stay within free-tier rate limits


class LabeledReview(ReviewLabel):
    idx: int  # position of the review inside the batch


class BatchLabels(BaseModel):
    labels: list[LabeledReview]


def build_batch_prompt(texts: list[str]) -> str:
    topics = "\n".join(f"- {name}: {desc}" for name, desc in TOPICS.items())
    reviews = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(texts))
    return f"""You are an analyst classifying customer reviews of fintech and payment apps.

Topics:
{topics}

Rules:{LABELING_RULES}
- Label EVERY review below. Return one label per review, using its number as idx.

Reviews:
{reviews}
"""


def generate_with_retry(prompt: str, max_retries: int = 5) -> BatchLabels:
    """Call the LLM, retrying with exponential backoff on temporary errors."""
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": BatchLabels,
                    "temperature": 0,
                },
            )
        except errors.ServerError as e:
            reason = f"server error {e.code}"
        except errors.ClientError as e:
            if e.code != 429:  # anything other than rate limit is a real error
                raise
            reason = f"rate limit 429: {e.message}"
        else:
            if response.parsed is not None:
                return response.parsed
            finish = response.candidates[0].finish_reason if response.candidates else None
            reason = f"could not parse response (finish_reason={finish})"

        wait = 5 * 2 ** attempt
        print(f"  ...{reason} -> retrying in {wait}s ({attempt + 1}/{max_retries})")
        time.sleep(wait)

    raise RuntimeError(f"Failed after {max_retries} retries") 


def main(max_batches: int | None = None):
    df = pd.read_csv(INPUT_PATH)

    # Resume: skip reviews already labeled in a previous run
    if OUTPUT_PATH.exists():
        done_ids = set(pd.read_csv(OUTPUT_PATH)["review_id"])
        df = df[~df["review_id"].isin(done_ids)]
    print(f"Reviews left to label: {len(df)}")

    batches = [df.iloc[i:i + BATCH_SIZE] for i in range(0, len(df), BATCH_SIZE)]
    if max_batches:
        batches = batches[:max_batches]

        consecutive_failures = 0
    for b, batch in enumerate(batches, start=1):
        try:
            result = generate_with_retry(build_batch_prompt(batch["text"].tolist()))
        except RuntimeError:
            consecutive_failures += 1
            print(f"Batch {b}/{len(batches)}: failed, skipping (will retry on next run)")
            if consecutive_failures >= 3:
                print("3 batches failed in a row -> stopping. Try again later.")
                break
            continue
        consecutive_failures = 0

        rows = []
        for item in result.labels:
            if 0 <= item.idx < len(batch):  # ignore invalid indexes
                rows.append({
                    "review_id": batch.iloc[item.idx]["review_id"],
                    "topic": item.topic.value,
                    "sentiment": item.sentiment.value,
                    "urgency": item.urgency.value,
                    "summary": item.summary,
                })

        if not rows:
            print(f"Batch {b}/{len(batches)}: no valid labels, will retry on next run")
            continue

        out = pd.DataFrame(rows).drop_duplicates(subset="review_id")
        out.to_csv(OUTPUT_PATH, mode="a", header=not OUTPUT_PATH.exists(), index=False)
        print(f"Batch {b}/{len(batches)}: labeled {len(out)}/{len(batch)}")
        time.sleep(PAUSE_SECONDS)

    print("\nDone. Run again to label any reviews that were missed.")


if __name__ == "__main__":
    # Optional argument: number of batches to run, e.g. `python src/label_batch.py 2`
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)