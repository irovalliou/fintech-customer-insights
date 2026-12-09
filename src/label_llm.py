"""Label fintech app reviews with an LLM (Gemini) using structured output."""
import os

import pandas as pd
from dotenv import load_dotenv
from google import genai

from schemas import ReviewLabel
from taxonomy import LABELING_RULES, TOPICS
import time
from google.genai import errors

load_dotenv()  # reads GEMINI_API_KEY and GEMINI_MODEL from .env
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def build_prompt(review_text: str) -> str:
    topics = "\n".join(f"- {name}: {desc}" for name, desc in TOPICS.items())
    return f"""You are an analyst classifying customer reviews of fintech and payment apps.

Topics:
{topics}

Rules:{LABELING_RULES}
Review:
\"\"\"{review_text}\"\"\"
"""


def label_review(review_text: str, max_retries: int = 5) -> ReviewLabel:
    """Call the LLM, retrying with exponential backoff on temporary errors."""
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=build_prompt(review_text),
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ReviewLabel,
                    "temperature": 0,  # we want consistent labels, not creativity
                },
            )
            return response.parsed

        except errors.ServerError:
            pass  # 5xx: server overloaded -> retry
        except errors.ClientError as e:
            if e.code != 429:  # 429 = rate limit -> retry; anything else is a real error
                raise

        wait = 5 * 2 ** attempt  # 5s, 10s, 20s, 40s, 80s
        print(f"  ...temporary error, retrying in {wait}s ({attempt + 1}/{max_retries})")
        time.sleep(wait)

    raise RuntimeError(f"Failed after {max_retries} retries")
if __name__ == "__main__":
    df = pd.read_csv("data/processed/reviews_clean.csv")
    sample = df.sample(5, random_state=42)

    for _, row in sample.iterrows():
        label = label_review(row["text"])
        print(f"[{row['app']} | {row['rating']}*] {row['text'][:150]}")
        print(f"  -> topic={label.topic.value}, sentiment={label.sentiment.value}, "
              f"urgency={label.urgency.value}")
        print(f"  -> summary: {label.summary}\n")
