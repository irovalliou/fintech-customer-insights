"""Compare LLM labels against the manually reviewed validation set."""
import time
from pathlib import Path

import pandas as pd

from label_llm import label_review

GOLD_PATH = Path("eval/gold_set_to_label.xlsx")
OUTPUT_PATH = Path("eval/llm_vs_gold.csv")

gold = pd.read_excel(GOLD_PATH).dropna(subset=["topic", "sentiment"])
print(f"Labeled reviews in validation set: {len(gold)}\n")

llm_topics, llm_sentiments = [], []
for i, (_, row) in enumerate(gold.iterrows(), start=1):
    label = label_review(row["text"])
    llm_topics.append(label.topic.value)
    llm_sentiments.append(label.sentiment.value)
    print(f"  {i}/{len(gold)} done")
    time.sleep(2)  # stay within free-tier rate limits

gold["llm_topic"] = llm_topics
gold["llm_sentiment"] = llm_sentiments
gold.to_csv(OUTPUT_PATH, index=False)

topic_acc = (gold["topic"] == gold["llm_topic"]).mean()
sent_acc = (gold["sentiment"] == gold["llm_sentiment"]).mean()
print(f"\nTopic accuracy:     {topic_acc:.0%}")
print(f"Sentiment accuracy: {sent_acc:.0%}")

disagreements = gold[gold["topic"] != gold["llm_topic"]]
print(f"\nTopic disagreements ({len(disagreements)}):")
for _, row in disagreements.iterrows():
    print(f"- {row['text'][:90]}")
    print(f"    gold={row['topic']}  |  llm={row['llm_topic']}")