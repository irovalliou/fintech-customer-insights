"""Compare DistilBERT (student) with the LLM (teacher) on the manually reviewed validation set."""
import time

import pandas as pd
from transformers import pipeline

MODEL_PATH = "models/distilbert-topic/final"
results = pd.read_csv("eval/llm_vs_gold.csv")  # gold labels + LLM predictions (from evaluate_llm.py)

classifier = pipeline("text-classification", model=MODEL_PATH, truncation=True, max_length=128)
classifier("warm-up")  # first call is always slower, so we don't time it

start = time.perf_counter()
preds = classifier(results["text"].tolist(), batch_size=16)
elapsed = time.perf_counter() - start
results["bert_topic"] = [p["label"] for p in preds]

llm_acc = (results["topic"] == results["llm_topic"]).mean()
bert_acc = (results["topic"] == results["bert_topic"]).mean()
agree = (results["llm_topic"] == results["bert_topic"]).mean()

print(f"Validation reviews: {len(results)}\n")
print(f"LLM (Gemini) topic accuracy: {llm_acc:.0%}")
print(f"DistilBERT topic accuracy:   {bert_acc:.0%}")
print(f"DistilBERT agrees with LLM:  {agree:.0%}")
print(f"\nDistilBERT speed: {elapsed / len(results) * 1000:.0f} ms per review (local, no API cost)")

results.to_csv("eval/model_comparison.csv", index=False)

print("\nDistilBERT disagreements with gold:")
for _, r in results[results["topic"] != results["bert_topic"]].iterrows():
    print(f"- {r['text'][:90]}")
    print(f"    gold={r['topic']} | bert={r['bert_topic']} | llm={r['llm_topic']}")