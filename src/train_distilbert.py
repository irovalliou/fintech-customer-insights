"""Fine-tune DistilBERT to predict the complaint topic, using the LLM labels as training data."""
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

from taxonomy import TOPIC_NAMES

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = Path("models/distilbert-topic")
GOLD_PATH = Path("eval/gold_set_to_label.xlsx")

label2id = {name: i for i, name in enumerate(TOPIC_NAMES)}
id2label = {i: name for name, i in label2id.items()}

# 1. Data: reviews + LLM labels (the LLM acts as the "teacher")
reviews = pd.read_csv("data/processed/reviews_clean.csv")
labels = pd.read_csv("data/processed/llm_labels.csv")
df = reviews.merge(labels, on="review_id")[["review_id", "text", "topic"]]

# Keep the validation-set reviews out of training, so the final evaluation is fair
gold_ids = set(pd.read_excel(GOLD_PATH)["review_id"])
df = df[~df["review_id"].isin(gold_ids)].copy()
df["label"] = df["topic"].map(label2id)
print(f"Training examples: {len(df)}")
print(df["topic"].value_counts(), "\n")

train_df, val_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)

# 2. Tokenize: turn text into token IDs the model understands
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)


train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(tokenize, batched=True)
val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(tokenize, batched=True)

# 3. Model: pretrained DistilBERT + a new classification head for our 10 topics
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(TOPIC_NAMES), id2label=id2label, label2id=label2id
)


def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        # macro F1 treats every topic equally, so rare topics (e.g. fraud) count too
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=3,
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    save_total_limit=1,
    logging_steps=50,
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

# 4. Train and save
trainer.train()
print(trainer.evaluate())
trainer.save_model(str(OUTPUT_DIR / "final"))