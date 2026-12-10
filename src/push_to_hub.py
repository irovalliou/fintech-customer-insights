"""Upload the fine-tuned DistilBERT model to the Hugging Face Hub."""
from huggingface_hub import whoami
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "models/distilbert-topic/final"
REPO_NAME = "fintech-review-topic-distilbert"

username = whoami()["name"]  # the account you logged in with
repo_id = f"{username}/{REPO_NAME}"

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model.push_to_hub(repo_id)
tokenizer.push_to_hub(repo_id)
print(f"\nDone! Your model is here: https://huggingface.co/{repo_id}")