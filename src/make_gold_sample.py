"""Create a stratified sample of reviews for manual (gold) labeling, as Excel with dropdowns."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from openpyxl.worksheet.datavalidation import DataValidation

from taxonomy import TOPIC_NAMES

INPUT_PATH = Path("data/processed/reviews_clean.csv")
OUTPUT_PATH = Path("eval/gold_set_to_label.xlsx")
N_PER_APP = 50

df = pd.read_csv(INPUT_PATH)

# Same number of reviews from each app, so no app dominates the evaluation
gold = (
    df.groupby("app")
    .sample(n=N_PER_APP, random_state=123)
    .sample(frac=1, random_state=123)  # shuffle
    [["review_id", "app", "rating", "text"]]
)
gold["topic"] = ""
gold["sentiment"] = ""

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
gold.to_excel(OUTPUT_PATH, index=False)

# Add dropdowns and readable formatting
wb = load_workbook(OUTPUT_PATH)
ws = wb.active
last_row = len(gold) + 1

topic_dv = DataValidation(type="list", formula1='"' + ",".join(TOPIC_NAMES) + '"')
sentiment_dv = DataValidation(type="list", formula1='"positive,neutral,negative"')
ws.add_data_validation(topic_dv)
ws.add_data_validation(sentiment_dv)
topic_dv.add(f"E2:E{last_row}")
sentiment_dv.add(f"F2:F{last_row}")

ws.column_dimensions["D"].width = 90
ws.column_dimensions["E"].width = 26
ws.column_dimensions["F"].width = 12
for (cell,) in ws.iter_rows(min_row=2, min_col=4, max_col=4):
    cell.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"  # keep the header visible while scrolling

wb.save(OUTPUT_PATH)
print(f"Saved {len(gold)} reviews to {OUTPUT_PATH}")