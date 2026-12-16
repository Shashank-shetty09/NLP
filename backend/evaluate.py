"""Evaluate the pretrained sentence sentiment model on human-labeled aspect sentences.

Fill data/labeled_reviews_template.csv with representative sentences and gold_sentiment
(positive/negative). This evaluates sentiment only, not aspect extraction or objective movie quality.
"""
import os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from transformers import pipeline

MODEL = os.getenv("SENTIMENT_MODEL", "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "labeled_reviews_template.csv")

def main():
    df = pd.read_csv(DATA_PATH)
    required = {"text", "aspect", "gold_sentiment"}
    if not required.issubset(df.columns):
        raise SystemExit(f"CSV must contain columns: {sorted(required)}")
    df = df.dropna(subset=["text", "gold_sentiment"])
    df["gold_sentiment"] = df["gold_sentiment"].str.lower().str.strip()
    df = df[df["gold_sentiment"].isin(["positive", "negative"])]
    if len(df) < 20:
        raise SystemExit(f"Only {len(df)} labeled rows found. Add at least 20 rows; 200+ balanced, diverse examples are a better starting point.")
    clf = pipeline("sentiment-analysis", model=MODEL, truncation=True)
    preds = [clf(str(t)[:1500])[0]["label"].lower() for t in df["text"]]
    y_true = df["gold_sentiment"].tolist()
    print(f"Rows evaluated: {len(df)}")
    print(f"Accuracy: {accuracy_score(y_true, preds):.3f}")
    print(f"Macro-F1: {f1_score(y_true, preds, average='macro'):.3f}")
    print("\nClassification report:\n", classification_report(y_true, preds, labels=["negative", "positive"], zero_division=0))
    print("Confusion matrix (rows=gold negative/positive; columns=predicted negative/positive):\n", confusion_matrix(y_true, preds, labels=["negative", "positive"]))
    print("\nNote: evaluation quality depends on your manually verified labels and how representative they are.")

if __name__ == "__main__":
    main()
