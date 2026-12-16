"""Step 8a-ii: blind check of Gemini's labels against a human.
   1) python -m src.validate_gemini --sample   -> writes headlines for YOU to label (no AI answers)
   2) fill in my_relevant (y/n) and my_sentiment (positive/neutral/negative) in the CSV
   3) python -m src.validate_gemini --score    -> agreement, kappa, confusion matrix"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HEADLINES_LOG = Path("data/alerts/headlines_log.csv")
SYMBOLS_FILE = Path("data/processed/nifty50_symbols.csv")
TO_LABEL = Path("reports/validation_to_label.csv")      # for you: headlines only
KEY = Path("reports/validation_key.csv")                # Gemini's answers, kept separate
SAMPLE_SIZE = 50


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "y", "yes", "1"])


def make_sample() -> None:
    log = pd.read_csv(HEADLINES_LOG).dropna(subset=["relevant"]).drop_duplicates("title")
    log["relevant"] = as_bool(log["relevant"])
    half = SAMPLE_SIZE // 2
    picked = pd.concat([
        log[log["relevant"]].sample(min(half, int(log["relevant"].sum())), random_state=42),
        log[~log["relevant"]].sample(min(half, int((~log["relevant"]).sum())), random_state=42),
    ]).sample(frac=1, random_state=42).reset_index(drop=True)          # shuffle the mix
    picked.insert(0, "item", range(1, len(picked) + 1))
    picked["company"] = picked["symbol"].map(pd.read_csv(SYMBOLS_FILE).set_index("symbol")["company"])

    TO_LABEL.parent.mkdir(parents=True, exist_ok=True)
    (picked[["item", "symbol", "company", "title"]]
        .assign(my_relevant="", my_sentiment="")
        .to_csv(TO_LABEL, index=False))
    picked[["item", "relevant", "sentiment"]].to_csv(KEY, index=False)
    print(f"Wrote {len(picked)} headlines to {TO_LABEL}  (don't open {KEY} until you're done!)")


def score() -> None:
    df = pd.read_csv(TO_LABEL).merge(pd.read_csv(KEY), on="item")
    df = df[df["my_relevant"].notna() & (df["my_relevant"].astype(str).str.strip() != "")]
    me, ai = as_bool(df["my_relevant"]), as_bool(df["relevant"])

    print(f"Labelled by you: {len(df)}")
    print(f"Relevance agreement: {(me == ai).mean():.0%}   |   Cohen's kappa: {cohen_kappa_score(me, ai):.2f}")
    cm = confusion_matrix(me, ai, labels=[True, False])
    print("\n                    Gemini: relevant   Gemini: not")
    print(f"  You: relevant        {cm[0][0]:>8}        {cm[0][1]:>8}")
    print(f"  You: not relevant    {cm[1][0]:>8}        {cm[1][1]:>8}")

    both = df[me & ai]                                   # sentiment only matters when both say relevant
    if len(both):
        same = both["my_sentiment"].astype(str).str.strip().str.lower() == both["sentiment"].str.lower()
        print(f"\nSentiment agreement on {len(both)} headlines you both called relevant: {same.mean():.0%}")
        print(both.loc[~same, ["item", "title", "my_sentiment", "sentiment"]].to_string(index=False))
    rel_diff = df[me != ai]
    if len(rel_diff):
        print("\nRelevance disagreements (you vs Gemini):")
        print(rel_diff[["item", "title", "my_relevant", "relevant"]].to_string(index=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    make_sample() if args.sample else score() if args.score else p.print_help()