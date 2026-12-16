"""Step 7b: what can today's features predict about the next 5 days?
   --target beat_5d      direction: beats the 50-stock average?
   --target big_move_5d  size: among the bigger movers (up OR down)?"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES, OUT_FILE as FEATURES_FILE

# Chronological split with ~5-trading-day gaps (embargo) so 5-day targets can't leak across
TRAIN_END = "2025-09-30"
VAL_START, VAL_END = "2025-10-08", "2026-03-31"
TEST_START = "2026-04-08"

# For each target: which real outcome to report in the top-vs-bottom 10% comparison
OUTCOME = {"beat_5d": "exc_5d", "big_move_5d": "abs_exc_5d"}


def split(df: pd.DataFrame):
    train = df[df["date"] <= TRAIN_END]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)]
    test = df[df["date"] >= TEST_START]
    return train, val, test


def candidates() -> dict:
    return {
        "always 'no' (baseline)": DummyClassifier(strategy="most_frequent"),
        "base rate (baseline)": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(alpha=10.0, max_iter=1000)),
        "gradient boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200, random_state=0),
    }


def evaluate(model, part: pd.DataFrame, target: str) -> dict:
    p = model.predict_proba(part[FEATURES])[:, 1]
    y = part[target]
    outcome = part[OUTCOME[target]]
    top = outcome[p >= np.quantile(p, 0.9)].mean()         # top 10% most confident
    bottom = outcome[p <= np.quantile(p, 0.1)].mean()      # bottom 10%
    return {
        "accuracy": accuracy_score(y, p >= 0.5),
        "auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "top10_%": top * 100,
        "bottom10_%": bottom * 100,
        "spread_%": (top - bottom) * 100,
    }


def main(target: str) -> None:
    df = pd.read_parquet(FEATURES_FILE).dropna(subset=[target])
    train, val, test = split(df)
    print(f"TARGET: {target}   (report column: {OUTCOME[target]})")
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:<11} {part['date'].min().date()} -> {part['date'].max().date()}  "
              f"rows {len(part):>6,}  base rate {part[target].mean():.1%}")

    rows, fitted = [], {}
    for name, model in candidates().items():
        model.fit(train[FEATURES], train[target])
        fitted[name] = model
        for part_name, part in [("validation", val), ("test", test)]:
            rows.append({"model": name, "data": part_name, **evaluate(model, part, target)})
    results = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\n" + results.round(3).to_string(index=False))

    # Choose using VALIDATION only - the test set is the final exam
    real = results[(results["data"] == "validation") & ~results["model"].str.contains("baseline")]
    best = real.sort_values("auc", ascending=False).iloc[0]["model"]
    print(f"\nChosen on validation AUC: {best}")

    scored = test.assign(p=fitted[best].predict_proba(test[FEATURES])[:, 1])
    monthly = scored.groupby(scored["date"].dt.to_period("M")).apply(
        lambda g: roc_auc_score(g[target], g["p"]))
    print(f"Test AUC by month: {[round(v, 3) for v in monthly]}")
    print(f"Months above 0.50: {(monthly > 0.5).sum()} of {len(monthly)}")

    spikes = test[test["volume_spike"]]
    sp = evaluate(fitted[best], spikes, target)
    print(f"\nTest, volume-spike rows only (n={len(spikes)}): AUC {sp['auc']:.3f}, "
          f"top-vs-bottom 10% spread {sp['spread_%']:+.2f}%")

    imp = permutation_importance(fitted[best], test[FEATURES], test[target],
                                 scoring="roc_auc", n_repeats=5, random_state=0)
    order = np.argsort(-imp.importances_mean)
    print("\nPermutation importance on test (AUC drop when the feature is shuffled):")
    for i in order[:8]:
        print(f"  {FEATURES[i]:<18} {imp.importances_mean[i]:+.4f}")

    final = candidates()[best].fit(df[FEATURES], df[target])      # production: all labelled data

    extra = {}
    if target == "big_move_5d":
        # Expected move per decile: measured OUT-OF-SAMPLE on the test months (honest numbers)
        scored["decile"] = pd.qcut(scored["p"], 10, labels=False)
        expected = scored.groupby("decile")["abs_exc_5d"].mean().mul(100).round(2).tolist()
        # Decile boundaries for the production model (ranking only - no outcomes used)
        all_p = final.predict_proba(df[FEATURES])[:, 1]
        edges = np.quantile(all_p, np.linspace(0.1, 0.9, 9)).tolist()
        extra = {"decile_edges": edges, "expected_move_pct": expected,
                 "typical_move_pct": round(test["abs_exc_5d"].mean() * 100, 2)}
        print("\nExpected 5-day move vs market by decile (test months):")
        print("  " + "  ".join(f"D{i + 1}:{m:.2f}%" for i, m in enumerate(expected)))
    model_file = Path(f"models/model_{target}.joblib")
    results_file = Path(f"reports/model_results_{target}.csv")
    model_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "name": best, "target": target,
                 "trained_until": str(df["date"].max().date()), **extra}, model_file)
    results.to_csv(results_file, index=False)
    print(f"\nSaved production model -> {model_file}  |  results -> {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a 5-day prediction model")
    parser.add_argument("--target", choices=list(OUTCOME), default="beat_5d")
    main(parser.parse_args().target)