"""Score one day's stocks with the trained models (used by the daily pipeline)."""
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FEATURES, add_features

MOVE_MODEL = Path("models/model_big_move_5d.joblib")        # shown in alerts
DIRECTION_MODEL = Path("models/model_beat_5d.joblib")       # shadow mode: logged, never shown
SIGNALS_FILE = Path("data/processed/nifty50_signals.parquet")


def score_day(signals: pd.DataFrame, day: date) -> pd.DataFrame:
    """One row per symbol: move-size forecast (+ expected move) and shadow direction probability."""
    feats = add_features(signals)
    rows = feats[feats["date"] == pd.Timestamp(day)].dropna(subset=FEATURES)
    out = pd.DataFrame(index=rows["symbol"].values)

    move = joblib.load(MOVE_MODEL)
    p = move["model"].predict_proba(rows[move["features"]])[:, 1]
    decile = np.searchsorted(move["decile_edges"], p)          # 0 = lowest ... 9 = highest
    out["move_prob"] = p
    out["move_decile"] = decile + 1                            # show as 1..10
    out["expected_move_pct"] = np.array(move["expected_move_pct"])[decile]
    out["typical_move_pct"] = move["typical_move_pct"]

    direction = joblib.load(DIRECTION_MODEL)
    out["beat_prob_shadow"] = direction["model"].predict_proba(rows[direction["features"]])[:, 1]
    return out


if __name__ == "__main__":
    signals = pd.read_parquet(SIGNALS_FILE)
    day = signals["date"].max().date()
    preds = score_day(signals, day)
    print(f"Model scores for {day} ({len(preds)} stocks), biggest expected movers first:")
    print(preds.sort_values("move_prob", ascending=False).head(10).round(3).to_string())