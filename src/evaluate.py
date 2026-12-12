"""Forward test: fill in what actually happened after each logged alert."""
from pathlib import Path

import pandas as pd

from src import backtest

ALERTS_LOG = Path("data/alerts/alerts_log.csv")
OUTCOMES = Path("data/alerts/outcomes.csv")
SIGNALS_FILE = Path("data/processed/nifty50_signals.parquet")
OUTCOME_COLS = [f"{kind}_{h}d" for kind in ("fwd", "exc") for h in backtest.HORIZONS]


def compute_outcomes(keys: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """For each (date, symbol), the same forward returns the backtest uses.
    Only rows whose full 5-day window has already happened are returned."""
    fwd = backtest.add_forward_returns(signals)[["date", "symbol", *OUTCOME_COLS]]
    keys = keys.assign(date=pd.to_datetime(keys["date"]).astype(fwd["date"].dtype))
    scored = keys.merge(fwd, on=["date", "symbol"], how="inner")
    return scored.dropna(subset=OUTCOME_COLS).reset_index(drop=True)


def update_outcomes(signals: pd.DataFrame, log_path: Path = ALERTS_LOG,
                    out_path: Path = OUTCOMES) -> int:
    """Score every logged alert that has matured; keep earlier scores untouched.
    Returns how many new alerts were scored."""
    if not log_path.exists():
        return 0
    keys = pd.read_csv(log_path, usecols=["date", "symbol"]).drop_duplicates()
    new = compute_outcomes(keys, signals)
    if out_path.exists():
        old = pd.read_csv(out_path, parse_dates=["date"])
        old["date"] = old["date"].astype(new["date"].dtype)
    else:
        old = new.iloc[0:0]                                # empty table, same columns
    combined = (pd.concat([old, new])
                  .drop_duplicates(["date", "symbol"], keep="first")   # first score wins
                  .sort_values(["date", "symbol"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    return len(combined) - len(old)


if __name__ == "__main__":
    signals = pd.read_parquet(SIGNALS_FILE)

    # 1) The real log: which alerts have a complete 5-day outcome yet?
    if ALERTS_LOG.exists():
        keys = pd.read_csv(ALERTS_LOG, usecols=["date", "symbol"]).drop_duplicates()
        ready = compute_outcomes(keys, signals)
        print(f"Logged alerts: {len(keys)} | with a complete 5-day outcome: {len(ready)}")

    # 2) Demo on real past spikes (printed only, NOT saved) to check the logic works
    mask = signals["volume_spike"] & signals["date"].between("2026-11-25", "2026-12-03")
    demo = compute_outcomes(signals.loc[mask, ["date", "symbol"]], signals)
    print(f"\nDemo - {len(demo)} past spikes scored (not saved):")
    print(demo[["date", "symbol", "exc_1d", "exc_3d", "exc_5d"]].head(8)
          .to_string(index=False, float_format=lambda x: f"{x:+.2%}"))