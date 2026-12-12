"""Flag abnormal trading volume with a rolling z-score on log volume."""
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 20          # baseline = previous 20 trading days (~1 month)
MIN_PERIODS = 15     # need at least 15 usable days to trust the baseline
Z_THRESHOLD = 2.0    # flag when today is >= 2 "normal wobbles" above the baseline

IN_FILE = Path("data/processed/nifty50_adjusted.parquet")
OUT_FILE = Path("data/processed/nifty50_signals.parquet")


def add_volume_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Add log volume, baseline mean/std, z-score, volume ratio and a spike flag."""
    df = df[df["date"].dt.day_of_week < 5]                 # drop special weekend sessions                     # drop special weekend sessions
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    df["log_vol"] = np.log(df["adj_volume"])
    # ex-dates are left out of the baseline (their volume is mechanical, not news)
    baseline_input = df["log_vol"].where(~df["is_action_day"])
    by_symbol = baseline_input.groupby(df["symbol"])

    # shift(1) -> the baseline only uses days BEFORE today (no look-ahead)
    df["base_mean"] = by_symbol.transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).mean())
    df["base_std"] = by_symbol.transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).std())

    df["vol_z"] = (df["log_vol"] - df["base_mean"]) / df["base_std"]
    # human-friendly version: "today traded 3.1x its typical volume"
    df["vol_ratio"] = df["adj_volume"] / np.exp(df["base_mean"])
    df["volume_spike"] = (df["vol_z"] >= Z_THRESHOLD) & ~df["is_action_day"]
        # Count of trades vs its own baseline: many more trades = broad interest; few = block deal
    log_trades = np.log(df["trades"]).where(~df["is_action_day"])
    trades_base = log_trades.groupby(df["symbol"]).transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PERIODS).mean())
    df["trades_ratio"] = df["trades"] / np.exp(trades_base)
    df["spike_type"] = np.where(~df["volume_spike"], "none",
                       np.where(df["trades_ratio"] >= 2, "broad", "block-like"))
    return df


if __name__ == "__main__":
    sig = add_volume_signal(pd.read_parquet(IN_FILE))
    sig.to_parquet(OUT_FILE, index=False)

    scored = sig.dropna(subset=["vol_z"])
    spikes = sig[sig["volume_spike"]]
    print(f"Saved {len(sig):,} rows to {OUT_FILE}")
    print(f"Stock-days with a z-score: {len(scored):,}")
    print(f"Volume spikes (z >= {Z_THRESHOLD}): {len(spikes):,} "
          f"= {len(spikes) / len(scored):.1%} of stock-days")
    print(f"Average spikes per trading day (across 50 stocks): "
          f"{len(spikes) / scored['date'].nunique():.2f}\n")

    print("Top 10 biggest volume spikes ever:")
    top = spikes.nlargest(10, "vol_z")
    print(top[["date", "symbol", "adj_volume", "vol_ratio", "vol_z", "ret"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.2f}"), "\n")

    latest = sig["date"].max()
    today = spikes[spikes["date"] == latest]
    print(f"Spikes on the latest day ({latest.date()}): {len(today)}")
    if not today.empty:
        print(today[["symbol", "vol_ratio", "vol_z", "ret"]].to_string(index=False))