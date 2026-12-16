"""Feature table: one row per stock-day, using ONLY information known at that day's close."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import backtest

IN_FILE = Path("data/processed/nifty50_signals.parquet")
OUT_FILE = Path("data/processed/features.parquet")
TARGET = "beat_5d"          # 1 if the stock beats the 50-stock average over the next 5 days

FEATURES = [
    "vol_z", "log_vol_ratio", "log_trades_ratio",          # volume signal
    "ret", "rel_ret", "ret_5d", "ret_20d",                 # recent returns
    "volatility_20d", "range_pct", "close_in_range", "gap", "dist_20d_high",
    "market_ret", "market_spikes", "day_of_week",          # market context
]


def add_features(signals: pd.DataFrame) -> pd.DataFrame:
    """Every feature looks only backwards (rolling/shift into the past) - no look-ahead."""
    df = signals.sort_values(["symbol", "date"]).reset_index(drop=True)
    by = df.groupby("symbol")

    df["log_vol_ratio"] = np.log(df["vol_ratio"])
    df["log_trades_ratio"] = np.log(df["trades_ratio"])
    df["ret_5d"] = by["adj_close"].pct_change(5)            # past week's return
    df["ret_20d"] = by["adj_close"].pct_change(20)          # past month's return
    df["volatility_20d"] = by["ret"].transform(lambda s: s.rolling(20, min_periods=15).std())
    df["range_pct"] = (df["adj_high"] - df["adj_low"]) / df["adj_close"]
    day_range = df["adj_high"] - df["adj_low"]
    df["close_in_range"] = ((df["adj_close"] - df["adj_low"]) / day_range).where(day_range > 0, 0.5)
    df["gap"] = df["adj_open"] / by["adj_close"].shift(1) - 1
    high_20d = by["adj_close"].transform(lambda s: s.rolling(20, min_periods=15).max())
    df["dist_20d_high"] = df["adj_close"] / high_20d - 1

    df["market_ret"] = df.groupby("date")["ret"].transform("mean")
    df["rel_ret"] = df["ret"] - df["market_ret"]
    df["market_spikes"] = df.groupby("date")["volume_spike"].transform("sum")
    df["day_of_week"] = df["date"].dt.day_of_week
    return df


def build_table(signals: pd.DataFrame) -> pd.DataFrame:
    """Features + target. Rows from the last 5 days keep target = NaN (outcome not known yet)."""
    df = backtest.add_forward_returns(add_features(signals))     # the ONLY forward-looking step
    df[TARGET] = (df["exc_5d"] > 0).astype(float).where(df["exc_5d"].notna())
    # Second target: is this stock among the BIGGER movers this week (up or down)?
    df["abs_exc_5d"] = df["exc_5d"].abs()
    day_median = df.groupby("date")["abs_exc_5d"].transform("median")
    df["big_move_5d"] = (df["abs_exc_5d"] > day_median).astype(float).where(df["exc_5d"].notna())
    df = df[~df["is_action_day"]]                                 # split/bonus days are mechanical
    df = df.dropna(subset=FEATURES)                               # drop warm-up rows
    keep = ["date", "symbol", *FEATURES, "volume_spike", "spike_type",
            "exc_5d", "abs_exc_5d", TARGET, "big_move_5d"]
    return df[keep].reset_index(drop=True)


if __name__ == "__main__":
    table = build_table(pd.read_parquet(IN_FILE))
    table.to_parquet(OUT_FILE, index=False)

    labelled = table.dropna(subset=[TARGET])
    print(f"Saved {len(table):,} rows x {len(FEATURES)} features to {OUT_FILE}")
    print(f"Dates: {table['date'].min().date()} to {table['date'].max().date()}")
    print(f"Rows with a known outcome: {len(labelled):,}  |  awaiting outcome: {len(table) - len(labelled)}")
    print(f"Base rate (share that beat the market): {labelled[TARGET].mean():.1%}\n")

    print("Leakage smoke test - Spearman correlation of each feature with the 5-day excess return:")
    corr = labelled[FEATURES].corrwith(labelled["exc_5d"], method="spearman")
    for name, r in corr.sort_values(key=abs, ascending=False).items():
        flag = "   <-- SUSPICIOUS, check for leakage" if abs(r) > 0.2 else ""
        print(f"  {name:<18} {r:+.3f}{flag}")