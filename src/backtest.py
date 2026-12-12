"""Event study: what happened after volume spikes, compared with normal days?"""
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = [1, 3, 5]   # trading days held after the signal
IN_FILE = Path("data/processed/nifty50_signals.parquet")
OUT_FILE = Path("data/processed/backtest_summary.csv")


def add_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Return from NEXT day's open to the close h days later, raw and vs the market."""
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_symbol = df.groupby("symbol")
    entry = by_symbol["adj_open"].shift(-1)        # alert arrives after close -> buy next open

    for h in HORIZONS:
        exit_price = by_symbol["adj_close"].shift(-h)
        df[f"fwd_{h}d"] = exit_price / entry - 1
        # equal-weighted average of all 50 stocks over the same window = "the market"
        market = df.groupby("date")[f"fwd_{h}d"].transform("mean")
        df[f"exc_{h}d"] = df[f"fwd_{h}d"] - market
    return df


def stats(x: pd.Series) -> dict:
    """Summary numbers for one group of excess returns."""
    return {
        "n": len(x),
        "mean_exc_%": x.mean() * 100,
        "hit_rate_%": (x > 0).mean() * 100,
        "mean_abs_exc_%": x.abs().mean() * 100,
        "t_stat": x.mean() / (x.std() / np.sqrt(len(x))),
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        col = f"exc_{h}d"
        d = df.dropna(subset=[col, "vol_z"])
        spike = d[d["volume_spike"]]
        normal = d[~d["volume_spike"]]
        # +1 if the stock rose on the spike day, -1 if it fell: did the move continue?
        follow = np.sign(spike["ret"]) * spike[col]

        rows.append({"horizon": f"{h}d", "group": "spike", **stats(spike[col])})
        rows.append({"horizon": f"{h}d", "group": "no spike", **stats(normal[col])})
        rows.append({"horizon": f"{h}d", "group": "spike, follow direction", **stats(follow)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = add_forward_returns(pd.read_parquet(IN_FILE))
    summary = summarize(df)
    summary.to_csv(OUT_FILE, index=False)

    pd.set_option("display.width", 120)
    print(summary.round(2).to_string(index=False))
    print(f"\nSaved to {OUT_FILE}")