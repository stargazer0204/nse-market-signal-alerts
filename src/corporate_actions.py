"""Back-adjust NSE prices and volumes for splits, bonuses and demergers."""
from pathlib import Path

import pandas as pd

# (symbol, ex_date, price_ratio, volume_ratio, note)
#   price_ratio  = old price / new price on the ex-date
#   volume_ratio = new shares per old share (1.0 when the share count doesn't change)
CORPORATE_ACTIONS = [
    ("DRREDDY",    "2024-10-28", 5.0,  5.0,  "1:5 split"),
    ("RELIANCE",   "2024-10-28", 2.0,  2.0,  "1:1 bonus"),
    ("SHRIRAMFIN", "2025-01-10", 5.0,  5.0,  "1:5 split"),
    ("BSE",        "2025-05-23", 3.0,  3.0,  "2:1 bonus"),
    ("BAJFINANCE", "2025-06-16", 10.0, 10.0, "1:2 split + 4:1 bonus"),
    ("NESTLEIND",  "2025-08-08", 2.0,  2.0,  "1:1 bonus"),
    ("HDFCBANK",   "2025-08-26", 2.0,  2.0,  "1:1 bonus"),
    ("TMPV",       "2025-10-14", 660.75 / 400.0, 1.0, "CV demerger: price-only (old close / discovery price)"),
    ("KOTAKBANK",  "2026-01-14", 5.0,  5.0,  "1:5 split (inferred from data - verify on NSE)"),
    ("TRENT",      "2026-06-04", 1.5,  1.5,  "1:2 bonus (inferred from data - verify on NSE)"),
    ("TECHM",      "2026-11-30", 2.0,  2.0,  "2x split/bonus (inferred from data - verify on NSE)"),
]

SUSPECT_DROP = -0.25   # a raw one-day drop below -25% is treated as a likely corporate action
IN_FILE = Path("data/processed/nifty50_daily.parquet")
OUT_FILE = Path("data/processed/nifty50_adjusted.parquet")


def find_unlisted_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that look like a split/bonus but are missing from CORPORATE_ACTIONS."""
    raw_ret = df["close"] / df["prev_close"] - 1
    suspects = df[raw_ret < SUSPECT_DROP]
    known = {(sym, pd.Timestamp(d)) for sym, d, *_ in CORPORATE_ACTIONS}
    is_unknown = [(s, d) not in known for s, d in zip(suspects["symbol"], suspects["date"])]
    return suspects[is_unknown]


def adjust_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add adjusted price/volume columns, a daily return, and an ex-date flag."""
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["price_factor"] = 1.0
    df["volume_factor"] = 1.0
    df["is_action_day"] = False

    for symbol, ex_date, price_ratio, volume_ratio, _note in CORPORATE_ACTIONS:
        ex = pd.Timestamp(ex_date)
        before = (df["symbol"] == symbol) & (df["date"] < ex)
        df.loc[before, "price_factor"] /= price_ratio     # factors multiply if a stock has 2+ events
        df.loc[before, "volume_factor"] *= volume_ratio
        df.loc[(df["symbol"] == symbol) & (df["date"] == ex), "is_action_day"] = True

    for col in ["open", "high", "low", "close"]:
        df[f"adj_{col}"] = df[col] * df["price_factor"]
    df["adj_volume"] = df["volume"] * df["volume_factor"]

    # daily return from adjusted closes (first row of each stock has no previous day -> NaN)
    df["ret"] = df.groupby("symbol")["adj_close"].pct_change()
    return df


if __name__ == "__main__":
    raw = pd.read_parquet(IN_FILE)

    unlisted = find_unlisted_actions(raw)
    if unlisted.empty:
        print("Detector: no unexplained drops below -25%. OK")
    else:
        print("WARNING - possible corporate actions missing from the table:")
        print(unlisted[["date", "symbol", "prev_close", "open", "close"]])

    adj = adjust_history(raw)
    adj.to_parquet(OUT_FILE, index=False)
    print(f"Saved {len(adj):,} rows to {OUT_FILE}\n")

    print("Largest adjusted one-day moves (should all look like real news days):")
    biggest = adj["ret"].abs().nlargest(5).index
    print(adj.loc[biggest, ["date", "symbol", "adj_close", "ret"]].to_string(index=False), "\n")

    # Proof for BAJFINANCE: average volume 20 days before vs after the 1->10 event
    s = adj[adj["symbol"] == "BAJFINANCE"].set_index("date")
    ex = pd.Timestamp("2025-06-16")
    pre, post = s[s.index < ex].tail(20), s[s.index > ex].head(20)
    print("BAJFINANCE avg volume, 20 days before vs after the event:")
    print(f"  raw:      {pre['volume'].mean():>12,.0f} -> {post['volume'].mean():>12,.0f}")
    print(f"  adjusted: {pre['adj_volume'].mean():>12,.0f} -> {post['adj_volume'].mean():>12,.0f}")