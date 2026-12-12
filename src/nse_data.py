"""Download NSE daily bhavcopy (end-of-day market summary) files."""
import io
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

# NSE's daily file address. {yyyymmdd} gets replaced with the date, e.g. 20261211
BHAVCOPY_URL = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)
NIFTY50_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"
UDIFF_START = date(2024, 7, 8)      # first day of NSE's current file format
RAW_DIR = Path("data/raw")          # one cached file per trading day
PROCESSED_DIR = Path("data/processed")
# Old ticker -> current ticker (verified: new prev_close == old last close)
SYMBOL_ALIASES = {
    "ZOMATO": "ETERNAL",     # renamed Apr 2025
    "TATAMOTORS": "TMPV",    # renamed Oct 2025 (after demerger)
}

# Introduce ourselves like a normal browser (NSE often blocks unknown scripts)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

# NSE's column name -> our simpler name
KEEP_COLUMNS = {
    "TradDt": "date",
    "TckrSymb": "symbol",
    "SctySrs": "series",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "PrvsClsgPric": "prev_close",
    "TtlTradgVol": "volume",
    "TtlTrfVal": "turnover",
    "TtlNbOfTxsExctd": "trades",
}


def make_session() -> requests.Session:
    """Create a session and visit NSE's homepage once to collect cookies."""
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.nseindia.com", timeout=10)
    except requests.RequestException:
        pass  # archives often work even without the homepage cookies
    return session


def download_bhavcopy(day: date, session: requests.Session) -> pd.DataFrame | None:
    """Return one day's EQ-series data, or None if NSE has no file (holiday/weekend)."""
    url = BHAVCOPY_URL.format(yyyymmdd=day.strftime("%Y%m%d"))
    response = session.get(url, timeout=20)

    if response.status_code == 404:
        return None                    # no trading that day
    response.raise_for_status()        # any other error (e.g. 403 blocked) stops here loudly

    # Open the zip in memory and read the single CSV inside it
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        with zf.open(zf.namelist()[0]) as f:
            raw = pd.read_csv(f)

    # Fail with a helpful message if NSE renamed any column
    missing = set(KEEP_COLUMNS) - set(raw.columns)
    if missing:
        raise KeyError(f"Missing columns {missing}. Actual columns: {list(raw.columns)}")

    df = raw[list(KEEP_COLUMNS)].rename(columns=KEEP_COLUMNS)
    df = df[df["series"] == "EQ"].copy()
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)
def get_nifty50_symbols(session: requests.Session) -> list[str]:
    """Download today's NIFTY 50 list; save symbol + company name (needed for news search)."""
    response = session.get(NIFTY50_URL, timeout=20)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    df.columns = df.columns.str.strip()
    out = pd.DataFrame({
        "symbol": df["Symbol"].str.strip(),
        "company": df["Company Name"].str.strip(),
    }).sort_values("symbol")
    out.to_csv(PROCESSED_DIR / "nifty50_symbols.csv", index=False)
    return out["symbol"].tolist()


def get_day(day: date, session: requests.Session) -> pd.DataFrame | None:
    """Like download_bhavcopy, but uses a disk cache (including 'no file' markers)."""
    cache_file = RAW_DIR / f"{day:%Y-%m-%d}.parquet"
    no_file_marker = RAW_DIR / f"{day:%Y-%m-%d}.none"
    if cache_file.exists():
        return pd.read_parquet(cache_file)
    if no_file_marker.exists():
        return None                               # already checked: no trading that day

    for attempt in range(1, 4):                   # try up to 3 times
        try:
            df = download_bhavcopy(day, session)
            break
        except requests.RequestException as err:
            wait = 5 * attempt
            print(f"  {day}: {err} -> retry {attempt}/3 in {wait}s")
            time.sleep(wait)
    else:
        raise RuntimeError(f"Could not download {day} after 3 attempts")

    time.sleep(0.5)                               # be polite to NSE's servers
    if df is not None:
        df.to_parquet(cache_file, index=False)
    elif day < date.today():                      # today's file may just not be out yet
        no_file_marker.touch()                    # create an empty marker file
    return df

def build_history(start: date, end: date, symbols: list[str],
                  session: requests.Session) -> pd.DataFrame:
    """Collect every trading day from start to end, keeping only the given symbols."""
    frames = []
    trading_days = 0
    day = start
    while day <= end:
        df = get_day(day, session)                # weekends included: special sessions exist
        if df is not None:
            df["symbol"] = df["symbol"].replace(SYMBOL_ALIASES)
            frames.append(df[df["symbol"].isin(symbols)])
            trading_days += 1
            if day.weekday() >= 5:
                print(f"  weekend session found: {day} ({day:%A})")
            if trading_days % 100 == 0:
                print(f"  ...{trading_days} trading days done (up to {day})")
        day += timedelta(days=1)

    history = pd.concat(frames, ignore_index=True)
    return history.sort_values(["symbol", "date"]).reset_index(drop=True)

if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    session = make_session()
    symbols = get_nifty50_symbols(session)
    print(f"NIFTY 50 symbols: {len(symbols)} -> {symbols[:5]} ...")

    history = build_history(UDIFF_START, date.today(), symbols, session)

    out_file = PROCESSED_DIR / "nifty50_daily.parquet"
    history.to_parquet(out_file, index=False)
    print(f"\nSaved {len(history):,} rows to {out_file}")
    print(f"Dates: {history['date'].min().date()} to {history['date'].max().date()} "
          f"({history['date'].nunique()} trading days)")
    print(f"Symbols found: {history['symbol'].nunique()}")
    print("\nRows per symbol:")
    print(history.groupby("symbol").size().describe())