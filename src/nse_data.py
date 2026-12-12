"""Download NSE daily bhavcopy (end-of-day market summary) files."""
import io
import zipfile
from datetime import date

import pandas as pd
import requests

# NSE's daily file address. {yyyymmdd} gets replaced with the date, e.g. 20261211
BHAVCOPY_URL = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)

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


if __name__ == "__main__":
    session = make_session()
    test_day = date(2026, 12, 11)  # last Friday
    df = download_bhavcopy(test_day, session)

    if df is None:
        print(f"No file for {test_day} (holiday/weekend, or not published yet)")
    else:
        print(f"EQ stocks on {test_day}: {len(df)}")
        print(df.dtypes, "\n")
        print(df[df["symbol"].isin(["RELIANCE", "TCS", "INFY"])])