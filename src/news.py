"""Collect company news headlines (Google News RSS) and measure news activity."""
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
SYMBOLS_FILE = Path("data/processed/nifty50_symbols.csv")
IST = timezone(timedelta(hours=5, minutes=30))
RSS_CAP = 100              # Google returns at most ~100 items per search
BASELINE_WEEKDAYS = 5      # compare today with the previous 5 weekdays
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research project)"}
RETRY_WAITS = [10, 30, 60]   # seconds to wait after a 429/503 "too busy" reply
SEARCH_PAUSE = 2             # seconds between searches (be polite)

# Reviewed in notebooks/02_news_checks.ipynb: ambiguous or too-strict official names
QUERY_OVERRIDES = {
    "ADANIPORTS": '"Adani Ports" OR APSEZ',
    "APOLLOHOSP": '"Apollo Hospitals"',
    "BHARTIARTL": '"Bharti Airtel" OR Airtel',
    "BSE": '"BSE Ltd" OR "BSE shares" OR "BSE share price"',
    "ETERNAL": '"Eternal Ltd" OR "Eternal shares" OR Zomato OR Blinkit',
    "HDFCLIFE": '"HDFC Life"',
    "HINDUNILVR": '"Hindustan Unilever" OR HUL',
    "INDIGO": '"IndiGo" OR "InterGlobe Aviation"',
    "ITC": '"ITC Ltd" OR "ITC shares" OR "ITC share" OR "ITC stock" OR "ITC cigarette" OR "ITC FMCG"',
    "JIOFIN": '"Jio Financial"',
    "MARUTI": '"Maruti Suzuki"',
    "MAXHEALTH": '"Max Healthcare"',
    "NTPC": 'NTPC -RRB -exam -"NTPC Green"',
    "ONGC": 'ONGC OR "Oil and Natural Gas Corporation"',
    "SBILIFE": '"SBI Life"',
    "SUNPHARMA": '"Sun Pharma" OR "Sun Pharmaceutical"',
    "TATACONSUM": '"Tata Consumer"',
    "TCS": '"Tata Consultancy Services" OR "TCS shares" OR "TCS share price"',
    "TMPV": '"Tata Motors Passenger Vehicles" OR TMPV OR "Tata Motors PV"',
    "TRENT": '"Trent Ltd" OR "Trent shares" OR "Trent share" OR "Trent stock" OR Zudio',
}

# Auto-generated price pages ("X Share Price Today - Live NSE"), not news.
# Keeps real stories like "X Share Price Gains 3% as ..."
NOISE_TITLE = re.compile(
    r"(?:share|stock) price(?: today)?(?: -| \||,| live|$)|quote (?:&|and) history|price & chart",
    re.IGNORECASE,
)

def clean_company_name(name: str) -> str:
    """'Reliance Industries Ltd.' -> 'Reliance Industries'."""
    return re.sub(r"\s+(Ltd\.?|Limited)$", "", name.strip(), flags=re.IGNORECASE)


def build_query(symbol: str, company: str) -> str:
    return QUERY_OVERRIDES.get(symbol, f'"{clean_company_name(company)}"')


def fetch_headlines(search: str) -> pd.DataFrame:
    """Raw Google News results for a search string (operators included)."""
    url = RSS_URL.format(query=quote(search))
    for wait in RETRY_WAITS + [None]:                      # None = last attempt, no more waiting
        try:
            response = requests.get(url, headers=HEADERS, timeout=20)
        except (requests.Timeout, requests.ConnectionError):
            if wait is None:
                raise                                      # out of retries: give up loudly
            print(f"    Google News not responding - waiting {wait}s, then retrying")
            time.sleep(wait)
            continue                                       # jump to the next attempt
        if response.status_code not in (429, 503) or wait is None:
            break
        retry_after = response.headers.get("Retry-After", "")
        sleep_for = int(retry_after) if retry_after.isdigit() else wait
        print(f"    Google News busy ({response.status_code}) - waiting {sleep_for}s, then retrying")
        time.sleep(sleep_for)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    rows = []
    for item in root.iter("item"):                        # every <item> = one article
        pub = item.findtext("pubDate")
        if not pub:
            continue
        title = item.findtext("title", default="")
        source = item.findtext("source", default="")
        if source and title.endswith(f" - {source}"):      # Google appends " - Source"
            title = title[: -len(f" - {source}")]
        rows.append({
            "title": title,
            "source": source,
            "published_ist": parsedate_to_datetime(pub).astimezone(IST),
            "link": item.findtext("link", default=""),
        })
    return pd.DataFrame(rows, columns=["title", "source", "published_ist", "link"])


def headlines_on_day(query: str, day: date) -> tuple[pd.DataFrame, bool]:
    """Real headlines published on `day` (IST date), and whether Google's cap was hit."""
    # after:/before: include both boundary dates (measured in notebook 02).
    # Searching D-1..D, then keeping IST date == D, works whether Google uses UTC or IST days.
    raw = fetch_headlines(f"{query} after:{day - timedelta(days=1)} before:{day}")
    if raw.empty:
        return raw, False
    capped = len(raw) >= RSS_CAP
    on_day = raw[raw["published_ist"].dt.date == day]
    real = on_day[~on_day["title"].str.contains(NOISE_TITLE)]
    return real.reset_index(drop=True), capped


def previous_weekdays(day: date, n: int) -> list[date]:
    """The n weekdays before `day` (weekends have far less business news)."""
    days, d = [], day
    while len(days) < n:
        d -= timedelta(days=1)
        if d.weekday() < 5:
            days.append(d)
    return days


def last_weekday(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def collect_news(query: str, day: date) -> tuple[pd.DataFrame, dict, bool]:
    """Headlines for `day` + previous 5 weekdays.
    Returns (all headlines tagged with news_day, raw count per day, whether a cap was hit)."""
    days = [day] + previous_weekdays(day, BASELINE_WEEKDAYS)
    frames, counts, capped = [], {}, False
    for i, d in enumerate(days):
        if i:
            time.sleep(SEARCH_PAUSE)                       # be polite to Google                                 # be polite to Google
        news, cap = headlines_on_day(query, d)
        counts[d] = len(news)
        frames.append(news.assign(news_day=d))
        capped = capped or cap
    return pd.concat(frames, ignore_index=True), counts, capped


def activity_ratio(counts: dict, day: date) -> dict:
    """Today's count vs the average of the other days, with +1 smoothing."""
    baseline = [v for d, v in counts.items() if d != day]
    prev_avg = sum(baseline) / len(baseline)
    return {
        "news_today": counts[day],
        "news_prev_avg": prev_avg,
        "news_ratio": (counts[day] + 1) / (prev_avg + 1),
    }


if __name__ == "__main__":
    companies = pd.read_csv(SYMBOLS_FILE).set_index("symbol")["company"]
    day = last_weekday(date.today())
    print(f"News day: {day} (IST)\n")

    for symbol in ["RELIANCE", "ITC", "TRENT", "NTPC"]:
        query = build_query(symbol, companies[symbol])
        news, counts, capped = collect_news(query, day)
        act = activity_ratio(counts, day)
        print(f"=== {symbol}  query: {query} ===")
        print(f"  per day (today first): {list(counts.values())} | ratio: {act['news_ratio']:.2f}"
              + ("  [CAP HIT on some day]" if capped else ""))
        print()
        time.sleep(1)