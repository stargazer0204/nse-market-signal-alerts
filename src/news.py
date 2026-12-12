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
    "ITC": '"ITC" -GST -GSTR -"input tax" -"tax credit" -"ITC Hotels" -"Trade Commission"',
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
    "TRENT": '"Trent" (Tata OR Zudio OR Westside OR shares OR stock)',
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
    response = requests.get(url, headers=HEADERS, timeout=20)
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


def news_activity(query: str, day: date) -> dict:
    """Headlines on `day` vs the average of the previous 5 weekdays (one search per day)."""
    today_news, capped = headlines_on_day(query, day)
    baseline_counts = []
    for d in previous_weekdays(day, BASELINE_WEEKDAYS):
        time.sleep(1)                                      # be polite to Google
        news, cap = headlines_on_day(query, d)
        baseline_counts.append(len(news))
        capped = capped or cap
    prev_avg = sum(baseline_counts) / len(baseline_counts)
    return {
        "news_today": len(today_news),
        "news_prev_avg": prev_avg,
        "news_ratio": (len(today_news) + 1) / (prev_avg + 1),   # +1 smoothing
        "capped": capped,
        "baseline_counts": baseline_counts,
        "headlines": today_news,                           # used by Gemini in Step 4b
    }


if __name__ == "__main__":
    companies = pd.read_csv(SYMBOLS_FILE).set_index("symbol")["company"]
    day = last_weekday(date.today())
    print(f"News day: {day} (IST)\n")

    for symbol in ["RELIANCE", "ITC", "TRENT", "NTPC"]:
        query = build_query(symbol, companies[symbol])
        act = news_activity(query, day)
        print(f"=== {symbol}  query: {query} ===")
        print(f"  today: {act['news_today']} | previous 5 weekdays: {act['baseline_counts']} "
              f"(avg {act['news_prev_avg']:.1f}) | ratio: {act['news_ratio']:.2f}"
              + ("  [CAP HIT on some day]" if act["capped"] else ""))
        for _, row in act["headlines"].head(3).iterrows():
            print(f"  - {row['published_ist']:%H:%M} IST | {row['source'][:18]:<18} | {row['title'][:80]}")
        print()
        time.sleep(1)                                   # be polite to Google