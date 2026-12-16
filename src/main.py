"""Daily pipeline: NSE data -> volume spikes -> news + Gemini -> Telegram alert -> logs."""
import argparse
import random
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src import (config, corporate_actions, evaluate, news, nse_data, predict,
                 sentiment, telegram_alert, volume_signal)

LOOKBACK_CALENDAR_DAYS = 60     # enough for the 20-day baseline (+ holidays)
CONTROL_SAMPLE = 3              # random non-spike stocks checked daily, for comparison
NEWS_MIN_COUNT = 3              # news spike needs >= 3 relevant headlines today ...
NEWS_MIN_RATIO = 2.0            # ... AND >= 2x the usual daily count
ALERTS_LOG = Path("data/alerts/alerts_log.csv")
HEADLINES_LOG = Path("data/alerts/headlines_log.csv")
HEADLINE_COLS = ["date", "group", "symbol", "news_day", "published_ist", "source",
                 "title", "relevant", "sentiment", "link"]
FIRST_LIVE_DAY = date(2026, 12, 14)   # bot went live; catch-up never fills days before this
CATCH_UP_DAYS = 7                     # look back this many calendar days for missed trading days
MARKET_WIDE_SPIKES = 8     # this many spikes in one day = likely index rebalance (set from data)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Daily NSE market-signal pipeline")
    p.add_argument("--date", type=date.fromisoformat, default=None,
                   help="process one specific trading date YYYY-MM-DD (default: catch up all missing days)")
    p.add_argument("--dry-run", action="store_true",
                   help="print messages instead of sending them, and don't write logs")
    p.add_argument("--force", action="store_true",
                   help="run even if this date is already in the log")
    return p.parse_args()


def load_signals(day: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recent NSE data up to `day` -> adjusted -> volume signals. Also returns unexplained drops."""
    nse_data.RAW_DIR.mkdir(parents=True, exist_ok=True)
    nse_data.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    session = nse_data.make_session()
    symbols = nse_data.get_nifty50_symbols(session)
    raw = nse_data.build_history(day - timedelta(days=LOOKBACK_CALENDAR_DAYS), day, symbols, session)
    unlisted = corporate_actions.find_unlisted_actions(raw)
    signals = volume_signal.add_volume_signal(corporate_actions.adjust_history(raw))
    return signals, unlisted


def already_logged(day: date) -> bool:
    if not ALERTS_LOG.exists():
        return False
    return str(day) in set(pd.read_csv(ALERTS_LOG, usecols=["date"])["date"].astype(str))


def analyse_news(symbol: str, company: str, day: date, client) -> tuple[dict, pd.DataFrame]:
    """Raw news ratio (deterministic) + Gemini judgement on today's headlines. Never crashes."""
    try:
        found, raw_counts, capped = news.collect_news(news.build_query(symbol, company), day)
        labelled, summary = sentiment.judge_headlines(symbol, company, found, day, client)
    except Exception as err:            # graceful degradation: the volume alert still goes out
        print(f"    news/sentiment failed for {symbol}: {type(err).__name__}: {err}")
        nan = float("nan")
        return ({"news_today": nan, "news_prev_avg": nan, "news_ratio": nan, "relevant_today": nan,
                 "news_spike": False, "overall_today": "unavailable", "net_sentiment": 0.0,
                 "reason": "", "top_headline": "", "top_link": "", "news_capped": False},
                pd.DataFrame())

    act = news.activity_ratio(raw_counts, day)                 # same searches -> same numbers
    relevant_today = summary["relevant_today_est"]
    top_rows = labelled[labelled["relevant"].eq(True)].sort_values("published_ist", ascending=False)
    top = top_rows.iloc[0] if not top_rows.empty else None     # newest relevant headline
    info = {
        "news_today": act["news_today"],
        "news_prev_avg": act["news_prev_avg"],
        "news_ratio": act["news_ratio"],
        "relevant_today": relevant_today,
        # busier than usual AND enough of it is genuinely about this company
        "news_spike": bool(act["news_ratio"] >= NEWS_MIN_RATIO and relevant_today >= NEWS_MIN_COUNT),
        "overall_today": summary["overall_today"],
        "net_sentiment": summary["net_sentiment"],
        "reason": summary["reason"],
        "top_headline": top["title"] if top is not None else "",
        "top_link": top["link"] if top is not None else "",
        "news_capped": capped,
    }
    return info, labelled


def append_csv(df: pd.DataFrame, path: Path) -> None:
    """Add rows to a CSV. If the columns changed, rewrite the file with old + new columns
    (old rows get blanks in new columns - nothing is lost)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        if list(old.columns) != list(df.columns):
            pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
            return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def deliver(messages: list[str], dry_run: bool) -> None:
    for message in messages:
        if dry_run:
            print("\n----- TELEGRAM (dry run) -----\n" + message)
        else:
            telegram_alert.send_message(message)

def model_fields(preds: pd.DataFrame, symbol: str) -> dict:
    """The model outputs for one stock, or blanks if scoring failed."""
    if symbol in preds.index:
        return preds.loc[symbol].to_dict()
    nan = float("nan")
    return {"move_prob": nan, "move_decile": nan, "expected_move_pct": nan,
            "typical_move_pct": nan, "beat_prob_shadow": nan}

def run(day: date, dry_run: bool, force: bool,
        preloaded: tuple | None = None, catch_up: bool = False) -> None:
    print(f"\nRun for {day}  (dry_run={dry_run}{', catch-up' if catch_up else ''})")
    if already_logged(day) and not force and not dry_run:
        print("Already logged for this date - use --force to run again.")
        return

    signals, unlisted = preloaded if preloaded is not None else load_signals(day)
    day_rows = signals[signals["date"] == pd.Timestamp(day)]
    if day_rows.empty:
        late_enough = pd.Timestamp.now(tz="Asia/Kolkata").hour >= 21
        if late_enough or day != date.today():
            deliver([f"ℹ️ <b>NSE Signal Alerts</b>: no NSE data for {day} "
                     "(market holiday, or the file isn't published yet)."], dry_run)
        else:
            print("NSE file not published yet - the 21:45 run will try again.")
        return

    messages = []
    if not unlisted.empty:          # a big unexplained drop = probably a new split/bonus
        names = ", ".join(sorted(set(unlisted["symbol"])))
        messages.append(f"⚠️ Possible new corporate action (split/bonus) for: {names}. "
                        "Add it to CORPORATE_ACTIONS before trusting their volume signals.")

    spikes = day_rows[day_rows["volume_spike"]]
    calm = sorted(day_rows.loc[~day_rows["volume_spike"] & day_rows["vol_z"].notna(), "symbol"])
    rng = random.Random(str(day))                      # same date -> same control picks
    control = rng.sample(calm, k=min(CONTROL_SAMPLE, len(calm)))
    print(f"Spikes: {list(spikes['symbol'])} | control group: {control}")

    try:
        preds = predict.score_day(signals, day)
    except Exception as err:                 # graceful degradation: alerts go out without the model
        print(f"    model scoring failed ({type(err).__name__}: {err})")
        preds = pd.DataFrame()

    companies = pd.read_csv(news.SYMBOLS_FILE).set_index("symbol")["company"]
    client = sentiment.get_client() if config.GEMINI_API_KEY else None

    to_check = ([(row, "spike") for _, row in spikes.iterrows()]
                + [(row, "control") for _, row in day_rows[day_rows["symbol"].isin(control)].iterrows()])
    records, headline_frames = [], []
    for row, group in to_check:
        symbol = row["symbol"]
        print(f"  [{group}] {symbol}: checking news...")
        info, labelled = analyse_news(symbol, companies[symbol], day, client)
        records.append({
            "date": str(day), "group": group, "symbol": symbol, "company": companies[symbol],
            "close": row["close"], "ret": row["ret"], "vol_ratio": row["vol_ratio"],
            "vol_z": row["vol_z"], "spike_type": row["spike_type"], "trades_ratio": row["trades_ratio"], "market_wide_day": len(spikes) >= MARKET_WIDE_SPIKES,
            **info,
            **model_fields(preds, symbol),
            "logged_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(timespec="seconds"),
        })
        if not labelled.empty:
            headline_frames.append(labelled.assign(date=str(day), group=group, symbol=symbol))
        time.sleep(2)                                   # stay well inside Gemini's 15/minute limit

    alerts = [r for r in records if r["group"] == "spike"]
    messages += telegram_alert.format_alert(day, alerts,
                                            market_wide=len(spikes) >= MARKET_WIDE_SPIKES)
    news_ok = sum(r["overall_today"] != "unavailable" for r in records)
    icon = "✅" if news_ok == len(records) else "⚠️"
    messages[-1] += (f"\n\n{icon} Health: NSE data ok · news checks "
                     f"{news_ok}/{len(records)} succeeded")
    if catch_up:
        messages[0] = "🔁 <b>Catch-up</b> for a missed evening run\n" + messages[0]
    deliver(messages, dry_run)

    if dry_run:
        print("\nDry run: nothing sent, nothing logged.")
        return
    append_csv(pd.DataFrame(records), ALERTS_LOG)
    if headline_frames:
        append_csv(pd.concat(headline_frames)[HEADLINE_COLS], HEADLINES_LOG)
    print(f"\nSent {len(messages)} message(s). Logged {len(records)} stock(s) to {ALERTS_LOG}.")
    try:
        added = evaluate.update_outcomes(signals)
        print(f"Forward test: scored {added} matured alert(s) -> {evaluate.OUTCOMES}")
    except Exception as err:                     # scoring is a bonus; the log must survive
        print(f"Forward-test scoring failed ({type(err).__name__}: {err}) - will retry tomorrow")

def logged_dates() -> set[str]:
    if not ALERTS_LOG.exists():
        return set()
    return set(pd.read_csv(ALERTS_LOG, usecols=["date"])["date"].astype(str))


def run_scheduled(dry_run: bool) -> None:
    """Process every trading day since go-live that is in the NSE data but not yet logged."""
    today = date.today()
    signals, unlisted = load_signals(today)                       # download once, reuse for all days
    start = max(FIRST_LIVE_DAY, today - timedelta(days=CATCH_UP_DAYS))
    trading_days = sorted({d.date() for d in signals["date"] if start <= d.date() <= today})
    done = logged_dates()
    pending = [d for d in trading_days if str(d) not in done]
    print(f"Trading days since {start}: {[str(d) for d in trading_days]}")
    print(f"Missing from the log: {[str(d) for d in pending]}")

    if not pending:
        if today in trading_days:
            print("Nothing to do - everything is logged.")
        elif pd.Timestamp.now(tz="Asia/Kolkata").hour >= 21 and today.weekday() < 5:
            deliver([f"ℹ️ <b>NSE Signal Alerts</b>: no NSE data for {today} "
                     "(market holiday, or the file isn't published yet)."], dry_run)
        else:
            print("Today's NSE file isn't published yet - a later run will pick it up.")
        return

    for day in pending:                                           # oldest first
        run(day, dry_run, force=False, preloaded=(signals, unlisted), catch_up=(day != today))


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.date:
            run(args.date, args.dry_run, args.force)              # one specific day (manual)
        else:
            run_scheduled(args.dry_run)                           # normal mode: catch up everything
    except Exception as err:
        if not args.dry_run:
            try:
                telegram_alert.send_message(
                    f"❌ <b>NSE Signal Alerts</b>: pipeline failed for {args.date or date.today()} "
                    f"({telegram_alert.esc(type(err).__name__)}). Check the GitHub Actions log.")
            except Exception:
                pass
        raise