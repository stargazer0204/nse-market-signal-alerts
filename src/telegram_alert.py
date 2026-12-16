"""Send alerts to your Telegram chat through a bot."""
import html
import sys
from datetime import date

import requests

from src import config

API = "https://api.telegram.org/bot{token}/{method}"
MAX_LEN = 3800        # Telegram's hard limit is 4096 characters; keep a safety margin

SENTIMENT_ICON = {"positive": "🟢", "negative": "🔴", "neutral": "⚪",
                  "no relevant news": "⚫", "too little news": "⚫"}
FOOTER = ("<i>Research signal, not investment advice. Backtest: volume spikes preceded ~24% larger "
          "moves but no directional edge. Move-size model: test AUC 0.55 (8/9 months > 0.5); "
          "direction model showed no edge and is not displayed.</i>")


# ---- Low-level Telegram calls ------------------------------------------
def _call(method: str, **params) -> dict:
    """Call one Telegram Bot API method. Errors never show the URL (it contains the token)."""
    if not config.TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is empty - add it to .env")
    url = API.format(token=config.TELEGRAM_BOT_TOKEN, method=method)
    try:
        response = requests.post(url, json=params, timeout=20)
    except requests.RequestException:
        raise RuntimeError("Telegram request failed (network problem)") from None
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram error: {data.get('description')}")
    return data["result"]


def find_chat_ids() -> None:
    """Print the chat IDs of everyone who has messaged the bot."""
    updates = _call("getUpdates", allowed_updates=["message"])
    if not updates:
        print("No messages yet. Open your bot in Telegram, press Start, send 'hi', then run again.")
        return
    for update in updates:
        msg = update.get("message")
        if msg:
            chat = msg["chat"]
            print(f"chat_id = {chat['id']}   (from: {chat.get('first_name')}, said: {msg.get('text')!r})")


def send_message(text: str) -> None:
    """Send a message to YOUR chat (TELEGRAM_CHAT_ID in .env)."""
    _call("sendMessage", chat_id=config.TELEGRAM_CHAT_ID, text=text,
          parse_mode="HTML", disable_web_page_preview=True)


# ---- Formatting the daily alert -----------------------------------------
def esc(text) -> str:
    """Make outside text (headlines, reasons, links) safe inside Telegram HTML."""
    return html.escape(str(text), quote=True)


def format_stock_block(a: dict) -> str:
    """One flagged stock -> a few lines of text."""
    icon = SENTIMENT_ICON.get(a["overall_today"], "⚪")
    star = "⭐ " if a["news_spike"] else ""
    if a["overall_today"] == "unavailable":
        news_line = "News: check failed today (volume alert only)"
    else:
        news_line = (f"News: {a['news_today']:.0f} headlines today vs {a['news_prev_avg']:.1f}/day "
                     f"({a['news_ratio']:.2f}×), ~{a.get('relevant_today', 0):.0f} about the company · "
                     f"{esc(a['overall_today'].upper())} ({a['net_sentiment']:+.2f})")
    lines = [
        f"{star}{icon} <b>{esc(a['symbol'])}</b> — {esc(a['company'])}",
        f"Volume: <b>{a['vol_ratio']:.1f}×</b> normal (z {a['vol_z']:.1f}) · "
        f"{esc(a['spike_type'])}, trades {a['trades_ratio']:.1f}×",
        f"Price today: {a['ret'] * 100:+.1f}%",
    ]
    move = a.get("expected_move_pct")
    if move is not None and move == move:          # NaN != NaN, so this skips missing values
        lines.append(f"⚡ Move-size forecast: decile {a['move_decile']:.0f}/10 → expected "
                     f"~{move:.1f}% vs market over 5 days (typical {a['typical_move_pct']:.1f}%)")
    lines.append(news_line)
    if a.get("reason"):
        lines.append(f"<i>{esc(a['reason'])}</i>")
    if a.get("top_link"):
        lines.append(f'🔗 <a href="{esc(a["top_link"])}">{esc(str(a["top_headline"])[:90])}</a>')
    return "\n".join(lines)


def format_alert(day: date, alerts: list[dict], market_wide: bool = False) -> list[str]:
    """All of today's alerts -> one or more Telegram messages (each under MAX_LEN)."""
    header = f"📊 <b>NSE Signal Alerts</b> — {day:%a %d %b %Y} (after close)"
    if not alerts:
        return [f"{header}\n\nNo volume spikes among NIFTY 50 today."]

    alerts = sorted(alerts, key=lambda a: (not a["news_spike"], a["spike_type"] != "broad", -a["vol_z"]))
    n_star = sum(a["news_spike"] for a in alerts)
    current = f"{header}\n{len(alerts)} volume spike(s) · {n_star} with a news spike ⭐\n"
    if market_wide:
        current += (f"🌐 <b>Market-wide day:</b> {len(alerts)} of 50 stocks spiked together - usually "
                    "an index rebalance or a big market event, so individual signals mean less today.\n")
    messages = []
    for block in (format_stock_block(a) for a in alerts):
        if len(current) + len(block) + 2 > MAX_LEN:
            messages.append(current)
            current = ""
        current += "\n" + block + "\n"
    messages.append(current + "\n" + FOOTER)
    return messages


def send_alert(day: date, alerts: list[dict]) -> None:
    for message in format_alert(day, alerts):
        send_message(message)


# ---- Manual tests --------------------------------------------------------
DEMO_ALERTS = [   # clearly fake numbers, only for previewing the layout
    {"symbol": "RELIANCE", "company": "Reliance Industries Ltd.", "vol_ratio": 3.2, "vol_z": 2.8,
     "spike_type": "broad", "trades_ratio": 2.5, "ret": 0.014, "news_today": 46,
     "news_prev_avg": 11.0, "news_ratio": 3.9, "news_spike": True, "overall_today": "positive",
     "net_sentiment": 1.0, "reason": "Settled the KG-D6 dispute for ₹16,371 crore & removed a long legal risk.",
     "top_headline": "RIL to pay govt Rs 16,371 crore to settle KG-D6 dispute <test of escaping>",
     "top_link": "https://example.com/?a=1&b=2"},
    {"symbol": "M&M", "company": "Mahindra & Mahindra Ltd.", "vol_ratio": 2.4, "vol_z": 2.1,
     "spike_type": "block-like", "trades_ratio": 1.2, "ret": -0.003, "news_today": 1,
     "news_prev_avg": 4.0, "news_ratio": 0.4, "news_spike": False, "overall_today": "no relevant news",
     "net_sentiment": 0.0, "reason": "", "top_headline": "", "top_link": ""},
]

if __name__ == "__main__":
    if not config.TELEGRAM_CHAT_ID:
        find_chat_ids()
    elif "--demo" in sys.argv:
        for message in format_alert(date.today(), DEMO_ALERTS):
            send_message("🧪 <b>TEST - sample numbers</b>\n" + message)
        send_alert(date.today(), [])                  # also preview the "no spikes" heartbeat
        print("Demo sent: 1 alert message + 1 heartbeat. Check Telegram.")
    else:
        send_message("✅ <b>NSE Signal Alerts</b> connected.\nThis is a test message from your bot.")
        print("Sent! Check Telegram.")