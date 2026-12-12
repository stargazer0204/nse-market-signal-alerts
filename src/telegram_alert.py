"""Send alerts to your Telegram chat through a bot."""
import requests

from src import config

API = "https://api.telegram.org/bot{token}/{method}"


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
    updates = _call("getUpdates")
    if not updates:
        print("No messages yet. Open your bot in Telegram, press Start, send 'hi', then run again.")
        return
    for update in updates:
        msg = update.get("message") or update.get("edited_message")
        if msg:
            chat = msg["chat"]
            name = chat.get("first_name") or chat.get("title")
            print(f"chat_id = {chat['id']}   (from: {name}, said: {msg.get('text')!r})")


def send_message(text: str) -> None:
    """Send a message to YOUR chat (TELEGRAM_CHAT_ID in .env)."""
    _call("sendMessage", chat_id=config.TELEGRAM_CHAT_ID, text=text,
          parse_mode="HTML", disable_web_page_preview=True)


if __name__ == "__main__":
    if not config.TELEGRAM_CHAT_ID:
        find_chat_ids()                     # first run: discover your chat ID
    else:
        send_message("✅ <b>NSE Signal Alerts</b> connected.\nThis is a test message from your bot.")
        print("Sent! Check Telegram.")