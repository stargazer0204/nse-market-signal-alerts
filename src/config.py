"""Central settings. Secrets come from .env (never hard-code keys in code)."""
import os

from dotenv import load_dotenv

load_dotenv()   # reads .env in the project root into environment variables

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"   # cheapest/fastest; confirmed available in Step 4b-i

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()