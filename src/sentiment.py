"""Gemini: judge headline relevance and sentiment for a flagged stock."""
from google import genai

from src import config


def get_client() -> genai.Client:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is empty - add it to .env (never to the code)")
    return genai.Client(api_key=config.GEMINI_API_KEY)


if __name__ == "__main__":
    client = get_client()

    print("Flash-family models your key can use:")
    for model in client.models.list():
        if "flash" in model.name:
            print("  ", model.name)

    reply = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents="Reply with exactly the word: OK",
    )
    print(f"\nTest call using {config.GEMINI_MODEL!r}: {reply.text!r}")