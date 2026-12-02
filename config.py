import os
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


def _get(name, default=None, required=False):
    val = os.getenv(name, default)
    if isinstance(val, str):
        val = val.strip()
    if required and not val:
        sys.exit(f"[config] Missing required setting '{name}' in .env")
    return val


GEMINI_API_KEY = _get("GEMINI_API_KEY", required=True)
PINECONE_API_KEY = _get("PINECONE_API_KEY", required=True)

SITE_URL = (_get("SITE_URL", "") or "").strip("\"' ")
if SITE_URL and not SITE_URL.startswith(("http://", "https://")):
    SITE_URL = "https://" + SITE_URL
BUSINESS_NAME = _get("BUSINESS_NAME", "Our Business")
ASSISTANT_NAME = _get("ASSISTANT_NAME", "AI Assistant")

PINECONE_INDEX = _get("PINECONE_INDEX", "website-assistant")
PINECONE_NAMESPACE = _get("PINECONE_NAMESPACE", "demo")
PINECONE_CLOUD = _get("PINECONE_CLOUD", "aws")
PINECONE_REGION = _get("PINECONE_REGION", "us-east-1")

GEMINI_CHAT_MODEL = _get("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
GEMINI_EMBED_MODEL = _get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(_get("EMBED_DIM", "768"))

MAX_PAGES = int(_get("MAX_PAGES", "150"))
