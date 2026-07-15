"""Production guardrails: API key auth and per-client rate limiting.

Auth is OFF by default (so local dev keeps working with zero setup) and
turns ON automatically as soon as API_KEY is set in the environment —
which you should always do before deploying anywhere public.
"""
import os

from fastapi import Header, HTTPException
from slowapi import Limiter
from slowapi.util import get_remote_address

API_KEY = os.getenv("API_KEY")  # unset in dev, set in production
RATE_LIMIT = os.getenv("RATE_LIMIT", "20/minute")

limiter = Limiter(key_func=get_remote_address)


def require_api_key(x_api_key: str | None = Header(default=None)):
    """FastAPI dependency: enforces X-API-Key header when API_KEY is configured.

    If API_KEY isn't set (or is blank) in the environment, this is a no-op —
    lets local development run without any auth friction. Note: an empty
    string ("API_KEY=" with nothing after it) is treated the same as unset,
    since that's what a blank .env value becomes once Docker loads it —
    it's NOT None, so checking only `is None` would leave auth stuck on
    with an unguessable empty-string key.
    """
    if not API_KEY:
        return  # auth disabled (dev mode, or blank API_KEY)
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
