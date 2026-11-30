#  The copyright of this file belongs to Feedzai. The file cannot be
#  reproduced in whole or in part, stored in a retrieval system,
#  transmitted in any form, or by any means electronic, mechanical,
#  photocopying, or otherwise, without the prior permission of the owner.
#
#  © 2025 Feedzai, Strictly Confidential

"""Read LLM Gateway access tokens from the local ``zai`` CLI session store.

``zai login`` caches a short-lived (~5 min) JWT in ``~/.zai/kvstore.json``.
This module reads it from there and runs ``zai login`` when it has expired.
"""

import base64
import json
import logging
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# crewAI runs LLM calls via asyncio.to_thread, so get_token() can be entered
# from several threads. Serialise refreshes so only one 'zai login' runs.
_token_lock = threading.Lock()

# 'zai login' sometimes exits 0 without refreshing the cached token; the
# state clears after a while, so retry with growing backoff (seconds).
_LOGIN_RETRY_DELAYS = [0, 2, 5, 15, 30]

_KVSTORE = Path.home() / ".zai" / "kvstore.json"
ZAI_LOCATION = "eu-01"
_SESSION_KEY = (
    f"sessions:zai@https://id.{ZAI_LOCATION}.feedzai.cloud/auth/realms/Feedzai"
)


def _b64decode_json(data: str, urlsafe: bool = False) -> dict:
    data += "=" * (-len(data) % 4)
    decode = base64.urlsafe_b64decode if urlsafe else base64.b64decode
    return json.loads(decode(data))


def _is_expired(token: str, leeway: int) -> bool:
    """True if the JWT's ``exp`` claim is within ``leeway`` seconds."""
    exp = _b64decode_json(token.split(".")[1], urlsafe=True)["exp"]
    return time.time() >= exp - leeway


def _read_token() -> str | None:
    """Cached access token from the zai kvstore, or None if not logged in."""
    if not _KVSTORE.exists():
        return None
    entry = json.loads(_KVSTORE.read_text()).get(_SESSION_KEY)
    return _b64decode_json(entry["data"])["access_token"] if entry else None


def get_token(leeway: int = 30) -> str:
    """Return a valid gateway token, running ``zai login`` if it has expired.

    Args:
        leeway: seconds before real expiry at which a token counts as stale.
    """
    token = _read_token()
    if token and not _is_expired(token, leeway):
        return token

    with _token_lock:
        for attempt, delay in enumerate(_LOGIN_RETRY_DELAYS, start=1):
            time.sleep(delay)
            # Re-check first: another thread or a previous attempt may have
            # refreshed the token while we waited.
            token = _read_token()
            if token and not _is_expired(token, leeway):
                return token
            print(
                f"\n[zai] Token expired, running 'zai login --location {ZAI_LOCATION}'..."
            )
            subprocess.run(
                ["zai", "login", "--location", ZAI_LOCATION, "-v"],
                check=True,
                timeout=100,
                capture_output=True,
            )
            token = _read_token()
            if token and not _is_expired(token, leeway):
                return token
            logger.warning(
                f"[zai] login attempt {attempt}/{len(_LOGIN_RETRY_DELAYS)} "
                "did not yield a fresh token"
            )
    raise RuntimeError(
        "'zai login' did not produce a fresh token after "
        f"{len(_LOGIN_RETRY_DELAYS)} attempts."
    )
