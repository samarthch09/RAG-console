"""POST to a rate-limited embedding API, retrying the answers worth waiting for.

Free tiers answer 429 when a per-minute limit is hit (worth a short wait) and also
when a daily or monthly quota is spent (Google says so with a delay of hours).
Short waits are retried with backoff; long ones fail at once with a clear message."""
from __future__ import annotations

from collections.abc import Callable

import httpx

RETRYABLE = {429, 500, 502, 503, 504}
MAX_WAIT = 90.0


class EmbeddingAPIError(RuntimeError):
    pass


def post_json(client: httpx.Client, url: str, body: dict, headers: dict, *, provider: str,
              max_retries: int, sleep: Callable[[float], None],
              error: type[EmbeddingAPIError] = EmbeddingAPIError) -> dict:
    delay = 2.0
    for attempt in range(max_retries + 1):
        res = client.post(url, json=body, headers=headers)
        if res.status_code == 200:
            return res.json()
        if res.status_code not in RETRYABLE or attempt == max_retries:
            # Keys travel in headers, so the error text cannot contain them.
            raise error(f"{provider} embeddings failed: HTTP {res.status_code} {res.text[:300]}")
        wait = retry_after(res) or delay
        if wait > MAX_WAIT:
            raise error(f"{provider} quota used up; it resets in about {wait / 3600:.1f} h")
        sleep(wait)
        delay = min(delay * 2, 60.0)
    raise AssertionError("unreachable")


def retry_after(res: httpx.Response) -> float | None:
    """Seconds to wait, from Retry-After or Google's RetryInfo detail ("67816s")."""
    value = res.headers.get("retry-after")
    if not value:
        try:
            error = res.json().get("error", {})
            details = error.get("details", []) if isinstance(error, dict) else []
        except ValueError:
            details = []
        value = next((d["retryDelay"] for d in details if isinstance(d, dict) and "retryDelay" in d), None)
    try:
        return float(str(value).removesuffix("s")) if value else None
    except ValueError:
        return None
