"""Shared by the data clients: HTTP GET with a pause and retries, and download timestamps."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime

import requests

log = logging.getLogger(__name__)

TIMEOUT_S = 60
RETRIES = 5
BACKOFF_S = 2.0  # doubles after each failed attempt
RETRY_STATUS = {429, 500, 502, 503, 504}
STAMP = "%Y%m%dT%H%M%SZ"  # download time in file names, UTC


class FetchError(RuntimeError):
    """A request that failed for good."""


class Client:
    """GET with a minimum pause between requests and retries with exponential backoff.

    Retries timeouts, connection errors and HTTP 429/5xx; honours Retry-After (seconds).
    Any other status fails at once, with the start of the response body in the message.
    """

    def __init__(
        self,
        user_agent: str,
        pause_s: float = 1.0,
        session: requests.Session | None = None,
        retries: int = RETRIES,
        backoff_s: float = BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", user_agent)
        self.pause_s, self.retries, self.backoff_s = pause_s, retries, backoff_s
        self.sleep, self.clock = sleep, clock
        self._last: float | None = None
        self.requests = 0

    def _wait(self) -> None:
        if self._last is not None:
            left = self.pause_s - (self.clock() - self._last)
            if left > 0:
                self.sleep(left)
        self._last = self.clock()

    def get(self, url: str) -> bytes:
        delay = self.backoff_s
        for attempt in range(1, self.retries + 1):
            self._wait()
            self.requests += 1
            try:
                r = self.session.get(url, timeout=TIMEOUT_S)
            except (requests.ConnectionError, requests.Timeout) as e:
                problem = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code not in RETRY_STATUS:
                    raise FetchError(f"GET {url}: HTTP {r.status_code}: {r.content[:300]!r}")
                problem = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            if attempt == self.retries:
                raise FetchError(f"GET {url}: {problem}, gave up after {attempt} attempts")
            log.warning("GET %s: %s; retry %d/%d in %.0f s", url, problem, attempt, self.retries - 1, delay)
            self.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")


def stamp(t: datetime) -> str:
    return t.astimezone(UTC).strftime(STAMP)


def parse_stamp(s: str) -> datetime:
    return datetime.strptime(s, STAMP).replace(tzinfo=UTC)
