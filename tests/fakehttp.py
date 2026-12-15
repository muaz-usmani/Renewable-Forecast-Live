"""A fake requests session for the data clients: no network in tests."""

from rfl.ingest.common import Client


class Response:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class FakeSession:
    """Serves queued responses per URL, in order (the last one repeats); records every request."""

    def __init__(self, routes):
        self.routes = {url: list(r) for url, r in routes.items()}
        self.headers = {}
        self.calls = []

    def get(self, url, timeout):
        self.calls.append(url)
        if url not in self.routes:
            raise AssertionError(f"unexpected request {url}")
        item = self.routes[url].pop(0) if len(self.routes[url]) > 1 else self.routes[url][0]
        if isinstance(item, Exception):
            raise item
        return item


def ok(content):
    return [Response(200, content)]


def client(routes, sleeps=None):
    """A Client on a FakeSession whose clock never moves; sleeps are recorded, not waited."""
    sleeps = sleeps if sleeps is not None else []
    return Client("test", pause_s=1.0, session=FakeSession(routes), sleep=sleeps.append, clock=lambda: 0.0), sleeps
