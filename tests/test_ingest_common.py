from datetime import UTC, datetime

import pytest
import requests
from fakehttp import Response, client, ok

from rfl.ingest import common


def test_client_pauses_between_requests():
    c, sleeps = client({"u": ok(b"x")})
    c.get("u")
    c.get("u")
    assert sleeps == [1.0]  # the fake clock never moves, so the whole pause is waited


def test_client_retries_with_backoff_then_succeeds():
    routes = {"u": [requests.ConnectionError("reset"), Response(503), Response(429, headers={"Retry-After": "30"}), Response(200, b"x")]}
    c, sleeps = client(routes)
    assert c.get("u") == b"x"
    assert c.requests == 4
    assert [s for s in sleeps if s != 1.0] == [2.0, 4.0, 30.0]


def test_client_gives_up_and_does_not_retry_client_errors():
    c, _ = client({"u": [Response(500)]})
    with pytest.raises(common.FetchError, match="gave up after 5"):
        c.get("u")
    c, _ = client({"u": [Response(400, b'{"error":true,"reason":"Cannot initialize WeatherVariable"}')]})
    with pytest.raises(common.FetchError, match="HTTP 400.*Cannot initialize"):
        c.get("u")
    assert c.requests == 1


def test_stamp_round_trip():
    t = datetime(2026, 12, 15, 14, 30, 12, tzinfo=UTC)
    assert common.stamp(t) == "20261215T143012Z"
    assert common.parse_stamp("20261215T143012Z") == t
