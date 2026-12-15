"""SMARD client without the network: a fake session serves the responses."""

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import requests

from rfl.ingest import smard

# Monday 2024-01-01 00:00 Berlin = 2023-12-31 23:00 UTC; weeks of 672 steps until the clock change
W0 = 1704063600000
W1 = W0 + smard.WEEK_MS
W2 = W1 + smard.WEEK_MS
T0 = datetime(2024, 1, 15, 12, tzinfo=UTC)  # "now" in most tests: inside week W2


def week(start_ms, values=None, steps=672):
    values = values if values is not None else [1.0] * steps
    return json.dumps({"meta_data": {"version": 1}, "series": [[start_ms + i * smard.STEP_MS, v] for i, v in enumerate(values)]}).encode()


def index(*starts):
    return json.dumps({"timestamps": list(starts)}).encode()


class Response:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}


class FakeSession:
    """Serves queued responses per URL, in order; records every request."""

    def __init__(self, routes):
        self.routes = {url: list(r) for url, r in routes.items()}
        self.headers = {}
        self.calls = []

    def get(self, url, timeout):
        self.calls.append(url)
        item = self.routes[url].pop(0) if len(self.routes[url]) > 1 else self.routes[url][0]
        if isinstance(item, Exception):
            raise item
        return item


def client(routes, sleeps=None):
    sleeps = sleeps if sleeps is not None else []
    return smard.Client(FakeSession(routes), pause_s=1.0, sleep=sleeps.append, clock=lambda: 0.0), sleeps


def ok(content):
    return [Response(200, content)]


# ---------------------------------------------------------------- parsing


def test_urls():
    assert smard.index_url("solar", "50Hertz") == "https://www.smard.de/app/chart_data/4068/50Hertz/index_quarterhour.json"
    assert smard.week_url("wind_onshore", "TenneT", W0).endswith("/4067/TenneT/4067_TenneT_quarterhour_1704063600000.json")


def test_offshore_only_where_published():
    smard.check_series_region("wind_offshore", "TenneT")
    with pytest.raises(ValueError, match="not published"):
        smard.check_series_region("wind_offshore", "Amprion")


def test_parse_week_keeps_nulls_and_checks_steps():
    rows = smard.parse_week(week(W0, [2.5, None] + [0.0] * 670), W0)
    assert rows[:2] == [(W0, 2.5), (W0 + smard.STEP_MS, None)]
    assert len(smard.parse_week(week(W0, steps=668), W0)) == 668  # week with the spring clock change


@pytest.mark.parametrize("payload, match", [
    (b"<html>maintenance</html>", "not JSON"),
    (week(W0, steps=600), "steps"),
    (week(W0, [-1.0] + [0.0] * 671), "invalid value"),
    (week(W1), "not the week start"),
    (json.dumps({"series": [[W0 + i * 60000, 1.0] for i in range(672)]}).encode(), "15 minutes"),
])
def test_parse_week_refuses_malformed(payload, match):
    with pytest.raises(smard.SmardError, match=match):
        smard.parse_week(payload, W0)


def test_parse_index():
    assert smard.parse_index(index(W0, W1)) == [W0, W1]
    with pytest.raises(smard.SmardError):
        smard.parse_index(index(W1, W0))


# ---------------------------------------------------------------- week selection


def test_weeks_in_range():
    idx = [W0, W1, W2]
    assert smard.weeks_in_range(idx, datetime(2024, 1, 8, tzinfo=UTC), T0) == [(W1, W2), (W2, W2 + smard.WEEK_MS)]
    assert smard.weeks_in_range(idx, datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, 23, tzinfo=UTC)) == []


def test_needs_download():
    assert smard.needs_download(W1, stored=False, now=T0, refresh_days=14)
    assert not smard.needs_download(W1, stored=True, now=T0 + timedelta(days=30), refresh_days=14)
    assert smard.needs_download(W1, stored=True, now=T0, refresh_days=14)  # ended 7 days before T0
    assert smard.needs_download(W1, stored=True, now=T0 + timedelta(days=30), refresh_days=14, refresh_all=True)


# ---------------------------------------------------------------- http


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


def test_client_gives_up_and_does_not_retry_404():
    c, _ = client({"u": [Response(500)]})
    with pytest.raises(smard.SmardError, match="gave up after 5"):
        c.get("u")
    c, _ = client({"u": [Response(404)]})
    with pytest.raises(smard.SmardError, match="HTTP 404"):
        c.get("u")
    assert c.requests == 1


# ---------------------------------------------------------------- sync and store


def routes_for(series="solar", region="50Hertz", weeks=None):
    weeks = weeks or {W0: week(W0), W1: week(W1), W2: week(W2, [3.0] * 300 + [None] * 372)}
    r = {smard.index_url(series, region): ok(index(*weeks))}
    r.update({smard.week_url(series, region, w): ok(p) for w, p in weeks.items()})
    return r


def run_sync(tmp_path, routes, now, **kw):
    c, _ = client(routes)
    report = smard.sync(c, smard.RawStore(tmp_path), ["solar"], ["50Hertz"], datetime(2024, 1, 1, tzinfo=UTC),
                        now=lambda: now, **kw)
    return report, c.session.calls


def test_first_sync_downloads_every_week_and_stores_raw_bytes(tmp_path):
    routes = routes_for()
    report, calls = run_sync(tmp_path, routes, T0)
    assert len(report.downloaded) == 3 and report.skipped == 0
    week_files = sorted((tmp_path / "solar" / "50Hertz").glob("week_*.json"))
    assert [p.name for p in week_files][0] == f"week_{W0}_20240115T120000Z.json"
    assert week_files[0].read_bytes() == routes[smard.week_url("solar", "50Hertz", W0)][0].content
    assert len(list((tmp_path / "solar" / "50Hertz").glob("index_*.json"))) == 1


def test_later_sync_only_fetches_recent_weeks(tmp_path):
    run_sync(tmp_path, routes_for(), T0)
    report, calls = run_sync(tmp_path, routes_for(), T0 + timedelta(days=8))
    # On 2024-01-23: W0 ended 15.5 days before (skipped), W1 8.5 days before (refreshed), W2 just ended (refreshed)
    assert [c.rsplit("_", 1)[-1] for c in calls if "quarterhour_" in c] == [f"{W1}.json", f"{W2}.json"]
    assert report.skipped == 1
    assert len(list((tmp_path / "solar" / "50Hertz").glob(f"week_{W2}_*.json"))) == 2  # appended, not replaced


def test_malformed_week_is_not_stored(tmp_path):
    routes = routes_for(weeks={W0: week(W0), W1: b"{}"})
    with pytest.raises(smard.SmardError):
        run_sync(tmp_path, routes, T0)
    assert [w.start_ms for w in smard.RawStore(tmp_path).weeks()] == [W0]


def test_store_never_overwrites(tmp_path):
    store = smard.RawStore(tmp_path)
    store.save("solar", "50Hertz", f"week_{W0}", b"a", T0)
    with pytest.raises(FileExistsError):
        store.save("solar", "50Hertz", f"week_{W0}", b"b", T0)


# ---------------------------------------------------------------- load


def test_load_takes_latest_value_and_respects_as_of(tmp_path):
    store = smard.RawStore(tmp_path)
    first = T0
    revised = T0 + timedelta(days=2)
    store.save("solar", "50Hertz", f"week_{W2}", week(W2, [3.0] * 300 + [None] * 372), first)
    store.save("solar", "50Hertz", f"week_{W2}", week(W2, [5.0] * 400 + [None] * 272), revised)

    now = smard.load(tmp_path)
    assert len(now) == 400 and set(now["mwh"]) == {5.0}
    assert set(now["mw"]) == {20.0}  # MWh per quarter hour x 4
    assert (now["downloaded_utc"] == revised).all()
    assert now["time_utc"].iloc[0] == pd.Timestamp(W2, unit="ms", tz="UTC")

    then = smard.load(tmp_path, as_of=first + timedelta(hours=1))
    assert len(then) == 300 and set(then["mwh"]) == {3.0}


def test_load_keeps_older_value_when_later_download_has_null(tmp_path):
    store = smard.RawStore(tmp_path)
    store.save("solar", "50Hertz", f"week_{W0}", week(W0, [1.0] * 672), T0)
    store.save("solar", "50Hertz", f"week_{W0}", week(W0, [None] + [2.0] * 671), T0 + timedelta(days=1))
    df = smard.load(tmp_path)
    assert len(df) == 672 and df["mwh"].iloc[0] == 1.0 and df["mwh"].iloc[1] == 2.0


def test_load_filters_and_coverage(tmp_path):
    store = smard.RawStore(tmp_path)
    store.save("solar", "50Hertz", f"week_{W0}", week(W0, [1.0] * 10 + [None] * 5 + [1.0] * 657), T0)
    store.save("wind_onshore", "TenneT", f"week_{W0}", week(W0), T0)
    assert set(smard.load(tmp_path, series=["wind_onshore"])["region"]) == {"TenneT"}
    assert smard.load(tmp_path, regions=["Amprion"]).empty

    cov = smard.coverage(smard.load(tmp_path)).set_index(["series", "region", "year"])
    assert cov.loc[("solar", "50Hertz", 2024), "missing"] == 5
    assert cov.loc[("solar", "50Hertz", 2023), "values"] == 4  # 23:00-23:45 UTC on 2023-12-31
