"""SMARD yearly capacity client (the cross-check), without the network."""

import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from fakehttp import client, ok

from rfl.ingest import smard_capacity as cap
from rfl.ingest.smard import SmardError

# 1 January 00:00 Europe/Berlin, in UTC ms
Y2023, Y2024, Y2025, Y2026 = 1672527600000, 1704063600000, 1735686000000, 1767222000000
T0 = datetime(2026, 12, 15, 12, tzinfo=UTC)


def year(start_ms, mw):
    return json.dumps({"meta_data": {"version": 1}, "series": [[start_ms, mw]]}).encode()


def index(*starts):
    return json.dumps({"timestamps": list(starts)}).encode()


def table(rows):
    """rows: (series, region, year, mw)."""
    out = []
    for s, r, y, mw in rows:
        start = pd.Timestamp(f"{y}-01-01", tz="Europe/Berlin").tz_convert(UTC)
        out.append((s, r, y, start, float(mw), T0))
    return pd.DataFrame(out, columns=cap.COLUMNS)


# ---------------------------------------------------------------- parsing


def test_urls():
    assert cap.index_url("solar", "TenneT") == "https://www.smard.de/app/chart_data/188/TenneT/index_year.json"
    assert cap.year_url("wind_onshore", "Amprion", Y2025).endswith("/186/Amprion/186_Amprion_year_1735686000000.json")
    assert cap.year_url("wind_offshore", "50Hertz", Y2025).startswith("https://www.smard.de/app/chart_data/4076/")


def test_year_of_checks_berlin_new_year():
    assert [cap.year_of(t) for t in (Y2023, Y2024, Y2025, Y2026)] == [2023, 2024, 2025, 2026]
    with pytest.raises(SmardError, match="not 1 January"):
        cap.year_of(Y2025 + 3600_000)


def test_parse_year():
    assert cap.parse_year(year(Y2025, 40140.0), Y2025) == 40140.0
    assert cap.parse_year(year(Y2025, None), Y2025) is None


@pytest.mark.parametrize(
    "payload, match",
    [
        (b"<html>", "not JSON"),
        (json.dumps({"series": []}).encode(), "one"),
        (json.dumps({"series": [[Y2025, 1.0], [Y2026, 2.0]]}).encode(), "one"),
        (year(Y2024, 1.0), "not the year start"),
        (year(Y2025, -5.0), "invalid"),
        (year(Y2025, "12"), "invalid"),
    ],
)
def test_parse_year_refuses_malformed(payload, match):
    with pytest.raises(SmardError, match=match):
        cap.parse_year(payload, Y2025)


# ---------------------------------------------------------------- sync and load


def routes(series, region, values):
    """values: {start_ms: mw}."""
    r = {cap.index_url(series, region): ok(index(*values))}
    r.update({cap.year_url(series, region, ms): ok(year(ms, mw)) for ms, mw in values.items()})
    return r


def test_sync_downloads_missing_and_refreshes_latest(tmp_path):
    store = cap.RawStore(tmp_path)
    c, _ = client(routes("solar", "TenneT", {Y2023: 29006, Y2024: 33673, Y2025: 40140}))
    report = cap.sync(c, store, ["solar"], ["TenneT"], start_year=2024, now=lambda: T0)
    assert len(report.downloaded) == 2  # 2023 is before start_year
    assert c.session.calls[0] == cap.index_url("solar", "TenneT")

    later = datetime(2026, 12, 16, tzinfo=UTC)
    c, _ = client(routes("solar", "TenneT", {Y2023: 29006, Y2024: 33673, Y2025: 40140, Y2026: 45000}))
    report = cap.sync(c, store, ["solar"], ["TenneT"], start_year=2024, refresh=2, now=lambda: later)
    assert [p.name.split("_")[1] for p in report.downloaded] == [str(Y2025), str(Y2026)]
    assert report.skipped == 1  # 2024 is stored and not among the latest two


def test_sync_skips_offshore_where_not_published(tmp_path):
    c, _ = client(routes("wind_offshore", "TenneT", {Y2025: 8000}))
    report = cap.sync(c, cap.RawStore(tmp_path), ["wind_offshore"], ["Amprion", "TenneT"], start_year=2025, now=lambda: T0)
    assert len(report.downloaded) == 1
    assert all("/TenneT/" in u for u in c.session.calls)


def test_malformed_year_is_not_stored(tmp_path):
    r = routes("solar", "TenneT", {Y2025: 40140})
    r[cap.year_url("solar", "TenneT", Y2025)] = ok(b"<html>")
    c, _ = client(r)
    with pytest.raises(SmardError):
        cap.sync(c, cap.RawStore(tmp_path), ["solar"], ["TenneT"], start_year=2025, now=lambda: T0)
    assert cap.RawStore(tmp_path).years() == []


def test_load_takes_latest_value_and_respects_as_of(tmp_path):
    store = cap.RawStore(tmp_path)
    t1, t2, t3 = (datetime(2025, 1, d, tzinfo=UTC) for d in (2, 3, 4))
    store.save("solar", "TenneT", f"year_{Y2025}", year(Y2025, 100.0), t1)
    store.save("solar", "TenneT", f"year_{Y2025}", year(Y2025, 110.0), t2)  # the August update
    store.save("solar", "TenneT", f"year_{Y2025}", year(Y2025, None), t3)  # a null keeps the older value
    df = cap.load(tmp_path)
    assert df[["year", "mw"]].values.tolist() == [[2025, 110.0]]
    assert cap.load(tmp_path, as_of=t1)["mw"].tolist() == [100.0]
    assert cap.load(tmp_path, as_of=datetime(2025, 1, 1, tzinfo=UTC)).empty
    assert df["start_utc"].iloc[0] == pd.Timestamp("2024-12-31 23:00", tz=UTC)


def test_summary():
    tab = table([("solar", "TenneT", 2024, 1000), ("solar", "TenneT", 2025, 1100), ("wind_onshore", "TenneT", 2025, 50)])
    s = cap.summary(tab)
    assert s.loc[("solar", "TenneT"), 2025] == 1100
    assert list(s.columns) == [2024, 2025]
