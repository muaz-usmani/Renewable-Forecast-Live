"""Open-Meteo client without the network: a fake session serves the responses."""

import json
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest
from fakehttp import client, ok

from rfl import areas
from rfl.ingest import openmeteo as om

P1 = areas.Point("a", 52.5, 13.4)
P2 = areas.Point("b", 51.0, 12.0)
NOW = datetime(2024, 3, 10, 6, tzinfo=UTC)


def payload(start, end, value=1.0, overrides=None, offset=om.OFFSET, **top):
    """A Previous Runs response for start..end (days, inclusive) with every variable set to `value`."""
    n = 24 * ((end - start).days + 1)
    t0 = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp())
    hourly = {"time": [t0 + 3600 * i for i in range(n)]}
    for v in om.VARIABLES:
        hourly[f"{v}_{offset}"] = (overrides or {}).get(v, [value] * n)
    return json.dumps({"utc_offset_seconds": 0, "hourly": hourly, **top}).encode()


# ---------------------------------------------------------------- requests


def test_request_url():
    q = parse_qs(urlsplit(om.request_url(P1, date(2024, 2, 1), date(2024, 2, 29))).query)
    assert q["models"] == ["icon_eu"] and q["timezone"] == ["GMT"] and q["timeformat"] == ["unixtime"]
    assert q["start_date"] == ["2024-02-01"] and q["end_date"] == ["2024-02-29"]
    assert q["hourly"][0].split(",")[0] == "shortwave_radiation_previous_day2"
    assert len(q["hourly"][0].split(",")) == len(om.VARIABLES)


def test_weight_follows_open_meteo_counting():
    assert om.weight(date(2024, 1, 1), date(2024, 1, 14), 15) == pytest.approx(1.5)  # their example
    assert om.weight(date(2024, 1, 1), date(2024, 1, 28), 15) == pytest.approx(3.0)
    assert om.weight(date(2024, 1, 1), date(2024, 1, 1), 5) == 1.0
    assert om.weight(date(2024, 1, 1), date(2024, 1, 31)) == pytest.approx(31 / 14 * 1.3)


def test_months_cut_to_range():
    assert om.months(date(2024, 1, 20), date(2024, 3, 5)) == [
        (date(2024, 1, 20), date(2024, 1, 31)), (date(2024, 2, 1), date(2024, 2, 29)), (date(2024, 3, 1), date(2024, 3, 5))]
    assert om.months(date(2025, 12, 31), date(2026, 1, 1)) == [(date(2025, 12, 31), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 1, 1))]


# ---------------------------------------------------------------- parsing


def test_parse():
    d0 = date(2024, 2, 1)
    df = om.parse(payload(d0, d0, overrides={"cloud_cover": [None] * 24}), d0, d0)
    assert list(df.columns) == ["time_utc", *om.VARIABLES]
    assert len(df) == 24 and df["time_utc"].iloc[0] == pd.Timestamp("2024-02-01", tz="UTC")
    assert df["cloud_cover"].isna().all() and (df["temperature_2m"] == 1.0).all()


@pytest.mark.parametrize("body, match", [
    (b"<html>", "not JSON"),
    (json.dumps({"error": True, "reason": "Parameter 'start_date' is out of range"}).encode(), "out of range"),
    (payload(date(2024, 2, 2), date(2024, 2, 2)), "every hour"),
    (payload(date(2024, 2, 1), date(2024, 2, 1), utc_offset_seconds=3600), "not UTC"),
    (payload(date(2024, 2, 1), date(2024, 2, 1), overrides={"wind_speed_80m": [1.0] * 23}), "wind_speed_80m"),
    (payload(date(2024, 2, 1), date(2024, 2, 1), overrides={"cloud_cover": ["x"] * 24}), "non-numeric"),
])
def test_parse_refuses_malformed(body, match):
    with pytest.raises(om.OpenMeteoError, match=match):
        om.parse(body, date(2024, 2, 1), date(2024, 2, 1))


# ---------------------------------------------------------------- budget


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_budget_waits_for_minute_window():
    clock = Clock(1000.0)
    b = om.Budget({60: 10.0, 86400: 100.0}, now=clock, sleep=clock.sleep)
    b.acquire(6)
    clock.t += 10
    b.acquire(4)  # exactly at the limit: no wait
    assert clock.t == 1010.0
    b.acquire(3)  # waits until the first call (t=1000) leaves the window
    assert clock.t == pytest.approx(1060.0)


def test_budget_stops_at_daily_limit_and_restores_history():
    clock = Clock(100_000.0)
    history = [(clock.t - 3600, 95.0), (clock.t - 90_000, 50.0)]  # the second is older than a day
    b = om.Budget({60: 1000.0, 86400: 100.0}, history=history, now=clock, sleep=clock.sleep)
    b.acquire(5)
    with pytest.raises(om.BudgetExhausted):
        b.acquire(1)


# ---------------------------------------------------------------- store and sync


def test_is_final():
    chunk = (date(2024, 2, 1), date(2024, 2, 29))
    f = lambda start, end, dl: om.StoredFile("x", "a", start, end, dl, None)  # noqa: E731
    assert not om.is_final(chunk, [f(date(2024, 2, 1), date(2024, 2, 29), datetime(2024, 3, 2, tzinfo=UTC))])
    assert om.is_final(chunk, [f(date(2024, 2, 1), date(2024, 2, 29), datetime(2024, 3, 3, tzinfo=UTC))])
    assert not om.is_final(chunk, [f(date(2024, 2, 1), date(2024, 2, 10), datetime(2024, 5, 1, tzinfo=UTC))])


def routes(points, chunks):
    return {om.request_url(p, s, e): ok(payload(s, e)) for p in points for s, e in chunks}


def run_sync(tmp_path, chunks, now, points=(P1, P2), budget=None):
    c, _ = client(routes(points, chunks))
    store = om.RawStore(tmp_path)
    report = om.sync(c, store, [("50Hertz", p) for p in points], chunks[0][0], chunks[-1][1], budget=budget, now=lambda: now)
    return report, c.session.calls, store


FEB, MAR = (date(2024, 2, 1), date(2024, 2, 29)), (date(2024, 3, 1), date(2024, 3, 12))


def test_sync_downloads_and_logs_every_request(tmp_path):
    report, calls, store = run_sync(tmp_path, [FEB, MAR], NOW)
    assert len(report.downloaded) == 4 and report.skipped == 0
    assert report.calls == pytest.approx(2 * (om.weight(*FEB) + om.weight(*MAR)))
    log = [json.loads(line) for line in store.log_path.read_text().splitlines()]
    assert len(log) == 4 and log[0]["file"].startswith("icon_eu/50Hertz/a/2024-02-01_2024-02-29_")
    # the log restores the budget's history in a new run
    weights = sorted(w for _, w in store.history(NOW - timedelta(hours=1)))
    assert weights == pytest.approx(sorted([om.weight(*FEB)] * 2 + [om.weight(*MAR)] * 2), abs=1e-3)


def test_sync_never_asks_beyond_two_days_ahead(tmp_path):
    c, _ = client({om.request_url(P1, date(2024, 3, 1), date(2024, 3, 12)): ok(payload(date(2024, 3, 1), date(2024, 3, 12)))})
    om.sync(c, om.RawStore(tmp_path), [("50Hertz", P1)], date(2024, 3, 1), date(2024, 3, 31), now=lambda: NOW)
    assert c.session.calls == [om.request_url(P1, date(2024, 3, 1), date(2024, 3, 12))]


def test_sync_skips_month_with_final_copy(tmp_path):
    run_sync(tmp_path, [FEB], datetime(2024, 3, 3, 12, tzinfo=UTC))  # Feb copy taken 3 days after its end: final
    report, calls, _ = run_sync(tmp_path, [FEB, (date(2024, 3, 1), date(2024, 3, 5))], datetime(2024, 3, 4, 12, tzinfo=UTC))
    assert report.skipped == 2
    assert all("start_date=2024-03-01" in c for c in calls)


def test_sync_stops_at_daily_budget(tmp_path):
    b = om.Budget({60: 1e9, 86400: om.weight(*FEB) * 1.5}, now=lambda: NOW.timestamp())
    report, calls, store = run_sync(tmp_path, [FEB], NOW, budget=b)
    assert len(report.downloaded) == 1 and report.stopped and "daily budget" in report.stopped
    assert len(store.files()) == 1


def test_malformed_response_is_not_stored(tmp_path):
    c, _ = client({om.request_url(P1, *FEB): ok(b'{"error": true, "reason": "boom"}')})
    with pytest.raises(om.OpenMeteoError, match="boom"):
        om.sync(c, om.RawStore(tmp_path), [("50Hertz", P1)], *FEB, now=lambda: NOW)
    assert om.RawStore(tmp_path).files() == []


# ---------------------------------------------------------------- load and areas


def test_load_point_takes_latest_non_missing_value_per_variable(tmp_path):
    store = om.RawStore(tmp_path)
    d = date(2024, 3, 1)
    first, second = NOW, NOW + timedelta(days=1)
    store.save("50Hertz", "a", d, d, payload(d, d, 1.0), first)
    store.save("50Hertz", "a", d, d, payload(d, d, 2.0, overrides={"cloud_cover": [None] * 24}), second)
    df = om.load_point(store, "50Hertz", "a")
    assert (df["temperature_2m"] == 2.0).all() and (df["cloud_cover"] == 1.0).all()
    then = om.load_point(store, "50Hertz", "a", as_of=first + timedelta(hours=1))
    assert (then["temperature_2m"] == 1.0).all()


# ---------------------------------------------------------------- the previous_day3 fallback


def test_fallback_url_and_store_are_separate(tmp_path):
    q = parse_qs(urlsplit(om.request_url(P1, date(2026, 4, 7), date(2026, 4, 11), offset=om.FALLBACK)).query)
    assert q["hourly"][0].split(",")[0] == "shortwave_radiation_previous_day3"
    main, fb = om.RawStore(tmp_path), om.RawStore(tmp_path, om.FALLBACK)
    d = date(2026, 4, 7)
    main.save("50Hertz", "a", d, d, payload(d, d), NOW)
    fb.save("50Hertz", "a", d, d, payload(d, d, offset=om.FALLBACK), NOW)
    assert fb.dir("50Hertz", "a") == tmp_path / "icon_eu_previous_day3" / "50Hertz" / "a"
    assert len(main.files()) == 1 and len(fb.files()) == 1 and main.log_path == fb.log_path


def hours_frame(n, gaps=None, lead=0, point="a"):
    """One point's hourly values; gaps: {variable: [hour index, ...]} set to NaN; the first `lead` hours empty."""
    t = pd.date_range("2026-04-06", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"area": "50Hertz", "point": point, "time_utc": t, **{v: 1.0 for v in om.VARIABLES}})
    for v, idx in (gaps or {}).items():
        df.loc[idx, v] = np.nan
    df.loc[: lead - 1, "wind_speed_120m"] = np.nan
    return df


def test_missing_days_only_between_first_and_last_value():
    df = hours_frame(24 * 7, gaps={"cloud_cover": [30, 31], "direct_radiation": [100]}, lead=20)
    assert om.missing_days(df) == {("50Hertz", "a"): [date(2026, 4, 7), date(2026, 4, 10)]}
    assert om.missing_days(hours_frame(48, lead=20)) == {}


def test_day_ranges_join_and_cut_at_month_end():
    days = [date(2026, 4, 7), date(2026, 4, 8), date(2026, 4, 10), date(2026, 4, 30), date(2026, 5, 1)]
    assert om.day_ranges(days) == [(date(2026, 4, 7), date(2026, 4, 8)), (date(2026, 4, 10), date(2026, 4, 10)),
                                   (date(2026, 4, 30), date(2026, 4, 30)), (date(2026, 5, 1), date(2026, 5, 1))]


def test_fill_downloads_the_fallback_for_missing_days(tmp_path):
    a, b = date(2026, 4, 7), date(2026, 4, 8)
    p = next(pt for area, pt in areas.all_points() if area == "50Hertz")
    url = om.request_url(p, a, b, offset=om.FALLBACK)
    c, _ = client({url: ok(payload(a, b, offset=om.FALLBACK))})
    store = om.RawStore(tmp_path, om.FALLBACK)
    report = om.fill(c, store, {("50Hertz", p.name): [a, b]}, now=lambda: NOW.replace(year=2026, month=5))
    assert len(report.downloaded) == 1 and report.downloaded[0].parent == store.dir("50Hertz", p.name)
    assert c.session.calls == [url]
    report = om.fill(c, store, {("50Hertz", p.name): [a, b]}, now=lambda: NOW.replace(year=2026, month=5))
    assert report.skipped == 1 and not report.downloaded  # final copy stored


def test_load_point_takes_a_whole_hour_from_the_fallback(tmp_path):
    main, fb = om.RawStore(tmp_path), om.RawStore(tmp_path, om.FALLBACK)
    d = date(2026, 4, 7)
    gap = [None] * 24
    gap[0:13] = [5.0] * 13  # main lacks shortwave and diffuse from 13:00
    main.save("50Hertz", "a", d, d, payload(d, d, 1.0, overrides={"shortwave_radiation": gap, "diffuse_radiation": gap}), NOW)
    incomplete = [3.0] * 23 + [None]  # the fallback lacks direct radiation at 23:00
    fb.save("50Hertz", "a", d, d, payload(d, d, 3.0, offset=om.FALLBACK, overrides={"direct_radiation": incomplete}), NOW)
    df = om.load_point(main, "50Hertz", "a", fallback=fb).set_index(pd.RangeIndex(24))
    assert not df.loc[:12, "filled"].any() and (df.loc[:12, "direct_radiation"] == 1.0).all()
    assert df.loc[13:22, "filled"].all() and (df.loc[13:22, list(om.VARIABLES)] == 3.0).all().all()  # whole hour, one run
    assert not df.loc[23, "filled"] and np.isnan(df.loc[23, "shortwave_radiation"])  # fallback incomplete: left as it was
    assert not om.load_point(main, "50Hertz", "a")["filled"].any()


def test_area_weather_mean_spread_and_circular_direction():
    t = pd.Timestamp("2024-03-01 12:00", tz="UTC")
    rows = [dict.fromkeys(om.VARIABLES, 0.0) | {"area": "50Hertz", "point": p, "time_utc": t} for p in "ab"]
    rows[0] |= {"shortwave_radiation": 100.0, "wind_direction_120m": 350.0, "wind_speed_120m": 4.0}
    rows[1] |= {"shortwave_radiation": 300.0, "wind_direction_120m": 10.0, "wind_speed_120m": 8.0}
    out = om.area_weather(pd.DataFrame(rows)).iloc[0]
    assert out["shortwave_radiation"] == 200.0 and out["shortwave_radiation_spread"] == 100.0
    assert out["wind_direction_120m"] == pytest.approx(0.0, abs=1e-9) or out["wind_direction_120m"] == pytest.approx(360.0)
    assert out["wind_speed_120m_spread"] == 2.0 and out["n_points"] == 2


def test_coverage_counts_missing_hours():
    t = pd.date_range("2024-03-01", periods=4, freq="h", tz="UTC")
    df = pd.DataFrame({"area": "TenneT", "point": "a", "time_utc": t, **{v: 1.0 for v in om.VARIABLES}})
    df.loc[2, "cloud_cover"] = np.nan
    cov = om.coverage(df).set_index("variable")
    assert cov.loc["cloud_cover", "missing_hours"] == 1 and cov.loc["temperature_2m", "missing_hours"] == 0


def test_areas_are_spread_over_germany():
    names = [p.name for _, p in areas.all_points()]
    assert len(names) == len(set(names))
    for area, pts in areas.AREAS.items():
        assert len(pts) >= 10, area
        assert all(47.2 < p.lat < 55.1 and 5.8 < p.lon < 15.1 for p in pts), area
    lat, lon = areas.centre("TransnetBW")
    assert 48 < lat < 49 and 8.5 < lon < 9.5
