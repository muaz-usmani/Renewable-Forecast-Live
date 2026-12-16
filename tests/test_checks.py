"""Input checks on small synthetic tables: each test breaks one rule."""

import numpy as np
import pandas as pd
import pytest

from rfl import areas, checks
from rfl.ingest import openmeteo as om

START = pd.Timestamp("2025-06-01", tz="Europe/Berlin").tz_convert("UTC")
END = START + pd.Timedelta(days=2)
SERIES = ("solar",)


def capacity(mw=1000.0, days=("2025-05-30", "2025-06-05"), techs=("solar", "wind_onshore")):
    d = pd.date_range(*days, freq="D")
    return pd.DataFrame([{"day": x, "technology": t, "zone": z, "mw": mw} for t in techs for z in areas.AREAS for x in d])


def generation(series=SERIES, value=None):
    """15-min solar-like output for every area: 0 at night, up to 500 MW at noon."""
    t = pd.date_range(START, END - checks.STEP, freq=checks.STEP)
    hour = t.tz_convert("Europe/Berlin").hour + t.minute / 60
    mw = value if value is not None else np.clip(500 * np.sin((hour - 6) / 14 * np.pi), 0, None).round(1) + np.arange(len(t)) % 3 * 0.01
    return pd.concat([pd.DataFrame({"series": s, "region": r, "time_utc": t, "mw": mw}) for s in series for r in areas.AREAS],
                     ignore_index=True)


def found(issues, check, key=None):
    return [i for i in issues if i.check == check and (key is None or i.key == key)]


# ---------------------------------------------------------------- generation


def test_clean_generation_passes():
    assert checks.check_generation(generation(), capacity(), START, END, SERIES) == []


def test_schema_and_time_zone():
    g = generation().drop(columns="mw")
    assert found(checks.check_generation(g, capacity(), START, END, SERIES), "schema")
    g = generation()
    g["time_utc"] = g["time_utc"].dt.tz_localize(None)
    assert found(checks.check_generation(g, capacity(), START, END, SERIES), "schema")


def test_duplicates_grid_and_negative():
    g = generation()
    g = pd.concat([g, g.iloc[[5]]], ignore_index=True)
    g.loc[10, "mw"] = -3.0
    issues = checks.check_generation(g, capacity(), START, END, SERIES)
    assert found(issues, "duplicates")[0].severity == "error"
    assert found(issues, "negative", "solar 50Hertz")[0].count == 1
    g = generation()
    g.loc[20, "time_utc"] += pd.Timedelta(minutes=5)
    assert found(checks.check_generation(g, capacity(), START, END, SERIES), "grid")


def test_missing_steps_warning_then_error():
    g = generation()
    tennet = g.index[g["region"] == "TenneT"]
    issues = checks.check_generation(g.drop(tennet[[40]]), capacity(), START, END, SERIES)  # 1 of 192 steps
    (i,) = found(issues, "missing", "solar TenneT")
    assert i.severity == "warning" and i.count == 1 and "longest 15 min" in i.detail
    issues = checks.check_generation(g.drop(tennet[40:60]), capacity(), START, END, SERIES)
    assert found(issues, "missing", "solar TenneT")[0].severity == "error"


def test_steps_not_yet_published_are_not_missing():
    g = generation()
    g = g[g["time_utc"] < START + pd.Timedelta(hours=30)]
    assert not found(checks.check_generation(g, capacity(), START, END, SERIES), "missing")


def test_above_capacity_is_an_error():
    issues = checks.check_generation(generation(), capacity(mw=400.0), START, END, SERIES)
    assert found(issues, "above_capacity", "solar Amprion")[0].severity == "error"


def test_flat_line_only_above_two_percent():
    g = generation()
    idx = g.index[(g["region"] == "Amprion")][44:56]  # around noon: 12 identical values
    g.loc[idx, "mw"] = 300.0
    (i,) = found(checks.check_generation(g, capacity(), START, END, SERIES), "flat")
    assert i.key == "solar Amprion" and "longest 12 steps" in i.detail
    g = generation()
    idx = g.index[(g["region"] == "Amprion")][0:16]  # night: 16 identical small values
    g.loc[idx, "mw"] = 5.0
    assert not found(checks.check_generation(g, capacity(), START, END, SERIES), "flat")


def test_solar_at_night():
    g = generation()
    g.loc[g.index[g["region"] == "TenneT"][4], "mw"] = 50.0  # 01:00 Berlin, 5 % of capacity
    (i,) = found(checks.check_generation(g, capacity(), START, END, SERIES), "solar_at_night")
    assert i.key == "solar TenneT" and i.severity == "warning"


def test_freshness_for_the_live_run():
    g = generation()
    g = g[g["time_utc"] < START + pd.Timedelta(hours=20)]
    as_of = START + pd.Timedelta(hours=26)
    issues = checks.check_generation(g, capacity(), START, END, SERIES, as_of=as_of, max_age=pd.Timedelta(hours=3))
    assert found(issues, "stale", "solar 50Hertz")[0].severity == "error"
    issues = checks.check_generation(g, capacity(), START, END, SERIES, as_of=as_of, max_age=pd.Timedelta(hours=8))
    assert not found(issues, "stale")


def test_no_values_at_all():
    g = generation()
    issues = checks.check_generation(g[g["region"] != "TransnetBW"], capacity(), START, END, SERIES)
    assert found(issues, "missing", "solar TransnetBW")[0].detail == "no values in the range"


# ---------------------------------------------------------------- weather


def weather(hours=48):
    t = pd.date_range(START, periods=hours, freq="h")
    hour = t.tz_convert("Europe/Berlin").hour
    day = np.clip(600 * np.sin((hour - 6) / 14 * np.pi), 0, None).round()
    base = {v: 10.0 for v in om.VARIABLES} | {"direct_radiation": day * 0.6, "diffuse_radiation": day * 0.4, "shortwave_radiation": day,
                                              "surface_pressure": 1000.0, "cloud_cover": 50.0}
    return pd.concat([pd.DataFrame({"area": a, "point": p.name, "time_utc": t, **base, "filled": False}) for a, p in areas.all_points()],
                     ignore_index=True)


def test_clean_weather_passes():
    assert checks.check_weather(weather(), START, END) == []


def test_weather_missing_points_and_hours():
    w = weather()
    w = w[w["point"] != "kiel"]
    w.loc[w.index[(w["point"] == "ulm")][5:8], "cloud_cover"] = np.nan
    issues = checks.check_weather(w, START, END)
    assert "TenneT kiel" in found(issues, "points")[0].detail
    (i,) = found(issues, "missing", "TransnetBW ulm cloud_cover")
    assert i.count == 3 and i.severity == "error"


def test_weather_before_the_archive_start_is_not_missing():
    w = weather()
    w["time_utc"] -= START - pd.Timestamp("2024-02-16", tz="UTC")
    w["wind_speed_120m"] = np.nan
    w.loc[w["time_utc"] >= pd.Timestamp("2024-02-17 12:00", tz="UTC"), "wind_speed_120m"] = 10.0
    start = pd.Timestamp("2024-02-16", tz="UTC")
    assert not found(checks.check_weather(w, start, start + pd.Timedelta(days=2)), "missing")


def test_weather_ranges_and_consistency():
    w = weather()
    i_ulm = w.index[w["point"] == "ulm"]
    w.loc[i_ulm[3], "cloud_cover"] = 140.0
    w.loc[i_ulm[30], "direct_radiation"] += 50.0
    w.loc[i_ulm[0], ["shortwave_radiation", "direct_radiation"]] = 80.0  # 00:00 UTC: night
    issues = checks.check_weather(w, START, END)
    assert found(issues, "range", "TransnetBW ulm cloud_cover")[0].severity == "error"
    assert found(issues, "radiation_sum", "TransnetBW ulm")
    assert found(issues, "radiation_at_night", "TransnetBW ulm")


def test_filled_hours_are_reported():
    w = weather()
    w.loc[:9, "filled"] = True
    (i,) = found(checks.check_weather(w, START, END), "filled")
    assert i.count == 10 and i.severity == "warning"


# ---------------------------------------------------------------- capacity and inventory


def test_capacity_days_values_and_jumps():
    c = capacity()
    assert checks.check_capacity(c, START, END) == []
    issues = checks.check_capacity(capacity(days=("2025-06-02", "2025-06-05")), START, END)
    assert found(issues, "missing", "solar 50Hertz")[0].severity == "error"
    c.loc[(c["zone"] == "TenneT") & (c["technology"] == "solar") & (c["day"] == "2025-06-02"), "mw"] = 1100.0
    (i,) = found(checks.check_capacity(c, START, END), "jump")
    assert i.key == "solar TenneT" and "10.0%" in i.detail


def test_inventory_rows_per_input_area_and_year():
    inv = checks.inventory(generation(), weather(), capacity(), START, END, SERIES)
    gen = inv[inv["input"] == "generation solar"].set_index("area")
    assert set(gen.index) == set(areas.AREAS) and (gen["missing"] == 0).all() and (gen["year"] == 2025).all()
    assert gen.loc["TenneT", "present"] == 192
    w = inv[inv["input"] == "weather"].set_index("area")
    assert w.loc["TenneT", "present"] == 48 * 20 and "20 points" in w.loc["TenneT", "extra"]


def test_table_and_errors():
    issues = [checks.Issue("weather", "range", "k", "error", 1, "d"), checks.Issue("weather", "filled", "k", "warning", 2, "d")]
    assert checks.errors(issues) == issues[:1]
    assert list(checks.table(issues)["severity"]) == ["error", "warning"]
    assert checks.table([]).empty


@pytest.mark.parametrize("s, expected", [("2025-06-01", "2025-05-31 22:00"), ("2025-01-01", "2024-12-31 23:00")])
def test_days_are_berlin_days(s, expected):
    assert checks._day(s) == pd.Timestamp(expected, tz="UTC")
