"""The benchmark build on synthetic inputs: two weeks around the March 2024 clock change."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from rfl import areas, build
from rfl.core import dataset as ds
from rfl.ingest import openmeteo as om

GEN_FROM, GEN_TO = pd.Timestamp("2024-03-17 23:00", tz="UTC"), pd.Timestamp("2024-04-07 22:00", tz="UTC")  # Berlin 03-18 .. 04-07 23:45
WEATHER_FROM = pd.Timestamp("2024-03-19 12:00", tz="UTC")
CAP_MW = {"solar": 1000.0, "wind_onshore": 2000.0}


def generation(mw=100.0):
    t = pd.date_range(GEN_FROM, GEN_TO, freq="15min", inclusive="left")
    rows = [pd.DataFrame({"series": s, "region": r, "time_utc": t, "mw": mw + np.arange(len(t)) % 4,
                          "downloaded_utc": pd.Timestamp("2024-04-08", tz="UTC")})
            for s in build.SERIES for r in areas.AREAS]
    return pd.concat(rows, ignore_index=True)


def weather(hours=None):
    t = hours if hours is not None else pd.date_range(WEATHER_FROM, pd.Timestamp("2024-04-09", tz="UTC"), freq="h", inclusive="left")
    hour = t.hour
    sw = np.clip(500 * np.sin((hour - 5) / 14 * np.pi), 0, None).round()
    base = {v: 10.0 for v in om.VARIABLES} | {"shortwave_radiation": sw, "direct_radiation": sw * 0.5, "diffuse_radiation": sw * 0.5,
                                              "surface_pressure": 1000.0, "cloud_cover": 50.0, "wind_direction_10m": 90.0}
    rows = [pd.DataFrame({"area": a, "point": p.name, "time_utc": t, **base, "filled": False}) for a, p in areas.all_points()]
    return pd.concat(rows, ignore_index=True)


def capacity():
    days = pd.date_range("2024-03-01", "2024-04-15", freq="D")
    return pd.DataFrame([{"day": d, "technology": s, "zone": z, "mw": CAP_MW[s]} for s in build.SERIES for z in areas.AREAS for d in days])


@pytest.fixture(scope="module")
def built():
    return build.build_tables(generation(), weather(), capacity())


# ---------------------------------------------------------------- the whole build


def test_range_sites_and_steps(built):
    series, forecasts, meta = built
    assert meta["range"] == {"first_day": {"solar": "2024-03-20", "wind_onshore": "2024-03-20"}, "last_day": "2024-04-07"}
    assert sorted(series["site"].unique()) == sorted(f"{a}_{s}" for s in build.SERIES for a in areas.AREAS)
    assert (series.groupby(["site", "date"]).size() == 96).all()
    assert series.loc[series["site"] == "TenneT_solar", "date"].nunique() == 19


def test_target_divided_by_that_days_capacity(built):
    series, _, _ = built
    s = series[series["site"] == "Amprion_wind_onshore"]
    assert np.allclose(s["target"], s["target_kw"] / 2_000_000.0)
    assert s["target"].between(0.05, 0.052).all()
    assert (s["installed_capacity_kw"] == 2_000_000.0).all()


def test_weather_columns_complete_and_in_metadata(built):
    series, _, meta = built
    cols = list(meta["weather_columns"])
    assert "wind_direction_10m_sin" in cols and "wind_direction_10m" not in cols and "shortwave_radiation_spread" in cols
    assert meta["weather_columns"]["shortwave_radiation"]["available_for"] == ["pv"]
    assert not series[cols].isna().any().any()
    assert np.allclose(series["wind_direction_10m_sin"], 1.0) and np.allclose(series["wind_direction_10m_cos"], 0.0, atol=1e-12)


def test_dst_day_is_96_steps_and_not_scored(built):
    series, forecasts, _ = built
    day = series[(series["site"] == "TenneT_solar") & (series["date"] == date(2024, 3, 31))]
    assert len(day) == 96 and day["is_dst_changeover_day"].all()
    assert not forecasts.loc[forecasts["delivery_date"] == date(2024, 3, 31), "scored"].any()


def test_forecasts_and_metadata(built):
    series, forecasts, meta = built
    assert (series["time"].iloc[forecasts["issue_row"]].dt.hour == 9).all()
    assert forecasts["scored"].any()
    assert set(meta["counts"]) == set(series["site"].unique())
    assert meta["credits"] and meta["inputs"]["weather_point_hours_filled"] == 0
    # warnings only; the synthetic radiation follows the UTC hour, not the sun
    assert {c["check"] for c in meta["checks"]} <= {"flat", "solar_at_night", "radiation_at_night"}
    site = next(s for s in meta["sites"] if s["site"] == "TenneT_solar")
    assert site["installed_capacity_mw"] == {"first": 1000.0, "last": 1000.0} and site["weather_points"] == 20


def test_rfb_code_reads_the_files(built, tmp_path):
    series, forecasts, meta = built
    series.to_parquet(tmp_path / "series.parquet", index=False)
    forecasts.to_parquet(tmp_path / "forecasts.parquet", index=False)
    (tmp_path / "metadata.json").write_text(json.dumps(meta, default=str), encoding="utf-8")
    s, f, m = ds.load_benchmark(tmp_path)
    assert m["weather_columns"] == meta["weather_columns"]
    row = f[f["scored"]].iloc[0]
    w = ds.get_window(s, row)
    assert len(w.context) == ds.CONTEXT_STEPS and len(w.delivery) == ds.STEPS_PER_DAY


def test_end_and_checks_stop_the_build():
    with pytest.raises(build.BuildError, match="after the last complete day"):
        build.build_tables(generation(), weather(), capacity(), end=date(2024, 4, 8))
    gen = generation()
    gen.loc[100, "mw"] = -5.0  # 2024-03-19: before the first built day, so not checked
    build.build_tables(gen, weather(), capacity())
    inside = (gen["region"] == "TenneT") & (gen["series"] == "solar") & (gen["time_utc"] == pd.Timestamp("2024-03-25 12:00", tz="UTC"))
    gen.loc[inside, "mw"] = -5.0
    with pytest.raises(build.BuildError, match="negative"):
        build.build_tables(gen, weather(), capacity())
    series, _, meta = build.build_tables(generation(), weather(), capacity(), end=date(2024, 4, 1))
    assert meta["range"]["last_day"] == "2024-04-01" and series["date"].max() == date(2024, 4, 1)


# ---------------------------------------------------------------- pieces


def test_radiation_is_placed_at_the_middle_of_its_hour():
    t = pd.date_range("2024-06-01 10:00", periods=4, freq="h", tz="UTC")
    hourly = pd.DataFrame({"time_utc": t, **{c: 0.0 for c in om.VARIABLES}, "shortwave_radiation_spread": 0.0, "wind_speed_120m_spread": 0.0})
    hourly["shortwave_radiation"] = [100.0, 100.0, 200.0, 200.0]  # means over 09-10, 10-11, 11-12, 12-13
    hourly["temperature_2m"] = [10.0, 10.0, 20.0, 20.0]  # at 10, 11, 12, 13
    out = build.weather_15min(hourly, pd.DatetimeIndex([pd.Timestamp("2024-06-01 11:00", tz="UTC")]))
    assert out["shortwave_radiation"].iloc[0] == pytest.approx(100 + 100 * 37.5 / 60)  # between 10:30 and 11:30
    assert out["temperature_2m"].iloc[0] == pytest.approx(10 + 10 * 7.5 / 60)  # between 11:00 and 12:00


def test_interpolation_never_crosses_a_gap():
    stamps = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 04:00"], tz="UTC")
    at = pd.DatetimeIndex(["2024-01-01 00:30", "2024-01-01 02:00", "2024-01-01 05:00"], tz="UTC")
    out = build._interp(stamps, np.array([0.0, 2.0, 8.0]), at)
    assert out[0] == 1.0 and np.isnan(out[1]) and np.isnan(out[2])
    out = build._interp(stamps, np.array([0.0, np.nan, 8.0]), at)
    assert np.isnan(out[0])


def test_wall_clock_october_averaged_march_interpolated():
    oct_utc = pd.date_range(build._berlin(date(2024, 10, 27)), build._berlin(date(2024, 10, 28)), freq="15min", inclusive="left")
    assert len(oct_utc) == 100
    df = pd.DataFrame({"x": np.arange(100, dtype=float)}, index=oct_utc)
    out = build.to_wall_clock(df, date(2024, 10, 27), date(2024, 10, 27))
    assert len(out) == 96
    assert out.loc[pd.Timestamp("2024-10-27 02:00"), "x"] == (8 + 12) / 2  # the two 02:00 steps
    mar_utc = pd.date_range(build._berlin(date(2024, 3, 31)), build._berlin(date(2024, 4, 1)), freq="15min", inclusive="left")
    assert len(mar_utc) == 92
    df = pd.DataFrame({"x": np.arange(92, dtype=float)}, index=mar_utc)
    out = build.to_wall_clock(df, date(2024, 3, 31), date(2024, 3, 31))
    assert len(out) == 96 and not out["x"].isna().any()
    assert out.loc[pd.Timestamp("2024-03-31 02:00"), "x"] == pytest.approx(7 + 1 / 5)  # between 01:45 (7) and 03:00 (8)


def test_first_and_last_day():
    assert build.first_weather_day(weather(), "solar") == date(2024, 3, 20)
    w = weather()
    w.loc[w["time_utc"] < pd.Timestamp("2024-03-25 05:00", tz="UTC"), "wind_speed_120m"] = np.nan
    assert build.first_weather_day(w, "wind_onshore") == date(2024, 3, 26)
    assert build.first_weather_day(w, "solar") == date(2024, 3, 20)
    gen = generation()
    assert build.last_complete_day(gen, build.SERIES) == date(2024, 4, 7)
    gen = gen[~((gen["region"] == "TenneT") & (gen["time_utc"] >= pd.Timestamp("2024-04-07 20:00", tz="UTC")))]
    assert build.last_complete_day(gen, build.SERIES) == date(2024, 4, 6)
