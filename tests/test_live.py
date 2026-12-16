"""The daily forecast, its scoring and the replay report, on the synthetic inputs of test_build."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_build import capacity, generation, weather

from rfl import build
from rfl.core import dataset as ds
from rfl.core import lgbm
from rfl.core.evaluate import QCOLS
from rfl.ingest import openmeteo
from rfl.live import forecast as fc
from rfl.live import models, report, score

DAY = date(2024, 4, 2)  # issue day; delivery 2024-04-03; context from 03-26 (synthetic data: 03-18 .. 04-07)


def inputs(gen=None, points=None):
    gen = generation() if gen is None else gen
    points = weather() if points is None else points
    w = openmeteo.area_weather(points[["area", "point", "time_utc", *openmeteo.VARIABLES]])
    return fc.Inputs(gen, points, capacity(), w, {"generation_last_download_utc": "x", "capacity_export": "y"})


@pytest.fixture(scope="module")
def tiny_models():
    """3-round LightGBM per technology, trained on the synthetic benchmark."""
    series, _, meta = build.build_tables(generation(), weather(), capacity())
    out = {}
    for a in ("pv", "wind"):
        features = lgbm.feature_columns(meta, a)
        sites = sorted(series.loc[series["asset_type"] == a, "site"].unique())
        rows = series[(series["asset_type"] == a) & series["target"].notna()]
        boosters, _ = lgbm.fit(rows, features, sites, rounds={q: 3 for q in QCOLS})
        out[a] = models.LightGBM(a, boosters, {"features": features, "sites": sites, "version": f"tiny-{a}", "trained_on": "synthetic"})
    return out


# ---------------------------------------------------------------- pieces


def test_issue_time_is_nine_in_berlin():
    assert fc.issue_time(date(2026, 12, 14)) == pd.Timestamp("2026-12-14 08:00", tz="UTC")
    assert fc.issue_time(date(2026, 6, 14)) == pd.Timestamp("2026-06-14 07:00", tz="UTC")


def test_published_cuts_at_the_lag():
    g = generation()
    cut = fc.published(g, pd.Timestamp("2024-04-02 07:00", tz="UTC"))
    assert cut["time_utc"].max() == pd.Timestamp("2024-04-02 06:15", tz="UTC")  # ends 06:30, + 30 min = 07:00


def test_persistence_copies_day_before_and_fills_back():
    target = np.arange(9 * 96, dtype=float)
    issue_row = 7 * 96 + 36  # 09:00 on day N (index 7)
    q = models.Persistence().predict_window(target, issue_row)
    assert q.shape == (156, 9)
    assert np.array_equal(q[ds.LEAD_STEPS:, 0], target[6 * 96 : 7 * 96])  # day N+1 = day N-1
    target[6 * 96 + 10] = np.nan
    q = models.Persistence().predict_window(target, issue_row)
    assert q[ds.LEAD_STEPS + 10, 0] == target[5 * 96 + 10]  # missing on N-1: taken from N-2


def test_models_save_and_load(tiny_models, tmp_path):
    m = tiny_models["pv"]
    models.save(m, tmp_path)
    back = models.load("pv", tmp_path)
    assert back.version == "tiny-pv" and set(back.boosters) == set(QCOLS)
    assert models.load("wind", tmp_path) is None
    with pytest.raises(FileNotFoundError):
        models.ensure_lightgbm(["wind"], None, tmp_path)


# ---------------------------------------------------------------- issue


def test_issue_with_everything_available(tiny_models):
    f, rec = fc.issue(DAY, inputs(), tiny_models, mode="replay")
    sites = {s["site"]: s for s in rec["sites"]}
    assert len(sites) == 8 and all(s["live_model"] == "lightgbm" and s["fallback_level"] == 0 for s in sites.values())
    assert f.groupby(["site", "model"]).size().eq(ds.HORIZON_STEPS).all()
    assert set(f.loc[f["model"] == "persistence", "role"]) == {"shadow"}
    first = f[f["step"] == 0]["time"].iloc[0]
    assert first == pd.Timestamp("2024-04-02 09:00") and rec["cutoff_utc"] == str(fc.issue_time(DAY))
    assert (f[QCOLS].to_numpy() >= 0).all() and (f["capacity_mw"] > 0).all()
    assert rec["inputs"]["available"] == {"generation": True, "weather": True}


def test_no_weather_falls_back_to_persistence(tiny_models):
    pts = weather()
    pts = pts[pts["time_utc"] < pd.Timestamp("2024-04-02", tz="UTC")]  # no weather for the delivery day
    f, rec = fc.issue(DAY, inputs(points=pts), tiny_models)
    assert {(s["live_model"], s["fallback_level"]) for s in rec["sites"]} == {("persistence", 1)}
    assert set(f["model"]) == {"persistence"}


def test_stale_generation_leaves_lightgbm_only(tiny_models):
    gen = generation()
    gen = gen[gen["time_utc"] < pd.Timestamp("2024-04-01 12:00", tz="UTC")]  # nothing for the last 20 hours
    f, rec = fc.issue(DAY, inputs(gen=gen), tiny_models)
    assert rec["inputs"]["available"]["generation"] is False
    assert any(c["check"] == "stale" for c in rec["checks"])
    assert set(f["model"]) == {"lightgbm"}


def test_nothing_available_is_recorded_as_no_forecast(tiny_models):
    gen = generation()
    gen = gen[gen["time_utc"] < pd.Timestamp("2024-04-01 12:00", tz="UTC")]
    pts = weather()
    pts = pts[pts["time_utc"] < pd.Timestamp("2024-04-02", tz="UTC")]
    f, rec = fc.issue(DAY, inputs(gen, pts), tiny_models)
    assert f.empty and all(s["live_model"] is None for s in rec["sites"])
    s = score.score(f, [rec], generation())
    assert set(s["status"]) == {"no forecast"} and len(s) == 8


def test_store_never_replaces_a_live_forecast(tiny_models, tmp_path):
    f, rec = fc.issue(DAY, inputs(), tiny_models)
    fc.store(f, rec, tmp_path)
    with pytest.raises(FileExistsError):
        fc.store(f, rec, tmp_path)
    fc.store(f, rec, tmp_path, overwrite=True)
    back, records = fc.load_stored(tmp_path)
    assert fc.stored(tmp_path) == [DAY] and len(back) == len(f) and records[0]["issue_day"] == "2024-04-02"


# ---------------------------------------------------------------- score and report


def test_score_perfect_and_waiting(tiny_models):
    f, rec = fc.issue(DAY, inputs(), tiny_models)
    gen = generation()
    act = score.actuals(gen).rename(columns={"mw": "actual_mw"})
    perfect = f.merge(act, on=["site", "time_utc"], how="left")
    for q in QCOLS:
        perfect[q] = perfect["actual_mw"] / perfect["capacity_mw"]
    s = score.score(perfect.drop(columns="actual_mw"), [rec], gen).set_index(["site", "model"])
    assert (s["status"] == "scored").all() and s["crps"].abs().max() < 1e-12 and (s["inside_80"] == 1.0).all()
    early = gen[gen["time_utc"] < pd.Timestamp("2024-04-03 06:00", tz="UTC")]  # delivery day mostly unpublished
    assert set(score.score(f, [rec], early)["status"]) == {"waiting for actuals"}
    summ = score.summary(score.score(f, [rec], gen))
    assert set(summ["technology"]) == {"solar", "wind_onshore"} and set(summ["model"]) == {"lightgbm", "persistence"}


def test_report_renders_every_site(tiny_models):
    f, rec = fc.issue(DAY, inputs(), tiny_models)
    s = score.score(f, [rec], generation())
    page = report.render(f, [rec], s, score.actuals(generation()), "t", "intro", [("forecast", True, "1 day")])
    assert page.startswith("<!DOCTYPE html>") and page.count("<svg") == 8 and "TenneT_wind_onshore" in page
    for blob in page.split("<script type='application/json'>")[1:]:
        data = json.loads(blob.split("</script>")[0])  # valid JSON: no NaN
        assert len(data["t"]) == 96 and len(data["s"]) == 3
    assert "Marktstammdatenregister" in page


def test_replay_days_end_on_the_last_complete_delivery_day():
    from rfl.live import replay

    inp = inputs()
    days = replay.replay_days(inp, 3)
    assert days == [date(2024, 4, 4), date(2024, 4, 5), date(2024, 4, 6)]  # last delivery day 04-07
    assert replay.replay_days(inp, 2, end=date(2024, 4, 3)) == [date(2024, 4, 2), date(2024, 4, 3)]
