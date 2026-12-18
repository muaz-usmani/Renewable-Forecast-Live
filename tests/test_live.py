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
def tiny_lgbm():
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


@pytest.fixture(scope="module")
def tiny_models(tiny_lgbm):
    """The default configuration: LightGBM live, persistence as the fallback."""
    return models.ModelSet({a: [m, models.Persistence()] for a, m in tiny_lgbm.items()})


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


def test_models_save_and_load(tiny_lgbm, tmp_path):
    m = tiny_lgbm["pv"]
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
    assert page.startswith("<!DOCTYPE html>") and page.count("id=\"chart\"") == 1 and report.PLOTLY_JS in page
    data = json.loads(page.split('<script type="application/json" id="chart-data">')[1].split("</script>")[0])  # valid JSON: no NaN
    assert len(data["sites"]) == 8 and "TenneT_wind_onshore" in data["sites"]
    site = data["sites"]["TenneT_wind_onshore"]
    names = [tr["name"] for tr in site["traces"]]
    assert len(site["x"]) == 96 and all(len(tr["y"]) == 96 for tr in site["traces"])
    assert names == ["10–90 % band", "10–90 % band", "Issued: LightGBM", "Persistence", "Actual"]
    assert [tr["visible"] for tr in site["traces"]] == [True, True, True, "legendonly", True]  # other models start hidden
    assert site["blocks"] == [{"mode": "live", "x0": "2024-04-03 00:00", "x1": "2024-04-04 00:00", "mid": "2024-04-03 12:00"}]
    assert site["days"][0]["issued"] == "lightgbm" and set(site["days"][0]["crps"]) == {"lightgbm", "persistence"}
    assert "Days issued live" in page and "issued by" in page
    assert "Marktstammdatenregister" in page


def test_replay_days_end_on_the_last_complete_delivery_day():
    from rfl.live import replay

    inp = inputs()
    days = replay.replay_days(inp, 3)
    assert days == [date(2024, 4, 4), date(2024, 4, 5), date(2024, 4, 6)]  # last delivery day 04-07
    assert replay.replay_days(inp, 2, end=date(2024, 4, 3)) == [date(2024, 4, 2), date(2024, 4, 3)]


# ---------------------------------------------------------------- model interface (docs/plan.md 6.4)


class FakeChronos:
    """Stands in for the Chronos-2 adapter: records the batch, answers with known quantiles."""

    device = "cpu"

    def __init__(self, fail=False):
        self.batches, self.fail = [], fail

    def predict(self, batch):
        if self.fail:
            raise RuntimeError("out of memory")
        self.batches.append(batch)
        q = np.linspace(0.9, -0.1, 9)  # reversed, one negative: the model output is sorted and clipped
        return np.broadcast_to(q, (len(batch), ds.HORIZON_STEPS, 9)).copy()


def window(asset_type="pv", points=None):
    inp = inputs(points=points)
    cut = fc.published(inp.gen, fc.issue_time(DAY))
    return {w.asset_type: w for w in fc.windows(fc.window_series(inp, cut, DAY), DAY)}[asset_type]


def test_window_is_the_standard_input():
    w = window("wind")
    assert w.sites() == sorted(s for s in w.rows["site"].unique()) and len(w.sites()) == 4
    g, i = w.site(w.sites()[0])
    assert g["time"].iloc[i] == pd.Timestamp("2024-04-02 09:00") and i >= ds.CONTEXT_STEPS
    assert len(w.horizon(w.sites()[0])) == ds.HORIZON_STEPS
    assert g["target"].iloc[i:].isna().all()  # nothing after the cut-off reaches a model
    assert "wind_speed_120m" in w.weather_columns and "shortwave_radiation" not in w.weather_columns


def test_every_model_answers_the_same_way(tiny_lgbm):
    w = window("pv")
    for m in (tiny_lgbm["pv"], models.Persistence(), models.Chronos2("pv", FakeChronos())):
        out = m.predict(w)
        assert set(out) == set(w.sites()), m.name
        assert all(models.valid(q) for q in out.values()), m.name


def test_chronos2_gets_the_backtest_inputs():
    from rfl.core.zeroshot.batch import covariate_columns

    fake = FakeChronos()
    w = window("wind")
    out = models.Chronos2("wind", fake).predict(w)
    b = fake.batches[0]
    meta = {"weather_columns": build.weather_columns()}
    assert b.covariate_names == covariate_columns(meta, "wind")  # the same covariates as the backtest
    assert b.target.shape == (4, ds.CONTEXT_STEPS) and b.covariates.shape == (4, len(b.covariate_names), ds.CONTEXT_STEPS + ds.HORIZON_STEPS)
    g, i = w.site(w.sites()[0])
    assert np.allclose(b.target[0], g["target"].to_numpy()[i - ds.CONTEXT_STEPS : i], equal_nan=True)
    q = out[w.sites()[0]]
    assert (np.diff(q, axis=1) >= 0).all() and q.min() == 0.0  # sorted, clipped


def test_chronos2_leaves_out_sites_without_weather():
    pts = weather()
    pts = pts[pts["time_utc"] < pd.Timestamp("2024-04-02", tz="UTC")]
    assert models.Chronos2("pv", FakeChronos()).predict(window("pv", points=pts)) == {}


def test_live_model_from_the_order_and_fallback_on_error(tiny_lgbm):
    ok = models.ModelSet({a: [models.Chronos2(a, FakeChronos()), m, models.Persistence()] for a, m in tiny_lgbm.items()})
    f, rec = fc.issue(DAY, inputs(), ok)
    assert {(s["live_model"], s["fallback_level"]) for s in rec["sites"]} == {("chronos2", 0)}
    assert set(f.loc[f["role"] == "live", "model"]) == {"chronos2"} and set(f["model"]) == {"chronos2", "lightgbm", "persistence"}
    assert [m["name"] for m in rec["models"]["pv"]] == ["chronos2", "lightgbm", "persistence"]
    assert rec["models"]["pv"][0]["role"] == "live" and rec["models"]["pv"][0]["checkpoint"] == "amazon/chronos-2"
    broken = models.ModelSet({a: [models.Chronos2(a, FakeChronos(fail=True)), m, models.Persistence()] for a, m in tiny_lgbm.items()})
    f, rec = fc.issue(DAY, inputs(), broken)
    assert {(s["live_model"], s["fallback_level"]) for s in rec["sites"]} == {("lightgbm", 1)}
    assert {e["model"] for e in rec["model_errors"]} == {"chronos2"} and "out of memory" in rec["model_errors"][0]["error"]


def test_build_loads_the_configured_models_and_records_failures(tiny_lgbm, tmp_path, monkeypatch):
    from rfl import config

    for m in tiny_lgbm.values():
        models.save(m, tmp_path)
    live = config.parse_live({"pv": "chronos2", "wind": "lightgbm", "baselines": ["lightgbm", "persistence"]}, {})

    def no_torch(*args, **kwargs):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(models, "load_chronos2", no_torch)
    built = models.build(live, ["pv", "wind"], root=tmp_path)
    assert [m.name for m in built.models["pv"]] == ["lightgbm", "persistence"]  # chronos2 skipped, recorded
    assert [m.name for m in built.models["wind"]] == ["lightgbm", "persistence"]
    assert built.failed == [{"asset_type": "pv", "model": "chronos2", "error": "ImportError: No module named 'torch'"}]
    monkeypatch.setattr(models, "load_chronos2", lambda spec, a, device, cache: models.Chronos2(a, FakeChronos(), name=spec.name))
    built = models.build(live, ["pv"], root=tmp_path)
    assert [m.name for m in built.models["pv"]] == ["chronos2", "lightgbm", "persistence"] and not built.failed


def test_issue_records_each_models_time_and_replay_sums_it(tiny_models):
    from rfl.live import replay

    _, rec = fc.issue(DAY, inputs(), tiny_models)
    assert set(rec["model_seconds"]) == {"pv", "wind"} and set(rec["model_seconds"]["pv"]) == {"lightgbm", "persistence"}
    t = replay.timing([rec, rec], 3.0)
    assert t["days"] == 2 and t["per_day"]["lightgbm pv"]["total"] == round(2 * rec["model_seconds"]["pv"]["lightgbm"], 1)


def test_replay_live_override():
    from rfl.live import replay

    live = replay.live_settings("chronos2")
    assert live.models == {"pv": "chronos2", "wind": "chronos2"} and [m.name for m in live.order("pv")][0] == "chronos2"
    assert replay.live_settings(None).models["pv"] == "lightgbm"
    with pytest.raises(SystemExit, match="not a configured model"):
        replay.live_settings("chronos3")


def test_adapter_addresses():
    assert models.parse_hf("data/finetune/models/chronos2_pv_refit.pt") is None
    assert models.parse_hf("hf://u/repo/solar.pt") == ("u/repo", "solar.pt", None)
    assert models.parse_hf("hf://u/repo/sub/wind.pt@abc123") == ("u/repo", "sub/wind.pt", "abc123")
    for bad in ("hf://u/repo", "hf://u//x.pt"):
        with pytest.raises(ValueError, match="expected hf://"):
            models.parse_hf(bad)


def test_hub_adapter_is_downloaded(tmp_path, monkeypatch):
    import sys
    import types

    calls = []
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda repo, filename, revision=None: calls.append((repo, filename, revision)) or str(tmp_path / filename)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert models.resolve_adapter("hf://u/repo/solar.pt@abc") == tmp_path / "solar.pt"
    assert calls == [("u/repo", "solar.pt", "abc")]
    assert models.resolve_adapter("local.pt") == models.Path("local.pt") and len(calls) == 1


def test_project_adapters_are_pinned_hub_files():
    from rfl import config

    live = config.parse((config.ROOT / "config.toml").read_text(encoding="utf-8")).live
    for a, ref in live.specs["chronos2_ft"].adapters.items():
        repo, filename, revision = models.parse_hf(ref)
        assert revision and len(revision) == 40, f"{a}: pin the adapter to a Hub commit"


# ---------------------------------------------------------------- the daily job


def test_capacity_is_held_at_its_last_value():
    from rfl.ingest import capacity as cap_mod

    t = pd.DataFrame({"day": pd.to_datetime(["2026-12-16", "2026-12-17"] * 2), "technology": ["solar"] * 2 + ["wind_onshore"] * 2,
                      "zone": "TenneT", "mw": [10.0, 11.0, 20.0, 21.0]})
    out = cap_mod.extend(t, date(2026, 12, 20))
    last = out[out["day"] == pd.Timestamp("2026-12-20")].set_index("technology")["mw"]
    assert last.to_dict() == {"solar": 11.0, "wind_onshore": 21.0} and len(out) == 10
    assert len(cap_mod.extend(t, date(2026, 12, 1))) == 4  # nothing to add


def test_daily_run_forecasts_once_scores_and_publishes(tiny_lgbm, tmp_path, monkeypatch):
    from rfl.live import daily

    store = tmp_path / "live"
    for m in tiny_lgbm.values():
        models.save(m, store / "models")
    monkeypatch.setattr(daily, "load_capacity", lambda store, day: (capacity(), "test", 0))
    monkeypatch.setattr(daily.live_forecast, "load_inputs", lambda cap, export: inputs())
    first = daily.run(store, DAY, offline=True)
    assert [n for n, ok, _ in first.steps if not ok] == []
    assert fc.stored(store) == [DAY] and (store / "index.html").exists()
    scores = pd.read_parquet(store / "scores.parquet")
    assert set(scores["issue_day"]) == {DAY.isoformat()} and (scores["status"] == "scored").all()
    second = daily.run(store, DAY, offline=True)
    assert "already stored" in dict((n, d) for n, _, d in second.steps)["forecast"]
    runs = [json.loads(x) for x in (store / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 2 and [s["name"] for s in runs[0]["steps"]][:2] == ["plan", "download"]
    assert len(pd.read_parquet(store / "scores.parquet")) == len(scores)  # scored again, not twice


def test_daily_fails_when_no_forecast_is_stored(tmp_path, monkeypatch):
    from rfl.live import daily

    def broken(store, day):
        raise FileNotFoundError("capacity/capacity_daily.parquet")

    monkeypatch.setattr(daily, "load_capacity", broken)
    assert daily.main(["--store", str(tmp_path / "live"), "--day", DAY.isoformat(), "--offline"]) == 1
    steps = json.loads((tmp_path / "live" / "runs.jsonl").read_text())["steps"]
    assert {s["name"]: s["ok"] for s in steps} == {"plan": True, "download": True, "inputs": False, "forecast": False, "score": False,
                                                   "report": True}


def test_daily_backfill_weather_and_actuals_are_kept_apart(tiny_lgbm, tmp_path, monkeypatch):
    from rfl.live import daily

    store = tmp_path / "live"
    for m in tiny_lgbm.values():
        models.save(m, store / "models")
    monkeypatch.setattr(daily, "load_capacity", lambda store, day: (capacity(), "test", 0))
    monkeypatch.setattr(daily.live_forecast, "load_inputs", lambda cap, export: inputs())
    r = daily.run(store, DAY, offline=True, backfill=2)
    assert [n for n, ok, _ in r.steps if not ok] == []
    assert fc.stored(store) == [DAY]  # forecasts/ holds the live day only
    assert fc.stored(store / "backfill") == [date(2024, 3, 31), date(2024, 4, 1)]
    _, recs = fc.load_stored(store / "backfill")
    assert {x["mode"] for x in recs} == {"backfill"} and "not a live forecast" in recs[0]["note"]
    weather_days = sorted(p.stem for p in (store / "weather").glob("*.parquet"))
    assert {"2024-03-24", "2024-04-02", "2024-04-03"} <= set(weather_days)  # every complete day caught up, D+1 too
    w = pd.read_parquet(store / "weather" / "2024-04-02.parquet")
    assert set(w["area"]) == {"50Hertz", "Amprion", "TenneT", "TransnetBW"} and "points_filled" in w and (w["day"] == "2024-04-02").all()
    assert len(w) == 4 * 24 and w["time_utc"].min() == pd.Timestamp("2024-04-01 22:00", tz="UTC")  # midnight Berlin (CEST)
    act = pd.read_parquet(store / "actuals" / "2024-04-01.parquet")
    assert len(act) == 8 * 96 and act["share"].between(0, 1.5).all() and {"mw", "capacity_mw", "downloaded_utc"} <= set(act)
    s = pd.read_parquet(store / "scores.parquet")
    assert set(s["mode"]) == {"live", "backfill"} and set(s.loc[s["mode"] == "backfill", "issue_day"]) == {"2024-03-31", "2024-04-01"}
    assert set(score.summary(s)["mode"]) == {"live", "backfill"}
    page = (store / "index.html").read_text()
    assert page.count("<td>backfill (made later)</td>") == 2
    chart = json.loads(page.split('<script type="application/json" id="chart-data">')[1].split("</script>")[0])
    blocks = next(iter(chart["sites"].values()))["blocks"]
    assert [b["mode"] for b in blocks] == ["backfill", "live"]  # 04-01 and 04-02 shaded, 04-03 live
    assert blocks[0]["x0"] == "2024-04-01 00:00" and blocks[0]["x1"] == "2024-04-03 00:00"
    assert "last 1 live day." in page  # the live day is scored here, so the tiles use live days only
    again = daily.run(store, DAY, offline=True, backfill=2)
    steps = dict((n, d) for n, _, d in again.steps)
    assert "0 past days issued" in steps["backfill"] and "0 actuals files written" in steps["inputs"]  # nothing changed


def test_daily_catches_up_missing_data_and_missed_days(tiny_lgbm, tmp_path, monkeypatch):
    from rfl.live import daily

    store = tmp_path / "live"
    for m in tiny_lgbm.values():
        models.save(m, store / "models")
    monkeypatch.setattr(daily, "load_capacity", lambda store, day: (capacity(), "test", 0))
    monkeypatch.setattr(daily.live_forecast, "load_inputs", lambda cap, export: inputs())
    first = date(2024, 3, 30)
    daily.run(store, first, offline=True)  # live since 03-30
    assert daily.first_live_day(store) == first
    (store / "weather" / "2024-03-28.parquet").unlink()
    (store / "actuals" / "2024-03-28.parquet").unlink()
    p = daily.plan(store, DAY)  # 03-31 and 04-01 were missed: every attempt failed on those days
    assert p.forecasts == [date(2024, 3, 31), date(2024, 4, 1)] and date(2024, 3, 28) in p.weather and date(2024, 3, 28) in p.actuals
    assert p.back(DAY) == daily.CATCHUP_DAYS  # the downloads reach back to the oldest gap
    r = daily.run(store, DAY, offline=True)
    steps = dict((n, d) for n, _, d in r.steps)
    assert "2 past days issued as backfill (2024-03-31, 2024-04-01; 2 missed since going live)" in steps["backfill"]
    assert fc.stored(store) == [first, DAY] and fc.stored(store / "backfill") == [date(2024, 3, 31), date(2024, 4, 1)]
    assert (store / "weather" / "2024-03-28.parquet").exists() and (store / "actuals" / "2024-03-28.parquet").exists()
    assert daily.plan(store, DAY).forecasts == []


def test_daily_waits_for_data_until_the_last_attempt(tiny_lgbm, tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from rfl.live import daily

    store = tmp_path / "live"
    for m in tiny_lgbm.values():
        models.save(m, store / "models")
    monkeypatch.setattr(daily, "load_capacity", lambda store, day: (capacity(), "test", 0))
    monkeypatch.setattr(daily.live_forecast, "load_inputs", lambda cap, export: inputs())
    monkeypatch.setattr(daily.live_models, "prefetch", lambda live, techs: [])

    def weather_down(day, offline, back, failed):
        failed.append("Open-Meteo")
        raise RuntimeError("Open-Meteo: HTTPError: 503")

    monkeypatch.setattr(daily, "download", weather_down)
    morning = datetime(2024, 4, 2, 8, 15, tzinfo=UTC)
    r = daily.run(store, DAY, now=lambda: morning)
    assert r.waiting and fc.stored(store) == [] and "the next attempt fetches the data first" in dict((n, d) for n, _, d in r.steps)["forecast"]
    evening = datetime(2024, 4, 2, 20, 15, tzinfo=UTC)  # the last attempt issues with what it has
    r = daily.run(store, DAY, now=lambda: evening)
    assert not r.waiting and fc.stored(store) == [DAY]
    store2 = tmp_path / "live2"
    for m in tiny_lgbm.values():
        models.save(m, store2 / "models")
    assert not daily.run(store2, DAY, now=lambda: morning, issue_anyway=True).waiting and fc.stored(store2) == [DAY]


def test_no_live_forecast_before_the_cut_off(tiny_lgbm, tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from rfl.live import daily

    store = tmp_path / "live"
    for m in tiny_lgbm.values():
        models.save(m, store / "models")
    monkeypatch.setattr(daily, "load_capacity", lambda store, day: (capacity(), "test", 0))
    monkeypatch.setattr(daily.live_forecast, "load_inputs", lambda cap, export: inputs())
    early = datetime(2024, 4, 2, 6, 30, tzinfo=UTC)  # 08:30 Berlin, before the 09:00 cut-off
    r = daily.run(store, DAY, offline=True, now=lambda: early)
    assert r.early and fc.stored(store) == [] and "nothing issued" in dict((n, d) for n, _, d in r.steps)["forecast"]
    late = datetime(2024, 4, 2, 7, 5, tzinfo=UTC)  # 09:05 Berlin
    assert not daily.run(store, DAY, offline=True, now=lambda: late).early and fc.stored(store) == [DAY]


def test_prefetch_retries_hub_downloads(monkeypatch):
    import sys
    import types

    from rfl import config

    calls, waits = [], []
    fake = types.ModuleType("huggingface_hub")

    def snapshot_download(repo):
        calls.append(repo)
        if len(calls) == 1:
            raise ConnectionError("hub down")
        return "/cache"

    fake.snapshot_download = snapshot_download
    fake.hf_hub_download = lambda repo, filename, revision=None: calls.append((repo, filename, revision)) or "/cache/f"
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    live = config.parse_live({"pv": "ft", "wind": "lightgbm", "baselines": ["chronos2", "persistence"]},
                             {"ft": {"kind": "chronos2", "adapters": {"pv": "hf://u/r/solar.pt@abc"}}})
    done = models.prefetch(live, ["pv", "wind"], wait_s=1.0, sleep=waits.append)
    assert done == ["amazon/chronos-2 (try 2)", "hf://u/r/solar.pt@abc"] and waits == [1.0]
    assert calls == ["amazon/chronos-2", "amazon/chronos-2", ("u/r", "solar.pt", "abc")]
    fake.snapshot_download = lambda repo: (_ for _ in ()).throw(ConnectionError("still down"))
    with pytest.raises(RuntimeError, match="amazon/chronos-2: ConnectionError: still down"):
        models.prefetch(live, ["pv"], retries=2, wait_s=0.0, sleep=lambda s: None)
    lgbm_only = config.parse_live({"pv": "lightgbm", "wind": "lightgbm", "baselines": ["persistence"]}, {})
    assert models.prefetch(lgbm_only, ["pv", "wind"]) == []


def test_page_times_are_german_time():
    assert report.berlin("2026-12-18 07:15:00+00:00") == "2026-12-18 08:15"  # winter: UTC+1
    assert report.berlin(pd.Timestamp("2026-07-01 07:15", tz="UTC")) == "2026-07-01 09:15"  # summer: UTC+2
    assert report.berlin(None) == "" and report.berlin("") == ""
    f, rec = fc.issue(DAY, inputs(), models.ModelSet({}))
    page = report.render(f, [rec], pd.DataFrame(columns=score.COLUMNS), score.actuals(generation()), "t", "intro",
                         [("inputs", True, "generation up to 2024-04-02 09:00")])
    assert "UTC" not in page and "+00:00" not in page
