from datetime import date

import numpy as np
import pandas as pd
import pytest
from synthetic import SITES, build

from rfl.core.dataset import get_window
from rfl.core.evaluate import QCOLS, crps_from_quantiles, evaluate, point_forecast_to_quantiles

# 2024-01-01 .. 2024-01-20: delivery days 2024-01-09 .. 2024-01-20 are scored, all in split "val".
START, END = "2024-01-01", "2024-01-20"


@pytest.fixture(scope="module")
def data():
    return build(START, END)


def predict(series, forecasts, value=0.5, lead=True, split="val"):
    """Predictions for every scored forecast: all quantiles equal to `value`."""
    frames = []
    for _, f in forecasts[forecasts.scored & (forecasts.split == split)].iterrows():
        w = get_window(series, f)
        rows = w.future if lead else w.delivery
        frames.append(pd.DataFrame({"site": f.site, "issue_time": f.issue_time, "time": rows.time.values, "point": value}))
    return point_forecast_to_quantiles(pd.concat(frames, ignore_index=True))


def test_crps_of_point_forecast_is_absolute_error():
    y = np.array([0.2, 0.7, 0.5])
    q = np.repeat(np.array([[0.5], [0.5], [0.5]]), 9, axis=1)
    assert np.allclose(crps_from_quantiles(y, q), np.abs(y - 0.5))


def test_crps_by_hand():
    y = np.array([0.0])
    q = np.arange(1, 10)[None, :] / 10  # quantile q_k = k/10, all above y
    # each pinball loss is (1 - tau) * (q - y) = (1 - tau) * tau
    taus = np.arange(1, 10) / 10
    assert np.isclose(crps_from_quantiles(y, q)[0], 2 * np.mean((1 - taus) * taus))


def test_perfect_forecast_scores_zero(data):
    series, forecasts = data
    r = evaluate(predict(series, forecasts, 0.5), series, forecasts, "val")
    assert np.allclose(r.sites.crps, 0) and np.allclose(r.sites.nrmse, 0)
    assert r.n_crossing_rows == 0


def test_constant_error_and_night_excluded(data):
    series, forecasts = data
    r = evaluate(predict(series, forecasts, 0.6), series, forecasts, "val").sites.set_index("site")
    assert np.allclose(r.crps, 0.1) and np.allclose(r.nrmse, 0.1)
    n_forecasts = int((forecasts.scored & (forecasts.split == "val") & (forecasts.site == "WindB")).sum())
    assert r.loc["WindB", "n_points"] == 96 * n_forecasts  # wind: all hours
    assert r.loc["SunA", "n_points"] < 96 * n_forecasts / 2  # January solar: night steps dropped


def test_lead_rows_are_optional(data):
    series, forecasts = data
    with_lead = evaluate(predict(series, forecasts, 0.6, lead=True), series, forecasts, "val")
    without = evaluate(predict(series, forecasts, 0.6, lead=False), series, forecasts, "val")
    pd.testing.assert_frame_equal(with_lead.sites, without.sites)


def test_lead_errors_do_not_count(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.5)
    p.loc[p.time.dt.date == p.issue_time.dt.date, QCOLS] = 0.0  # wrong on day N only
    assert np.allclose(evaluate(p, series, forecasts, "val").sites.crps, 0)


def test_missing_forecast_raises(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.6)
    p = p[~((p.site == "WindB") & (p.issue_time == pd.Timestamp("2024-01-14 09:00")))]
    with pytest.raises(ValueError, match="1 scored forecasts"):
        evaluate(p, series, forecasts, "val")


def test_nan_on_one_step_raises(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.6)
    p.loc[(p.site == "WindB") & (p.time == pd.Timestamp("2024-01-15 12:00")), "q30"] = np.nan
    with pytest.raises(ValueError, match="1 scored forecasts"):
        evaluate(p, series, forecasts, "val")


def test_crossing_quantiles_are_sorted_and_counted(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.5)
    sel = (p.site == "WindB") & (p.time.dt.date == date(2024, 1, 15))
    p.loc[sel, QCOLS] = np.linspace(0.9, 0.1, 9)  # reversed order
    r = evaluate(p, series, forecasts, "val")
    assert r.n_crossing_rows == 96
    sorted_p = p.copy()
    sorted_p.loc[sel, QCOLS] = np.linspace(0.1, 0.9, 9)
    pd.testing.assert_frame_equal(r.sites, evaluate(sorted_p, series, forecasts, "val").sites)


def test_nrmse_uses_median(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.5)
    p["q90"] = 0.9  # only the upper quantile is off
    r = evaluate(p, series, forecasts, "val").sites
    assert np.allclose(r.nrmse, 0) and (r.crps > 0).all()


def test_technology_mean_gives_sites_equal_weight():
    sites = SITES + [{**SITES[1], "site": "WindC"}]

    def edit(df):  # WindC: half of its days missing, so far fewer scored points
        drop = (df.site == "WindC") & (pd.to_datetime(df.date).dt.day % 2 == 0)
        df.loc[drop, "target_kw"] = np.nan

    series, forecasts = build(START, END, sites, edit)
    p = predict(series, forecasts, 0.5)
    p.loc[p.site == "WindB", QCOLS] = 0.7  # error 0.2
    p.loc[p.site == "WindC", QCOLS] = 0.6  # error 0.1
    r = evaluate(p, series, forecasts, "val")
    wind = r.technologies.set_index("asset_type").loc["wind"]
    assert wind.n_sites == 2
    assert np.isclose(wind.crps, 0.15)  # (0.2 + 0.1) / 2, not weighted by points


def test_rejects_bad_input(data):
    series, forecasts = data
    p = predict(series, forecasts, 0.5)
    with pytest.raises(ValueError, match="lack columns"):
        evaluate(p.drop(columns="q10"), series, forecasts, "val")
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(pd.concat([p, p.head(1)]), series, forecasts, "val")
