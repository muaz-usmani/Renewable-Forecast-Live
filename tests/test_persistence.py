import numpy as np
import pandas as pd
from synthetic import build

from rfl.core.evaluate import QCOLS, evaluate
from rfl.core.persistence import persistence

START, END = "2024-01-01", "2024-01-25"


def day_value(df):
    """Target varies by day and step, so a copied day can be recognised."""
    t = pd.to_datetime(df.time)
    scale = np.where(df.site.astype(str) == "WindB", 2.0, 1.0)
    df["target_kw"] = (t.dt.day * 10 + df.step.astype(float) / 100).to_numpy() * scale


def frac(series, site, ts):
    return series.loc[(series.site == site) & (series.time == pd.Timestamp(ts)), "target"].iloc[0]


def test_copies_day_n_minus_1_by_step():
    series, forecasts = build(START, END, edit=day_value)
    p = persistence(series, forecasts, "val")
    row = p[(p.site == "WindB") & (p.time == pd.Timestamp("2024-01-15 13:30"))].iloc[0]
    assert row.issue_time == pd.Timestamp("2024-01-14 09:00")
    assert np.isclose(row.q50, frac(series, "WindB", "2024-01-13 13:30"))
    assert (row[QCOLS] == row.q50).all()


def test_only_delivery_rows_for_scored_forecasts():
    series, forecasts = build(START, END, edit=day_value)
    p = persistence(series, forecasts, "val")
    scored = forecasts[forecasts.scored & (forecasts.split == "val")]
    assert len(p) == 96 * len(scored)
    assert ((p.time - p.issue_time) >= pd.Timedelta(hours=15)).all()


def test_gap_on_day_n_minus_1_falls_back_to_earlier_day():
    def edit(df):
        day_value(df)
        gap = (df.site == "WindB") & (df.time >= pd.Timestamp("2024-01-13 12:00")) & (df.time < pd.Timestamp("2024-01-13 14:00"))
        df.loc[gap, "target_kw"] = np.nan

    series, forecasts = build(START, END, edit=edit)
    p = persistence(series, forecasts, "val")
    row = p[(p.site == "WindB") & (p.time == pd.Timestamp("2024-01-15 13:30"))].iloc[0]
    assert np.isclose(row.q50, frac(series, "WindB", "2024-01-12 13:30"))


def test_step_missing_on_every_lookback_day_leaves_nan_and_evaluation_rejects_it():
    def edit(df):
        day_value(df)
        t = pd.to_datetime(df.time)
        gap = (df.site == "WindB") & (t.dt.hour == 12) & (t < pd.Timestamp("2024-01-15"))
        df.loc[gap, "target_kw"] = np.nan  # 12:00-13:00 missing on every day up to 2024-01-14

    series, forecasts = build(START, END, edit=edit)
    p = persistence(series, forecasts, "val")
    f = p[(p.site == "WindB") & (p.issue_time == pd.Timestamp("2024-01-15 09:00"))]
    assert f.loc[f.time.dt.hour == 12, "q50"].isna().all()
    assert f.loc[f.time.dt.hour != 12, "q50"].notna().all()
    try:
        evaluate(p, series, forecasts, "val")
    except ValueError as e:
        assert "missing or incomplete" in str(e)
    else:
        raise AssertionError("evaluation should reject the empty forecast")


def test_scores_constant_series_perfectly():
    series, forecasts = build(START, END)  # target constant
    r = evaluate(persistence(series, forecasts, "val"), series, forecasts, "val")
    assert np.allclose(r.sites.crps, 0) and np.allclose(r.sites.nrmse, 0)
