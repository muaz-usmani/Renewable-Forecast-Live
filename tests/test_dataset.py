from datetime import date

import numpy as np
import pandas as pd
import pytest
from synthetic import SITES, make_source

from rfl.core import dataset as ds


@pytest.fixture(scope="module")
def built():
    df, meta = make_source("2023-12-01", "2024-04-05")
    ds.check_source(df)
    series = ds.build_series(df, meta)
    return series, ds.build_forecasts(series)


def fc(forecasts, site, delivery):
    return forecasts[(forecasts.site == site) & (forecasts.delivery_date == date.fromisoformat(delivery))].iloc[0]


def test_target_is_divided_by_capacity(built):
    series, _ = built
    assert np.allclose(series["target"], 0.5)


def test_window_shapes_and_alignment(built):
    series, forecasts = built
    f = fc(forecasts, "SunA", "2024-01-15")
    w = ds.get_window(series, f)
    assert len(w.context) == ds.CONTEXT_STEPS == 672
    assert len(w.future) == ds.HORIZON_STEPS == 156
    assert len(w.delivery) == 96
    assert w.future["time"].iloc[0] == pd.Timestamp("2024-01-14 09:00")
    assert w.context["time"].iloc[-1] == pd.Timestamp("2024-01-14 08:45")
    assert w.context["time"].iloc[0] == pd.Timestamp("2024-01-07 09:00")
    assert w.delivery["time"].iloc[0] == pd.Timestamp("2024-01-15 00:00")
    assert w.delivery["time"].iloc[-1] == pd.Timestamp("2024-01-15 23:45")
    assert (w.context["site"] == "SunA").all() and (w.future["site"] == "SunA").all()


def test_split_follows_delivery_day(built):
    _, forecasts = built
    f = fc(forecasts, "WindB", "2024-01-01")
    assert f["issue_time"] == pd.Timestamp("2023-12-31 09:00")
    assert f["split"] == "val"
    assert fc(forecasts, "WindB", "2023-12-31")["split"] == "train"


def test_not_scored_without_full_history(built):
    _, forecasts = built
    assert not fc(forecasts, "SunA", "2023-12-08")["scored"]  # issue 12-07 09:00 < 7 days of data
    assert fc(forecasts, "SunA", "2023-12-09")["scored"]


def test_dst_changeover_days_not_scored(built):
    _, forecasts = built
    assert ds.dst_changeover_dates([2024]) == {date(2024, 3, 31), date(2024, 10, 27)}
    assert not fc(forecasts, "WindB", "2024-03-31")["scored"]
    assert fc(forecasts, "WindB", "2024-03-30")["scored"]


def test_low_delivery_coverage_not_scored():
    df, meta = make_source("2024-01-01", "2024-01-20")
    day = (df.site == "WindB") & (df.date == date(2024, 1, 15))
    df.loc[day & (df.step < 10), "target_kw"] = np.nan  # 10/96 missing -> 89.6% coverage
    series = ds.build_series(df, meta)
    forecasts = ds.build_forecasts(series)
    f = fc(forecasts, "WindB", "2024-01-15")
    assert f["delivery_coverage"] == pytest.approx(86 / 96)
    assert not f["scored"]
    assert fc(forecasts, "SunA", "2024-01-15")["scored"]


def test_solar_night_steps_not_scored_wind_always(built):
    series, _ = built
    sun = series[(series.site == "SunA") & (series.date == date(2024, 1, 15))]
    assert not sun.loc[sun.hour_of_day == 0, "scored_step"].any()
    assert sun.loc[sun.hour_of_day == 12, "scored_step"].all()
    assert series.loc[series.site == "WindB", "scored_step"].all()


def test_check_source_rejects_incomplete_day():
    df, _ = make_source("2024-01-01", "2024-01-03")
    with pytest.raises(ValueError):
        ds.check_source(df.drop(index=5))


def test_missing_capacity_is_an_error():
    df, meta = make_source("2024-01-01", "2024-01-03")
    meta = {**meta, "sites": [{k: v for k, v in s.items() if k != "installed_capacity_kw"} for s in SITES]}
    with pytest.raises(ValueError, match="installed_capacity_kw"):
        ds.build_series(df, meta)


def test_low_context_coverage_not_scored():
    df, meta = make_source("2024-01-01", "2024-01-20")
    # WindB: no data before 2024-01-10 09:00. The forecast issued 2024-01-14 09:00 has
    # 4 of its 7 context days present, the one issued 2024-01-13 09:00 only 3.
    df.loc[(df.site == "WindB") & (df.time < pd.Timestamp("2024-01-10 09:00")), "target_kw"] = np.nan
    forecasts = ds.build_forecasts(ds.build_series(df, meta))
    assert fc(forecasts, "WindB", "2024-01-15")["context_coverage"] == pytest.approx(4 / 7)
    assert fc(forecasts, "WindB", "2024-01-15")["scored"]
    assert fc(forecasts, "WindB", "2024-01-14")["context_coverage"] == pytest.approx(3 / 7)
    assert not fc(forecasts, "WindB", "2024-01-14")["scored"]


def test_numeric_columns_are_numpy_backed(built):
    """LightGBM and numpy code reject pyarrow-backed columns (pandas 3)."""
    series, forecasts = built
    for df in (series, forecasts):
        arrow = [c for c, t in df.dtypes.items() if isinstance(t, pd.ArrowDtype)]
        assert not arrow, arrow
    for c in ("target", "installed_capacity_kw", "solar_elevation"):
        assert series[c].dtype == "float64"
    assert series["scored_step"].dtype == bool
