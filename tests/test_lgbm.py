import numpy as np
import pytest
from synthetic import make_source

from rfl.core import dataset as ds
from rfl.core import lgbm
from rfl.core.evaluate import QCOLS, evaluate

FAST = {"learning_rate": 0.3, "num_leaves": 15, "min_data_in_leaf": 20}


@pytest.fixture(scope="module")
def data():
    """2023-12 to 2025-01: train, val and test all present. Target follows temperature plus noise."""
    df, meta = make_source("2023-12-01", "2025-01-20")
    rng = np.random.default_rng(0)
    df["temperature_2m"] = rng.uniform(0, 30, len(df))
    cap = df["site"].map({"SunA": 1000.0, "WindB": 2000.0})
    df["target_kw"] = cap * np.clip(df["temperature_2m"] / 30 + rng.normal(0, 0.05, len(df)), 0, 1)
    meta["weather_columns"] = {"temperature_2m": {"available_for": ["pv", "wind"]}}
    series = ds.build_series(df, meta)
    forecasts = ds.build_forecasts(series)
    preds, rounds = lgbm.run(series, forecasts, meta, params=FAST, max_rounds=60)
    return series, forecasts, meta, preds, rounds


def test_features_follow_technology():
    meta = {
        "weather_columns": {
            "shortwave_radiation": {"available_for": ["pv"]},
            "wind_speed_80m": {"available_for": ["wind"]},
            "temperature_2m": {"available_for": ["pv", "wind"]},
        }
    }
    pv = lgbm.feature_columns(meta, "pv")
    wind = lgbm.feature_columns(meta, "wind")
    assert "shortwave_radiation" in pv and "wind_speed_80m" not in pv
    assert "wind_speed_80m" in wind and "shortwave_radiation" not in wind
    assert {"solar_elevation", "tod_sin", "site"} <= set(pv) and "target" not in pv


def test_predictions_cover_every_scored_forecast(data):
    series, forecasts, _, preds, _ = data
    for split in ("val", "test"):
        n = int((forecasts.scored & (forecasts.split == split)).sum())
        assert n > 0 and len(preds[split]) == 96 * n
        evaluate(preds[split], series, forecasts, split)  # raises if anything is missing


def test_quantiles_sorted_and_non_negative(data):
    *_, preds, _ = data
    q = preds["test"][QCOLS].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()


def test_learns_the_relation_and_beats_a_constant(data):
    series, forecasts, _, preds, _ = data
    model = evaluate(preds["test"], series, forecasts, "test").technologies.set_index("asset_type")
    const = preds["test"].copy()
    const[QCOLS] = 0.5
    base = evaluate(const, series, forecasts, "test").technologies.set_index("asset_type")
    assert (model.crps < 0.5 * base.crps).all()
    assert (model.nrmse < 0.1).all()  # noise sd is 0.05


def test_refit_uses_rounds_from_validation_run(data):
    *_, rounds = data
    for asset_type in ("pv", "wind"):
        assert set(rounds[asset_type]) == set(QCOLS)
        assert all(1 <= r <= 60 for r in rounds[asset_type].values())


def test_training_rows_never_include_later_years(data):
    series, *_ = data
    assert set(lgbm.training_rows(series, "pv", lgbm.TRAIN_YEARS["val"]).split) == {"train"}
    assert set(lgbm.training_rows(series, "pv", lgbm.TRAIN_YEARS["test"]).split) == {"train", "val"}
    assert lgbm.training_rows(series, "pv", ("train",)).target.notna().all()
