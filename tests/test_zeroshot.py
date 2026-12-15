import sys

import numpy as np
import pandas as pd
import pytest
from synthetic import make_source

from rfl.core import dataset as ds
from rfl.core.evaluate import QCOLS, evaluate
from rfl.core.zeroshot import models
from rfl.core.zeroshot.batch import covariate_columns, fill_gaps, iter_batches
from rfl.core.zeroshot.run import postprocess, predict_split

META = {"weather_columns": {"temperature_2m": {"available_for": ["pv", "wind"]}, "shortwave_radiation": {"available_for": ["pv"]}}}


@pytest.fixture(scope="module")
def data():
    df, meta = make_source("2024-01-01", "2024-01-25")
    t = pd.to_datetime(df.time)
    df["target_kw"] = (t.dt.hour * 4 + t.dt.minute / 15).to_numpy() * np.where(df.site.astype(str) == "WindB", 20.0, 10.0)
    df["temperature_2m"] = np.arange(len(df), dtype=float)  # row number: easy to check alignment
    df["shortwave_radiation"] = 1.0
    meta = {**meta, **META}
    series = ds.build_series(df, meta)
    return series, ds.build_forecasts(series), meta


class LastValue(models.Adapter):
    """Dummy model: every quantile is the last context value."""

    name, display_name, checkpoint, supports_covariates, context_steps = "dummy", "Dummy", "-", True, 672

    def __init__(self, device="cpu", supports_covariates=True):
        self.device = device
        self.supports_covariates = supports_covariates
        self.seen = []

    def predict(self, batch):
        self.seen.append(batch)
        last = batch.target[:, -1]
        return np.repeat(last[:, None, None], 156 * 9).reshape(len(batch), 156, 9)


def test_covariate_set_follows_technology():
    pv, wind = covariate_columns(META, "pv"), covariate_columns(META, "wind")
    assert pv == ["temperature_2m", "shortwave_radiation", "solar_elevation", "solar_azimuth", "tod_sin", "tod_cos"]
    assert "shortwave_radiation" not in wind


def test_batch_alignment(data):
    series, forecasts, meta = data
    batch = next(iter_batches(series, forecasts, "val", "wind", covariate_columns(meta, "wind"), batch_size=4))
    f = forecasts[forecasts.scored & (forecasts.split == "val") & (forecasts.asset_type == "wind")].iloc[0]
    i = int(f.issue_row)
    assert batch.target.shape == (4, 672) and batch.times.shape == (4, 156)
    assert batch.covariates.shape == (4, len(batch.covariate_names), 828)
    assert batch.times[0, 0] == np.datetime64(f.issue_time)  # first forecast step = 09:00 on day N
    assert pd.Timestamp(batch.times[0, 60]).strftime("%H:%M") == "00:00"  # delivery day starts at step 60
    assert batch.target[0, -1] == pytest.approx(series.target.iloc[i - 1])  # context ends at 08:45
    temp = batch.covariate_names.index("temperature_2m")
    assert batch.covariates[0, temp, 0] == i - 672  # covariates start with the context
    assert batch.covariates[0, temp, 672] == i  # and reach the issue time at index 672
    assert batch.covariates[0, temp, -1] == i + 155


def test_fill_gaps_interpolates_and_holds_edges():
    x = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan]])
    assert np.allclose(fill_gaps(x), [[1, 1, 2, 3, 3]])


def test_no_covariates_batch(data):
    series, forecasts, _ = data
    batch = next(iter_batches(series, forecasts, "val", "pv", None))
    assert batch.covariates is None and batch.covariate_names == []


def test_predictions_are_scored_by_evaluation(data):
    series, forecasts, meta = data
    pred, used = predict_split(LastValue(), series, forecasts, meta, "val", with_covariates=True, batch_size=5)
    n = int((forecasts.scored & (forecasts.split == "val")).sum())
    assert len(pred) == 96 * n and list(pred.columns) == ["site", "issue_time", "time"] + QCOLS
    assert used["pv"] == covariate_columns(meta, "pv")
    evaluate(pred, series, forecasts, "val")  # raises on anything missing


def test_model_without_covariates_refuses_covariate_run(data):
    series, forecasts, meta = data
    with pytest.raises(ValueError, match="no covariates"):
        predict_split(LastValue(supports_covariates=False), series, forecasts, meta, "val", True)


def test_postprocess_sorts_clips_and_rejects_nan():
    q = np.array([[[0.3, -0.1, 0.2]]])
    assert np.allclose(postprocess(q), [[[0.0, 0.2, 0.3]]])
    with pytest.raises(ValueError):
        postprocess(np.array([[[np.nan]]]))


def test_registry_imports_model_libraries_lazily():
    assert "chronos" not in sys.modules and "tirex2" not in sys.modules and "tsfm_public" not in sys.modules
    with pytest.raises(KeyError):
        models.load("nope")


def test_progress_lines(data, capsys):
    series, forecasts, meta = data
    predict_split(LastValue(), series, forecasts, meta, "val", with_covariates=False, batch_size=5, progress=True)
    lines = capsys.readouterr().out.strip().splitlines()
    n = int((forecasts.scored & (forecasts.split == "val")).sum())
    assert lines[-1].startswith(f"  dummy_nocov_val [wind] {n}/{n} forecasts (100%)")
    assert "min left" in lines[0]
