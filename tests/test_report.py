"""The backtest report and the live-model choice, on synthetic data (test years from tests/config.toml)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from synthetic import build

from rfl.backtest import select
from rfl.core import report
from rfl.core.dataset import delivery_rows
from rfl.core.evaluate import QCOLS

# 2024-01-01 .. 2025-02-28: val forecasts in 2024 (scored from 2024-01-09), test forecasts in 2025.
START, END = "2024-01-01", "2025-02-28"


@pytest.fixture(scope="module")
def data():
    return build(START, END)


def predictions(series, forecasts, split, error, spread=0.05, seed=0):
    """Quantile predictions for every scored forecast: truth + error + noise, a band of +-spread."""
    rng = np.random.default_rng(seed)
    f = forecasts[forecasts.scored & (forecasts.split == split)]
    rows = series.iloc[delivery_rows(f).ravel()]
    centre = rows["target"].fillna(0).to_numpy() + error + rng.normal(0, 0.01, len(rows))
    out = pd.DataFrame({"site": rows["site"].to_numpy(), "issue_time": np.repeat(f["issue_time"].to_numpy(), 96),
                        "time": rows["time"].to_numpy()})
    for i, c in enumerate(QCOLS):
        out[c] = centre + spread * (i - 4) / 4
    return out


MODELS_ERR = {  # val error, test error: chronos2_ft is best on val; t0 would be best on test
    "persistence": (0.20, 0.20),
    "lightgbm": (0.06, 0.06),
    "chronos2_cov": (0.08, 0.08),
    "t0_cov": (0.05, 0.001),
}
FT_SEEDS = {42: 0.020, 1: 0.024, 2: 0.022}


@pytest.fixture(scope="module")
def pred_dir(tmp_path_factory, data):
    series, forecasts = data
    d = tmp_path_factory.mktemp("predictions")
    for model, errs in MODELS_ERR.items():
        for split, err in zip(("val", "test"), errs, strict=True):
            predictions(series, forecasts, split, err).to_parquet(d / f"{model}_{split}.parquet")
    for seed, err in FT_SEEDS.items():
        stem = "chronos2_ft_cov" + ("" if seed == 42 else f"_seed{seed}")
        for split in ("val", "test"):
            predictions(series, forecasts, split, err, seed=seed).to_parquet(d / f"{stem}_{split}.parquet")
    return d


@pytest.fixture(scope="module")
def scores(data, pred_dir):
    series, forecasts = data
    mp = pytest.MonkeyPatch()
    mp.setattr(report, "load_benchmark", lambda _: (series, forecasts, {}))
    yield report.score_all(pred_dir, pred_dir, test_end=None)
    mp.undo()


def test_seed_suffix():
    assert report.split_seed("chronos2_ft_cov_seed1") == ("chronos2_ft_cov", 1)
    assert report.split_seed("chronos2_ft_cov") == ("chronos2_ft_cov", 42)
    assert report.split_seed("lightgbm") == ("lightgbm", None)


def test_training_labels():
    assert report.training("persistence", "val") == "none"
    assert report.training("chronos2_cov", "test") == "zero-shot"
    assert report.training("lightgbm", "val") == "trained on 2023, rounds tuned on 2024"
    assert report.training("lightgbm", "test") == "trained on 2023–2024"
    assert report.training("unknown_model", "val") == "?"


def test_seeds_combine_into_one_model(scores):
    t = scores.techs.set_index(["model", "split", "asset_type"])
    ft = t.loc[("chronos2_ft_cov", "val", "wind")]
    assert ft["n_seeds"] == 3 and ft["crps_sd"] > 0
    runs = scores.seeds[(scores.seeds["split"] == "val") & (scores.seeds["asset_type"] == "wind")].set_index("seed")["crps"]
    assert ft["crps"] == pytest.approx(runs.mean()) and ft["crps_sd"] == pytest.approx(runs.std())
    assert runs[42] < runs[2] < runs[1]  # the seeds' errors, in order
    assert set(scores.seeds["seed"]) == {42, 1, 2} and "chronos2_ft_cov_seed1" not in set(scores.techs["model"])
    assert t.loc[("lightgbm", "val", "wind"), "n_seeds"] == 0


def test_intervals_tests_and_calibration(scores):
    t = scores.techs
    assert (t["ci_lo"] <= t["crps"]).all() and (t["crps"] <= t["ci_hi"]).all()
    dm = scores.dm.set_index(["model", "split", "asset_type"])
    assert dm.loc[("persistence", "val", "wind"), "best"] == "chronos2_ft_cov"
    assert dm.loc[("persistence", "val", "wind"), "p_value"] < 0.001
    c = scores.calibration.set_index(["model", "split", "asset_type"])
    assert c.loc[("persistence", "val", "wind"), "cover_80"] < 0.05  # far off: actuals outside the band
    assert c.loc[("chronos2_ft_cov", "val", "wind"), "cover_80"] > c.loc[("persistence", "val", "wind"), "cover_80"]


def test_live_model_chosen_on_validation_only(scores, tmp_path):
    s = select.choose(scores, tmp_path, tmp_path)
    for tech in ("pv", "wind"):
        c = s["technologies"][tech]
        assert c["live"]["model"] == "chronos2_ft_cov"  # t0 is best on test, which is never used
        assert c["live"]["live_seed"] == 42 and set(c["live"]["seeds"]) == {"42", "1", "2"}
        assert c["live"]["weights"]["file"].endswith(f"models/chronos2_{tech}_refit.pt")
        assert [x["model"] for x in c["shadow"]] == ["t0_cov", "lightgbm"]
        assert c["p_vs_runner_up"] < 0.05
    assert "not used" in s["rule"]


def test_render(scores, tmp_path):
    text = report.render(scores, select.choose(scores, tmp_path, tmp_path))
    assert "| Model | Training | Weather inputs | CRPS % | 95 % CI | nRMSE % | p vs best | 80 % band |" in text
    assert text.index("## First live model") < text.index("## Validation (2024)") < text.index("## Test (2025)")
    assert text.index("## Calibration") < text.index("## Fine-tuning seeds") < text.index("## Per area")
    assert "| Chronos-2 (FT) | LoRA fine-tuned on 2023, steps tuned on 2024 | yes | " in text and " ± " in text
    assert "| SunA |" in text and "| WindB |" in text  # areas by name
    assert "forecasts as they were issued" in text


def test_test_year_ends_in_november_until_december_is_published(data):
    _, forecasts = data
    assert report.default_test_end(forecasts) == date(2025, 11, 30)
    cut = report.cut_test(forecasts, date(2025, 1, 31))
    late = (cut["split"] == "test") & (pd.to_datetime(cut["delivery_date"]).dt.date > date(2025, 1, 31))
    assert late.any() and not cut.loc[late, "scored"].any()
    assert cut.loc[cut["split"] == "val", "scored"].equals(forecasts.loc[forecasts["split"] == "val", "scored"])
    full = forecasts.assign(delivery_date=pd.Timestamp("2025-12-31"))
    assert report.default_test_end(full) is None
