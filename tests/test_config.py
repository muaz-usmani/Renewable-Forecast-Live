import pandas as pd
import pytest
from synthetic import make_source

from rfl import config
from rfl.core import dataset as ds


def test_project_config_parses():
    s = config.parse((config.ROOT / "config.toml").read_text(encoding="utf-8")).splits
    assert s.by_year() == {2024: "train", 2025: "val", 2026: "test"}


def test_tests_use_their_own_years():
    assert config.splits().by_year() == {2023: "train", 2024: "val", 2025: "test"}


def test_span():
    s = config.Splits(train=2024, val=2025, test=2026)
    assert s.span("train") == "2024"
    assert s.span("train", "val") == "2024–2025"


@pytest.mark.parametrize("text, match", [
    ("[splits]\ntrain = 2024\nval = 2026\ntest = 2027\n", "consecutive"),
    ("[splits]\ntrain = 2024\nval = 2025\ntest = 2026\nholdout = 2027\n", "unknown keys"),
])
def test_invalid_splits_are_refused(text, match):
    with pytest.raises(ValueError, match=match):
        config.parse(text)


def test_series_split_follows_config(monkeypatch):
    df, meta = make_source("2024-12-30", "2025-01-02")
    monkeypatch.setattr(config, "splits", lambda: config.Splits(train=2023, val=2024, test=2025))
    a = ds.build_series(df.copy(), meta)
    monkeypatch.setattr(config, "splits", lambda: config.Splits(train=2024, val=2025, test=2026))
    b = ds.build_series(df.copy(), meta)
    day = pd.Timestamp("2025-01-01").date()
    assert set(a.loc[a["date"] == day, "split"]) == {"test"}
    assert set(b.loc[b["date"] == day, "split"]) == {"val"}


def test_live_defaults_and_order():
    live = config.parse("[splits]\ntrain = 2024\nval = 2025\ntest = 2026\n").live
    assert [m.name for m in live.order("pv")] == ["lightgbm", "persistence"]  # no [live]: LightGBM, then persistence


def test_project_live_models_are_valid():
    live = config.parse((config.ROOT / "config.toml").read_text(encoding="utf-8")).live
    assert set(live.models) == {"pv", "wind"} and "persistence" in live.baselines


def test_fine_tuned_model_is_a_configuration():
    live = config.parse_live({"pv": "chronos2_ft", "wind": "chronos2", "baselines": ["lightgbm", "persistence"]},
                             {"chronos2_ft": {"kind": "chronos2", "adapters": {"pv": "a.pt", "wind": "b.pt"}}})
    assert [(m.name, m.kind) for m in live.order("pv")] == [("chronos2_ft", "chronos2"), ("lightgbm", "lightgbm"), ("persistence", "persistence")]
    assert live.order("pv")[0].adapters["pv"] == "a.pt" and live.order("wind")[0].adapters == {}


@pytest.mark.parametrize("live, models, match", [
    ({"pv": "chronos3", "wind": "lightgbm"}, {}, "neither built in"),
    ({"pv": "lightgbm", "wind": "lightgbm", "holdout": "x"}, {}, "unknown keys in \\[live\\]"),
    ({"pv": "ft", "wind": "lightgbm"}, {"ft": {"kind": "chronos2", "adapters": {"wind": "w.pt"}}}, "no adapter for pv"),
    ({"pv": "lgb2", "wind": "lightgbm"}, {"lgb2": {"kind": "lightgbm", "adapters": {"pv": "x"}}}, "only for kind chronos2"),
    ({"pv": "x", "wind": "lightgbm"}, {"x": {"kind": "prophet"}}, "is not one of"),
    ({"pv": "lightgbm"}, {}, "needs a model for \\['wind'\\]"),
])
def test_invalid_live_settings_are_refused(live, models, match):
    with pytest.raises(ValueError, match=match):
        config.parse_live(live, models)
