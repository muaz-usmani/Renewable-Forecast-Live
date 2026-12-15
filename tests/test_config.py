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
