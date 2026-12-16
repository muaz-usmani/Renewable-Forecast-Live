"""The daily capacity series from Marktstammdatenregister units."""

from datetime import date

import pandas as pd
import pytest

from rfl.ingest import capacity as cap


def units(*rows):
    """rows: (kw, commissioned, registered, decommissioned or None, status, technology, zone)."""
    df = pd.DataFrame(rows, columns=["net_kw", "commissioned", "registered", "decommissioned", "status", "technology", "zone"])
    for c in ("commissioned", "registered", "decommissioned"):
        df[c] = pd.to_datetime(df[c])
    return df


def series(df, start="2025-01-01", end="2025-01-20", **kw):
    out = cap.daily(df, date.fromisoformat(start), date.fromisoformat(end), **kw)
    return out.set_index(["technology", "zone", "day"])["mw"]


def test_unit_counts_from_commissioning_or_registration_plus_lag():
    df = units(
        (1000, "2025-01-05", "2025-01-01", None, "operating", "solar", "TenneT"),  # registered before commissioning
        (2000, "2025-01-03", "2025-01-08", None, "operating", "solar", "TenneT"),  # registered late: counts from 01-10
    )
    s = series(df)["solar", "TenneT"]
    assert s[pd.Timestamp("2025-01-04")] == 0.0
    assert s[pd.Timestamp("2025-01-05")] == 1.0
    assert s[pd.Timestamp("2025-01-09")] == 1.0
    assert s[pd.Timestamp("2025-01-10")] == 3.0


def test_shut_down_units_leave_and_planned_never_count():
    df = units(
        (1000, "2024-06-01", "2024-06-02", "2025-01-10", "decommissioned", "wind_onshore", "Amprion"),
        (500, "2024-06-01", "2024-06-02", None, "paused", "wind_onshore", "Amprion"),
        (9000, "2025-01-02", "2024-06-02", None, "planned", "wind_onshore", "Amprion"),
        (7000, "2024-06-01", "2025-01-15", "2025-01-12", "decommissioned", "wind_onshore", "Amprion"),  # gone before known
    )
    s = series(df)["wind_onshore", "Amprion"]
    assert s[pd.Timestamp("2025-01-09")] == 1.5
    assert s[pd.Timestamp("2025-01-10")] == 0.5
    assert s.max() == 1.5


def test_units_without_zone_or_date_are_left_out_and_zones_kept_apart():
    df = units(
        (1000, "2024-01-01", "2024-01-01", None, "operating", "solar", "TenneT"),
        (2000, "2024-01-01", "2024-01-01", None, "operating", "solar", None),
        (3000, None, "2024-01-01", None, "operating", "solar", "TenneT"),
        (4000, "2024-01-01", "2024-01-01", None, "operating", "solar", "50Hertz"),
    )
    s = series(df)
    assert s["solar", "TenneT", pd.Timestamp("2025-01-01")] == 1.0
    assert s["solar", "50Hertz", pd.Timestamp("2025-01-01")] == 4.0
    assert set(s.index.get_level_values("zone")) == {"TenneT", "50Hertz"}


def test_lag_days_parameter():
    df = units((1000, "2025-01-01", "2025-01-05", None, "operating", "solar", "TenneT"))
    assert series(df, lag_days=0)["solar", "TenneT", pd.Timestamp("2025-01-05")] == 1.0
    assert series(df, lag_days=2)["solar", "TenneT", pd.Timestamp("2025-01-06")] == 0.0


def test_capacity_at_uses_the_berlin_day():
    table = pd.DataFrame({"day": pd.to_datetime(["2025-01-01", "2025-01-02"]), "technology": "solar", "zone": "TenneT", "mw": [1.0, 2.0]})
    times = pd.DatetimeIndex(["2025-01-01 22:45", "2025-01-01 23:00"], tz="UTC")  # 23:45 and 00:00 in Berlin
    assert cap.capacity_at(table, "solar", "TenneT", times).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="no capacity for 2025-01-03"):
        cap.capacity_at(table, "solar", "TenneT", pd.DatetimeIndex(["2025-01-02 23:00"], tz="UTC"))
    with pytest.raises(ValueError, match="tz-aware"):
        cap.capacity_at(table, "solar", "TenneT", pd.DatetimeIndex(["2025-01-01"]))
    with pytest.raises(ValueError, match="no capacity for wind"):
        cap.capacity_at(table, "wind_onshore", "TenneT", times)


def test_compare_with_smard_on_new_year():
    table = pd.DataFrame({"day": pd.to_datetime(["2024-12-31", "2025-01-01", "2025-01-02"]), "technology": "solar", "zone": "TenneT",
                          "mw": [90.0, 100.0, 101.0]})
    smard = pd.DataFrame({"series": ["solar", "solar"], "region": ["TenneT", "TenneT"], "year": [2025, 2026], "mw": [110.0, 120.0]})
    out = cap.compare(table, smard)
    assert out[["year", "mw", "smard_mw"]].values.tolist() == [[2025, 100.0, 110.0]]
    assert out["smard_ratio"].iloc[0] == pytest.approx(1.1)
