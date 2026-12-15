import numpy as np
import pandas as pd

from rfl.core.solar import solar_position

LAT, LON = 50.0, 8.0  # a generic location in Germany


def test_summer_solstice_noon_is_high_and_south():
    t = pd.DatetimeIndex(["2023-06-21 11:33"], tz="UTC")  # about solar noon at this longitude
    elev, az = solar_position(t, LAT, LON)
    assert abs(elev[0] - (90 - LAT + 23.44)) < 0.5
    assert abs(az[0] - 180) < 3


def test_winter_solstice_noon_is_low():
    t = pd.DatetimeIndex(["2023-12-21 11:33"], tz="UTC")
    elev, _ = solar_position(t, LAT, LON)
    assert abs(elev[0] - (90 - LAT - 23.44)) < 0.5


def test_midnight_is_below_horizon_and_morning_is_east():
    t = pd.DatetimeIndex(["2023-06-21 23:00", "2023-06-21 05:00"], tz="UTC")
    elev, az = solar_position(t, LAT, LON)
    assert elev[0] < -10
    assert 30 < az[1] < 120  # early summer morning: north-east to east


def test_requires_timezone():
    try:
        solar_position(pd.DatetimeIndex(["2023-06-21 12:00"]), LAT, LON)
    except ValueError:
        return
    raise AssertionError("naive times should be rejected")


def test_vectorised_matches_scalar():
    t = pd.date_range("2024-03-01", periods=96, freq="15min", tz="UTC")
    elev, az = solar_position(t, LAT, LON)
    e5, a5 = solar_position(t[5:6], LAT, LON)
    assert np.isclose(elev[5], e5[0]) and np.isclose(az[5], a5[0])
