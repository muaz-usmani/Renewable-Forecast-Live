"""Sun position from the NOAA solar calculator equations (numpy only).

Accuracy is well under 1 degree, which is enough for a night mask and as a
model covariate. Elevation is geometric: no atmospheric refraction.
"""

import numpy as np
import pandas as pd


def solar_position(times_utc: pd.DatetimeIndex | pd.Series, latitude: float, longitude: float):
    """Return (elevation_deg, azimuth_deg) arrays for UTC times at one location.

    Azimuth is measured clockwise from north (180 = south).
    """
    t = pd.DatetimeIndex(times_utc)
    if t.tz is None:
        raise ValueError("times_utc must be timezone-aware")
    t = t.tz_convert("UTC")

    unix_s = t.as_unit("ns").asi8 / 1e9
    jd = unix_s / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0

    mean_long = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360.0)
    mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = np.radians(mean_anom)
    eq_ctr = (
        np.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * m) * (0.019993 - 0.000101 * jc)
        + np.sin(3 * m) * 0.000289
    )
    omega = np.radians(125.04 - 1934.136 * jc)
    app_long = mean_long + eq_ctr - 0.00569 - 0.00478 * np.sin(omega)
    mean_obliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obliq = np.radians(mean_obliq + 0.00256 * np.cos(omega))
    decl = np.arcsin(np.sin(obliq) * np.sin(np.radians(app_long)))

    var_y = np.tan(obliq / 2) ** 2
    l0 = np.radians(mean_long)
    eot_min = 4 * np.degrees(
        var_y * np.sin(2 * l0)
        - 2 * ecc * np.sin(m)
        + 4 * ecc * var_y * np.sin(m) * np.cos(2 * l0)
        - 0.5 * var_y**2 * np.sin(4 * l0)
        - 1.25 * ecc**2 * np.sin(2 * m)
    )

    minutes_utc = np.mod(unix_s / 60.0, 1440.0)
    true_solar_min = np.mod(minutes_utc + eot_min + 4 * longitude, 1440.0)
    hour_angle = np.radians(true_solar_min / 4.0 - 180.0)

    lat = np.radians(latitude)
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    zen = np.arccos(np.clip(cos_zen, -1.0, 1.0))
    elevation = 90.0 - np.degrees(zen)

    denom = np.cos(lat) * np.sin(zen)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_az = np.where(denom == 0, 1.0, (np.sin(lat) * np.cos(zen) - np.sin(decl)) / denom)
    az_raw = np.degrees(np.arccos(np.clip(cos_az, -1.0, 1.0)))
    azimuth = np.where(hour_angle > 0, np.mod(az_raw + 180.0, 360.0), np.mod(540.0 - az_raw, 360.0))

    return np.asarray(elevation), np.asarray(azimuth)
