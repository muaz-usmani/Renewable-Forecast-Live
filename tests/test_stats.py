import numpy as np
import pandas as pd
import pytest

from rfl.backtest import stats
from rfl.core.evaluate import QCOLS, QUANTILES, crps_from_quantiles


def points(n_days=60, sites=("A", "B"), seed=0, bias=0.0, noise=0.1, points_per_day=None):
    """Scored points of a made-up model: actual uniform on [0, 1], quantiles around it."""
    rng = np.random.default_rng(seed)
    frames = []
    for k, site in enumerate(sites):
        for d in range(n_days):
            n = points_per_day[k] if points_per_day else 20
            y = rng.uniform(0, 1, n)
            centre = y + bias + rng.normal(0, noise, n)
            q = centre[:, None] + (QUANTILES - 0.5)[None, :] * 0.3
            frames.append(pd.DataFrame({"site": site, "asset_type": "pv",
                                        "issue_time": pd.Timestamp("2024-01-01 09:00") + pd.Timedelta(days=d),
                                        "target": y, **{c: q[:, i] for i, c in enumerate(QCOLS)}}))
    df = pd.concat(frames, ignore_index=True)
    df["crps"] = crps_from_quantiles(df["target"].to_numpy(), df[QCOLS].to_numpy())
    return df


def test_daily_losses_average_to_the_headline_crps():
    p = points(points_per_day=(10, 30))  # sites with different numbers of points per day
    headline = p.groupby("site")["crps"].mean().mean()
    daily = stats.daily_losses(p)
    assert len(daily) == 60 and set(daily["asset_type"]) == {"pv"}
    assert daily["crps"].mean() == pytest.approx(headline)


def test_dm_finds_a_clear_difference_and_no_difference_against_itself():
    good = stats.daily_losses(points(seed=1)).set_index("issue_time")["crps"]
    bad = stats.daily_losses(points(seed=1, bias=0.2)).set_index("issue_time")["crps"]
    r = stats.diebold_mariano(good, bad)
    assert r.mean_diff < 0 and r.p_value < 0.001 and r.n_days == 60
    same = stats.diebold_mariano(good, good)
    assert same.mean_diff == 0 and same.p_value == 1.0


def test_dm_is_not_fooled_by_noise():
    a = stats.daily_losses(points(seed=2)).set_index("issue_time")["crps"]
    b = stats.daily_losses(points(seed=3)).set_index("issue_time")["crps"]
    assert stats.diebold_mariano(a, b).p_value > 0.05


def test_dm_pairs_days_and_needs_enough_of_them():
    a = pd.Series(np.arange(20.0), index=range(20))
    b = pd.Series(np.arange(20.0) + 1, index=range(5, 25))
    assert stats.diebold_mariano(a, b).n_days == 15
    with pytest.raises(ValueError, match="too few"):
        stats.diebold_mariano(a.iloc[:5], b.iloc[:5])


def test_newey_west_adds_positive_autocorrelation():
    rng = np.random.default_rng(0)
    white = rng.normal(size=500)
    smooth = np.convolve(white, np.ones(7) / 7, mode="same")  # neighbouring days alike
    assert stats.newey_west_variance(white) == pytest.approx(white.var(), rel=0.2)
    assert stats.newey_west_variance(smooth) > 2 * smooth.var()


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_less_noise():
    rng = np.random.default_rng(0)
    noisy, calm = 0.05 + rng.normal(0, 0.02, 300), 0.05 + rng.normal(0, 0.002, 300)
    lo, hi = stats.bootstrap_ci(noisy)
    assert lo < noisy.mean() < hi
    clo, chi = stats.bootstrap_ci(calm)
    assert chi - clo < (hi - lo) / 5
    assert stats.bootstrap_ci(noisy) == (lo, hi)  # seeded: the same every time


def test_calibration_of_honest_and_of_too_narrow_quantiles():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 20000)
    honest = pd.DataFrame({"asset_type": "pv", "target": y, **{c: np.full_like(y, q) for c, q in zip(QCOLS, QUANTILES, strict=True)}})
    c = stats.calibration(honest).iloc[0]
    assert c["n_points"] == 20000 and c["max_abs_dev"] < 0.02
    assert c["below_q10"] == pytest.approx(0.1, abs=0.02) and c["cover_80"] == pytest.approx(0.8, abs=0.02)
    assert c["cover_60"] == pytest.approx(0.6, abs=0.02)
    narrow = honest.assign(**{c: 0.5 + (q - 0.5) / 4 for c, q in zip(QCOLS, QUANTILES, strict=True)})
    n = stats.calibration(narrow).iloc[0]
    assert n["cover_80"] < 0.3 and n["max_abs_dev"] > 0.25
