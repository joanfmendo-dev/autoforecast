"""Smoke tests on very different series: every run must finish, give a finite forecast and write a report."""
import numpy as np
import pandas as pd
import pytest

from autoforecast import AutoForecaster, Config

rng = np.random.default_rng(1)


def _series(kind):
    if kind == "hourly":
        idx = pd.date_range("2023-01-01", periods=24 * 60, freq="h")
        t = np.arange(len(idx))
        v = 50 + 10 * np.sin(2 * np.pi * t / 24) + 4 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 1.5, len(t))
    elif kind == "monthly":
        idx = pd.date_range("2010-01-01", periods=120, freq="MS")
        t = np.arange(120)
        v = 200 + 1.5 * t + 30 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 6, 120)
    elif kind == "monthly_short":
        idx = pd.date_range("2019-01-01", periods=40, freq="MS")
        v = 100 + 10 * np.sin(2 * np.pi * np.arange(40) / 12) + rng.normal(0, 3, 40)
    elif kind == "randomwalk":
        idx = pd.date_range("2020-01-01", periods=400, freq="D")
        v = 100 + np.cumsum(rng.normal(0, 1, 400))
    elif kind == "intermittent":
        idx = pd.date_range("2020-01-01", periods=500, freq="D")
        v = rng.poisson(0.4, 500) * rng.integers(1, 6, 500)
        v = v.astype(float)
    elif kind == "negative":
        idx = pd.date_range("2018-01-01", periods=300, freq="W")
        v = 5 * np.sin(2 * np.pi * np.arange(300) / 52) + rng.normal(0, 2, 300)
    elif kind == "quarterly":
        idx = pd.date_range("2000-01-01", periods=80, freq="QS")
        v = 1000 * np.exp(0.01 * np.arange(80)) * (1 + 0.1 * np.sin(2 * np.pi * np.arange(80) / 4))
    else:
        raise ValueError(kind)
    return pd.Series(v, index=idx)


@pytest.mark.parametrize("kind", ["hourly", "monthly", "monthly_short", "randomwalk", "intermittent", "negative", "quarterly"])
def test_runs(kind, tmp_path):
    y = _series(kind)
    res = AutoForecaster(Config(speed="fast", verbose=False)).fit(y)
    assert np.isfinite(res.forecast.to_numpy()).all()
    assert len(res.forecast) == res.ctx.H
    assert (res.forecast.filter(like="lo_").to_numpy() <= res.forecast[["forecast"]].to_numpy() + 1e-9).all()
    p = res.save_report(tmp_path)
    assert p.exists() and p.stat().st_size > 2000
    if (y >= 0).all():
        assert (res.forecast.to_numpy() >= 0).all()


def test_duplicates_need_agg():
    y = _series("monthly")
    y = pd.concat([y, y.iloc[:3]])
    with pytest.raises(ValueError):
        AutoForecaster(Config(speed="fast", verbose=False)).fit(y)
