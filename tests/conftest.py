import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def daily():
    """Daily series: trend + weekly cycle + noise (700 days)."""
    rng = np.random.default_rng(3)
    t = np.arange(700)
    v = 200 + 0.08 * t + 25 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 4, 700)
    return pd.Series(v, index=pd.date_range("2020-01-01", periods=700, freq="D"), name="sales")


@pytest.fixture(scope="session")
def naive_result(daily):
    """A fast run with only the naive baselines (no learned family), reused by several tests."""
    from autoforecast import AutoForecaster, Config
    return AutoForecaster(Config(models=[], speed="fast", verbose=False, horizon=14)).fit(daily)
