"""Tests that run the pipeline: baselines, SARIMA helpers, ensemble/intervals, report content, db_tools."""
import numpy as np
import pandas as pd
import pytest

from autoforecast import AutoForecaster, Config
from autoforecast.models.sarima import _fourier, acf_pacf_orders


def test_baselines_forecast_what_they_say(naive_result):
    res = naive_result
    ctx = res.ctx
    names = set(res.leaderboard.model)
    assert {"naive", "snaive_7"} <= names
    o = res.plan.backtest[0]
    assert np.allclose(res.preds["naive"][0], ctx.y[o])                              # last value repeated
    expected = ctx.y[o + 1 - 7: o + 1][np.arange(14) % 7]                              # last week repeated
    assert np.allclose(res.preds["snaive_7"][0], expected)


def test_result_contract(naive_result):
    res = naive_result
    H = res.ctx.H
    assert list(res.forecast.columns) == ["forecast", "lo_80", "hi_80", "lo_95", "hi_95"]
    assert len(res.forecast) == H
    assert res.forecast.index[0] == res.history.index[-1] + pd.Timedelta(days=1)
    f = res.forecast
    assert (f.lo_95 <= f.lo_80).all() and (f.lo_80 <= f.forecast).all() and (f.forecast <= f.hi_80).all() and (f.hi_80 <= f.hi_95).all()
    assert res.leaderboard.is_winner.sum() == 1
    assert res.raw_head is not None and res.n_raw_rows == len(res.history)
    assert "Winner" in res.summary()


def test_test_windows_do_not_influence_selection(daily):
    """Changing the values inside the test windows must not change which model is selected."""
    cfg = dict(models=[], speed="fast", verbose=False, horizon=14)
    a = AutoForecaster(Config(**cfg)).fit(daily)
    d2 = daily.copy()
    d2.iloc[-10:] *= 5.0                                              # inside the last (test) window
    b = AutoForecaster(Config(**cfg)).fit(d2)
    sa = a.leaderboard.set_index("model").select_mase
    sb = b.leaderboard.set_index("model").select_mase
    assert np.allclose(sa.sort_index().to_numpy(), sb.sort_index().to_numpy())


def test_intervals_never_negative_for_nonnegative_series(daily):
    s = (daily - 195).clip(lower=0)
    res = AutoForecaster(Config(models=[], speed="fast", verbose=False, horizon=14)).fit(s)
    assert (res.forecast.filter(like="lo_") >= 0).all().all()


def test_acf_pacf_orders_identify_ar1_and_seasonality():
    rng = np.random.default_rng(0)
    n = 1500
    e = rng.normal(size=n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.8 * ar[t - 1] + e[t]
    o = acf_pacf_orders(ar, 1)
    assert o["p"] >= 1 and o["P"] == 0 and o["Q"] == 0
    seas = e.copy()
    for t in range(7, n):
        seas[t] += 0.9 * seas[t - 7]
    assert acf_pacf_orders(seas, 7)["P"] >= 1


def test_fourier_columns():
    t = np.arange(10)
    X = _fourier(t, [7, 365.25], [2, 1])
    assert X.shape == (10, 6)
    assert np.allclose(X[:, 0], np.sin(2 * np.pi * t / 7))
    assert _fourier(t, [], []) is None


@pytest.mark.parametrize("fam", ["linear", "sarima"])
def test_fast_families_run_and_explain(daily, fam, tmp_path):
    res = AutoForecaster(Config(models=[fam], speed="fast", verbose=False, horizon=14)).fit(daily)
    assert fam in res.models and fam not in res.skipped
    assert res.explanations[fam]
    fc = res.model_forecasts([fam])
    assert fc.shape == (14, 1) and np.isfinite(fc.to_numpy()).all()


def test_report_is_illustrative(daily, tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for d, v in daily.iloc[-300:].items():
        k = int(rng.integers(2, 5))
        rows += [(d, p) for p in rng.dirichlet(np.ones(k)) * v]
    raw = pd.DataFrame(rows, columns=["date", "amount"])
    res = AutoForecaster(Config(agg="sum", models=["linear"], speed="fast", verbose=False, horizon=14)).fit(raw, "date", "amount")
    path = res.save_report(tmp_path)
    md = path.read_text(encoding="utf-8")
    for needle in ["How to read this report", "What was done to your data", "Before — the input as received",
                   "After — the regular series", "What it does to the data", "How it was tuned",
                   "figures/windows.png", "figures/acf.png", "figures/all_models.png", "figures/linear_pred.png",
                   "Tie analysis"]:
        assert needle in md, needle
    for f in ["windows", "acf", "all_models", "linear_pred", "forecast", "leaderboard"]:
        assert (tmp_path / "figures" / f"{f}.png").stat().st_size > 1000
    for f in ["forecast.csv", "leaderboard.csv", "decisions.json"]:
        assert (tmp_path / f).exists()
    # every image link in the report points to a file that exists
    import re
    for link in re.findall(r"\]\((figures/[^)]+)\)", md):
        assert (tmp_path / link).exists(), link


def test_db_tools_roundtrip(tmp_path):
    from autoforecast.db_tools import MySQLtools
    p = tmp_path / "d.csv"
    pd.DataFrame({"date": ["2021-01-01", "2021-01-01", "2021-01-02"], "sales": [1, 2, 3]}).to_csv(p, index=False)
    with MySQLtools(str(p)) as db:
        out = db.read_mysql_df("SELECT date, SUM(sales) AS sales FROM data GROUP BY date ORDER BY date")
    assert out.sales.tolist() == [3, 3]
    with pytest.raises(FileNotFoundError):
        MySQLtools(str(tmp_path / "missing.csv"))
