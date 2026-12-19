"""Unit tests for the building blocks (no model fitting)."""
import numpy as np
import pandas as pd
import pytest

from autoforecast.backtest import make_plan
from autoforecast.config import Config, SPEED_PRESETS
from autoforecast.data import check_last_period, prepare
from autoforecast.decisions import DecisionLog
from autoforecast.features import linear_matrix, make_spec, origin_block, tree_matrix
from autoforecast.freq import alias_from_index, freq_info
from autoforecast.intervals import conformal_q, phase_scale
from autoforecast.selection import decide
from autoforecast.transforms import Transform, choose_transform, guerrero_lambda


# ------------------------------------------------------------------ config / decisions
def test_config_presets_and_validation():
    assert set(SPEED_PRESETS) == {"fast", "balanced", "thorough"}
    assert Config(speed="fast", n_select=3).preset()["n_select"] == 3
    with pytest.raises(ValueError):
        Config(speed="warp").preset()
    with pytest.raises(ValueError):
        Config(models=["arima2"]).families()
    assert Config(models=[]).families() == []


def test_decision_log_scopes_and_warnings():
    log = DecisionLog()
    log.add("data", "a", "x")
    log.warn("data", "b", "y", "evidence")
    log.add("profile", "c", "z")
    assert [d.title for d in log.scope("data")] == ["a", "b"]
    assert [d.title for d in log.warnings()] == ["b"]
    assert log.to_dicts()[1]["level"] == "warning"


# ------------------------------------------------------------------ frequency
@pytest.mark.parametrize("alias,unit,cycles", [("D", "day", {7.0}), ("h", "hour", {24.0, 168.0}), ("MS", "month", {12.0}),
                                                ("QS", "quarter", {4.0}), ("W", "week", set())])
def test_freq_info(alias, unit, cycles):
    fi = freq_info(alias)
    assert fi.unit == unit
    assert cycles <= {round(p, 3) for _, p in fi.cycles}
    assert fi.default_horizon >= 1


def test_alias_from_index_regular_and_gappy():
    idx = pd.date_range("2021-01-01", periods=30, freq="D")
    assert alias_from_index(idx)[0] == "D"
    gappy = idx.delete([5, 6, 20])
    assert alias_from_index(gappy)[0] == "D"
    month = pd.date_range("2015-01-01", periods=36, freq="MS")
    assert alias_from_index(month)[0] == "MS"


# ------------------------------------------------------------------ data preparation
def _prep(data, **kw):
    log = DecisionLog()
    return prepare(data, Config(verbose=False, **kw), log, "date", "amount"), log


def test_prepare_requires_agg_for_duplicates():
    df = pd.DataFrame({"date": ["2021-01-01"] * 2 + ["2021-01-02", "2021-01-03"], "amount": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="agg"):
        _prep(df)
    prep, log = _prep(df, agg="sum")
    assert prep.y.iloc[0] == 3 and len(prep.y) == 3
    assert any("Aggregation" in d.title for d in log.scope("data"))


def test_prepare_fills_gaps_with_zero_for_sums_and_interpolates_otherwise():
    df = pd.DataFrame({"date": pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-04", "2021-01-05"] * 2),
                       "amount": [10, 10, 10, 10] * 2})
    prep, _ = _prep(df, agg="sum")
    assert prep.y["2021-01-03"] == 0.0
    prep2, _ = _prep(df, agg="mean")
    assert prep2.y["2021-01-03"] == pytest.approx(10.0)


def test_prepare_drops_unreadable_timestamps_and_logs_it():
    df = pd.DataFrame({"date": ["2021-01-01", "not a date", "2021-01-02", "2021-01-03"], "amount": [1, 2, 3, 4]})
    prep, log = _prep(df)
    assert len(prep.y) == 3
    assert "1 rows had unreadable" in log.scope("data")[0].evidence


def test_prepare_rejects_bad_input():
    with pytest.raises(TypeError):
        prepare([1, 2, 3], Config(), DecisionLog())
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({"a": [1]}), Config(), DecisionLog())


def test_check_last_period_drops_a_half_day_and_keeps_a_normal_one():
    idx = pd.date_range("2021-01-01", periods=120, freq="D")
    y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(120) / 7), index=idx)
    ok = check_last_period(y, 7, Config(), DecisionLog())
    assert len(ok) == 120
    y2 = y.copy()
    y2.iloc[-1] = 5.0
    log = DecisionLog()
    cut = check_last_period(y2, 7, Config(), log)
    assert len(cut) == 119 and log.warnings()
    assert len(check_last_period(y2, 7, Config(last_period="keep"), DecisionLog())) == 120


# ------------------------------------------------------------------ transforms
@pytest.mark.parametrize("t", [Transform("log", 0.0, 1.0), Transform("boxcox", 0.5, 0.0), Transform("none")])
def test_transform_round_trip(t):
    y = np.array([0.0, 1.5, 10.0, 250.0])
    assert np.allclose(t.inverse(t.forward(y)), y)


def test_transform_clips_negative_when_nonnegative():
    t = Transform("boxcox", 0.5, 0.0, nonnegative=True)
    assert t.inverse(np.array([-5.0]))[0] >= 0


def test_guerrero_and_choice():
    rng = np.random.default_rng(0)
    level = np.repeat(np.linspace(10, 1000, 60), 7)
    multiplicative = level * rng.lognormal(0, 0.15, len(level))
    additive = 200 + rng.normal(0, 5, 420)
    assert guerrero_lambda(multiplicative, 7) < 0.5
    assert guerrero_lambda(additive, 7) > 0.85
    assert choose_transform(multiplicative, 7, "auto", True)[0].kind in ("log", "boxcox")
    assert choose_transform(additive, 7, "auto", True)[0].kind == "none"
    t, why = choose_transform(np.array([-1.0, 2.0, 3.0] * 10), 3, "auto", False)
    assert t.kind == "none" and "negative" in why


# ------------------------------------------------------------------ evaluation plan
def test_make_plan_order_and_no_overlap():
    pl = make_plan(T=700, H=14, n_tune=3, n_select=8, n_test=2, min_train=30)
    assert (len(pl.tune), len(pl.select), len(pl.test)) == (3, 8, 2)
    allo = pl.tune + pl.select + pl.test
    assert allo == sorted(allo)
    assert all(b - a >= 14 for a, b in zip(allo, allo[1:]))          # windows do not overlap
    assert allo[-1] + 14 <= 699                                       # last window ends inside the data
    assert allo[0] + 1 >= 30


def test_make_plan_short_history_and_failure():
    pl = make_plan(T=40, H=12, n_tune=3, n_select=8, n_test=2, min_train=30)
    assert len(pl.select) >= 1 and len(pl.test) == 1 and pl.tune == []
    with pytest.raises(ValueError):
        make_plan(T=20, H=12, n_tune=1, n_select=1, n_test=1, min_train=30)


# ------------------------------------------------------------------ intervals
def test_conformal_q_is_finite_sample_quantile_and_monotone():
    scores = np.tile(np.arange(1, 11, dtype=float)[:, None], (1, 5))
    q80, q95 = conformal_q(scores, 0.8), conformal_q(scores, 0.95)
    assert (q95 >= q80).all()
    assert q80[0] == 9.0                      # edge horizon pools 2 columns: 20 scores, rank ceil(21*0.8)=17 -> value 9
    assert conformal_q(scores[:2], 0.99)[0] == 2.0   # too few scores: falls back to the maximum


def test_phase_scale_positive_and_reflects_cycle_size():
    t = np.arange(200)
    small = 100 + 1 * np.sin(2 * np.pi * t / 7)
    big = 100 + 30 * np.sin(2 * np.pi * t / 7 + 1) + 5 * (t % 3)
    assert phase_scale(small, 150, 3, 7) < phase_scale(big, 150, 3, 7)
    assert phase_scale(np.ones(200), 150, 3, 7) > 0


# ------------------------------------------------------------------ selection
def test_decide_prefers_simplest_model_in_a_tie():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.9, 1.1, 8)
    scores = {"naive": base * 1.20, "linear": base * 1.00, "lstm": base * 0.995}
    cx = {"naive": 0, "linear": 2, "lstm": 6}
    winner, best, rows = decide(scores, cx, margin=0.02)
    assert best == "lstm" and winner == "linear"
    assert {r["model"]: r["tied"] for r in rows}["naive"] is False


def test_decide_picks_clear_winner():
    scores = {"a": np.full(6, 2.0), "b": np.full(6, 1.0)}
    winner, best, _ = decide(scores, {"a": 0, "b": 5}, margin=0.02)
    assert winner == best == "b"


# ------------------------------------------------------------------ features
def test_origin_block_is_relative_to_recent_level():
    z = np.arange(100, dtype=float)
    spec = make_spec(7, [7], 100, 7)
    rel, base, _ = origin_block(z, np.array([50]), spec)
    assert rel.shape == (1, spec.L)
    assert base[0] == pytest.approx(z[50 - spec.b + 1: 51].mean())
    assert rel[0, 0] == pytest.approx(z[50] - base[0])


def test_linear_and_tree_matrices_shapes_and_targets():
    rng = np.random.default_rng(1)
    z = 10 + rng.normal(size=200)
    spec = make_spec(7, [7], 200, 7)
    origins = np.arange(40, 100)
    X, y, base, names = linear_matrix(z, origins, 3, spec, True)
    assert X.shape == (len(origins), len(names)) and y.shape == (len(origins),)
    assert np.allclose(y, z[origins + 3] - base)
    assert sum(n.startswith("phase_7=") for n in names) == 6            # 7 phases -> 6 dummies
    Xt, yt, hh, _, nt = tree_matrix(z, origins, range(1, 8), spec, True)
    assert Xt.shape == (len(origins) * 7, len(nt)) and nt[-1] == "horizon"
    assert set(hh) == set(range(1, 8))
    Xp, yp, _, _ = linear_matrix(z, origins, 3, spec, False)
    assert yp is None
