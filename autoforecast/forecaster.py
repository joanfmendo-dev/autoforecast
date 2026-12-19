"""AutoForecaster: profile -> tune -> rolling-origin backtest -> select -> forecast with intervals -> report."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import __version__
from .backtest import Plan, make_plan
from .config import Config
from .context import Context
from .data import check_last_period, prepare
from .decisions import DecisionLog
from .intervals import conformal_q, scale_matrix
from .models.baselines import Naive, SeasonalNaive
from .profile import find_regime_start, profile_series
from .selection import decide

FAMILY_ORDER = ["linear", "lightgbm", "sarima", "prophet", "lstm"]


def _model_class(fam):
    if fam == "linear":
        from .models.linear import LinearReg as C
    elif fam == "lightgbm":
        from .models.lightgbm_model import LightGBM as C
    elif fam == "sarima":
        from .models.sarima import SARIMA as C
    elif fam == "prophet":
        from .models.prophet_model import ProphetModel as C
    elif fam == "lstm":
        from .models.lstm import LSTMModel as C
    else:
        raise ValueError(fam)
    return C


@dataclass
class Result:
    forecast: pd.DataFrame
    leaderboard: pd.DataFrame
    winner: str
    decisions: DecisionLog
    cfg: Config
    ctx: Context
    plan: Plan
    history: pd.Series
    models: Dict[str, object] = field(default_factory=dict)
    preds: Dict[str, np.ndarray] = field(default_factory=dict)     # name -> (n_backtest_origins, H) original scale
    tie_rows: list = field(default_factory=list)
    coverage: pd.DataFrame = None
    per_horizon: pd.DataFrame = None
    timings: Dict[str, float] = field(default_factory=dict)
    explanations: Dict[str, list] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)
    raw_index: tuple = ()
    raw_head: Optional[pd.DataFrame] = None     # first rows of the input exactly as received
    n_raw_rows: int = 0

    def save_report(self, out_dir, filename="report.md"):
        from .report import write_report
        return write_report(self, out_dir, filename)

    def model_forecasts(self, names=None) -> pd.DataFrame:
        """Forecast of every fitted model (not only the winner) from the last observation, original scale."""
        ctx, T = self.ctx, self.ctx.T
        cols = {}
        for k, m in self.models.items():
            if names is not None and k not in names:
                continue
            m.fit(T - 1)
            cols[k] = ctx.to_y(np.asarray(m.predict(), float))
        return pd.DataFrame(cols, index=self.forecast.index)

    def summary(self) -> str:
        r = self.leaderboard.iloc[0]
        return (f"Winner: {self.winner} | test MASE {r['test_mase']:.3f} "
                f"(best naive {self.leaderboard[self.leaderboard.family == 'naive']['test_mase'].min():.3f}) "
                f"| total {self.timings.get('total', 0):.0f}s")


class AutoForecaster:
    def __init__(self, config: Optional[Config] = None, **kwargs):
        self.cfg = config or Config(**kwargs)

    def _say(self, msg):
        if self.cfg.verbose:
            print(msg, flush=True)

    def fit(self, data, date_col: Optional[str] = None, value_col: Optional[str] = None) -> Result:
        cfg, t_start = self.cfg, time.time()
        log = DecisionLog()
        preset = cfg.preset()
        fams = cfg.families()

        # ---------------- data ----------------------------------------------------------------
        try:
            if isinstance(data, pd.DataFrame):
                raw_head = data[[c for c in (date_col, value_col) if c is not None]].head(6).copy()
            else:
                raw_head = pd.Series(data).head(6).rename_axis("timestamp").to_frame("value")
        except Exception:
            raw_head = None
        prep = prepare(data, cfg, log, date_col, value_col)
        y, info, freq = prep.y, prep.info, prep.freq
        raw_range = (y.index[0], y.index[-1], len(y))
        nat = [p for _, p in info.cycles if p >= 2]
        y = check_last_period(y, int(round(nat[0])) if nat else 1, cfg, log)

        nonneg_guess = bool(y.min() >= 0) if cfg.nonnegative is None else bool(cfg.nonnegative)
        h = cfg.history
        if h == "all":
            log.add("data", "History window", "all data kept", "history='all'")
        elif isinstance(h, (int, np.integer)):
            y = y.iloc[-int(h):]
            log.add("data", "History window", f"last {int(h)} observations", "user setting")
        elif h != "auto":
            cut = y.index[-1] - pd.Timedelta(h)
            y = y[y.index >= cut]
            log.add("data", "History window", f"last {h}", "user setting")
        elif nonneg_guess:
            start = find_regime_start(y, info.level_block, cfg.regime_ratio, log)
            y = y.iloc[start:]
        else:
            log.add("data", "History window", "all data kept", "series has negative values; regime scan needs a positive level")

        T = len(y)
        H = cfg.horizon or info.default_horizon
        log.add("config", "Horizon", f"{H} steps ({freq})", "user setting" if cfg.horizon else
                f"default for {info.unit} data", "")
        if T < max(30, 2 * H + 10):
            raise ValueError(f"Only {T} usable observations for horizon {H}; need at least {max(30, 2 * H + 10)}.")

        # ---------------- profile on the design window ----------------------------------------------------
        pre = make_plan(T, H, preset["n_tune"], preset["n_select"], preset["n_test"], min_train=30)
        design_end = T - H * len(pre.test)
        prof = profile_series(y.iloc[:design_end], info, cfg, log)
        transform = prof.transform
        z = transform.forward(y.to_numpy())
        periods = [p.period for p in prof.confirmed][:3]
        p_main = periods[0] if periods else None
        m_scale = int(round(p_main)) if (p_main and T >= 3 * p_main and p_main >= 2) else 1
        min_train = int(max(30, 2 * (p_main or 1) + 10))
        plan = make_plan(T, H, preset["n_tune"], preset["n_select"], preset["n_test"], min_train=min_train)
        log.add("evaluation", "Rolling origins",
                f"{len(plan.tune)} tuning + {len(plan.select)} selection + {len(plan.test)} test windows of {H} steps",
                f"history {T} observations, earliest origin has {plan.backtest[0] + 1 if not plan.tune else plan.tune[0] + 1}",
                "windows do not overlap; tuning < selection < test in time, so the test windows stay untouched until the end",
                "k-fold CV (leaks the future)")
        if len(plan.select) < preset["n_select"] or len(plan.test) < preset["n_test"]:
            log.warn("evaluation", "Short history", "fewer evaluation windows than the preset asks for",
                     f"got {len(plan.tune)}/{len(plan.select)}/{len(plan.test)} (tune/select/test)",
                     "windows are reduced so every origin keeps the minimum training length")

        ctx = Context(cfg=cfg, preset=preset, log=log, y=y.to_numpy(float), z=z, index=y.index, freq=freq, info=info,
                      profile=prof, H=H, periods=periods, transform=transform, seed=cfg.seed, m_scale=m_scale)
        ctx.plan = plan
        ctx.plan_first_origin = plan.backtest[0]

        # ---------------- models ---------------------------------------------------------------------------------
        models: List = [Naive(ctx)]
        for p in periods:
            if p >= 2 and T >= 3 * p:
                models.append(SeasonalNaive(ctx, dict(period=p)))
        run = {m.name: m for m in models}
        preds: Dict[str, np.ndarray] = {}
        skipped: Dict[str, str] = {}
        timings: Dict[str, float] = {}

        def backtest(m):
            t0 = time.time()
            out = []
            for o in plan.backtest:
                m.fit(o)
                out.append(ctx.to_y(np.asarray(m.predict(), float)))
            m.fit_seconds = time.time() - t0
            return np.array(out)

        for m in models:
            preds[m.name] = backtest(m)

        elapsed = lambda: time.time() - t_start
        for fam in [f for f in FAMILY_ORDER if f in fams]:
            if cfg.time_budget_s and elapsed() > cfg.time_budget_s:
                skipped[fam] = f"time budget of {cfg.time_budget_s:g}s reached before it started"
                log.warn("search", f"{fam} skipped", "not run", skipped[fam])
                continue
            t0 = time.time()
            try:
                m = _model_class(fam)(ctx)
            except ImportError as e:
                skipped[fam] = f"package not installed ({e.name})"
                log.warn("search", f"{fam} skipped", "not run", skipped[fam],
                         "install PyTorch (pip install torch)")
                continue
            first = plan.tune[0] if plan.tune else plan.backtest[0]
            if m.min_obs() > first + 1:
                skipped[fam] = f"needs {m.min_obs()} observations at the earliest origin, only {first + 1} available"
                log.warn("search", f"{fam} skipped", "not run", skipped[fam])
                continue
            try:
                self._say(f"[{fam}] tuning ...")
                if plan.tune or fam == "sarima":
                    m.tune(plan.tune)
                else:
                    log.add(fam, "Tuning", "defaults used", "history too short for separate tuning windows")
                self._say(f"[{fam}] backtesting {len(plan.backtest)} origins ...")
                preds[m.name] = backtest(m)
                run[m.name] = m
                timings[fam] = time.time() - t0
                m.total_seconds = timings[fam]
                log.add(fam, "Final configuration", m.describe(), f"{timings[fam]:.1f}s total ({m.tune_seconds:.1f}s tuning)")
            except Exception as e:  # a failing family must not kill the run
                skipped[fam] = f"failed: {type(e).__name__}: {e}"
                log.warn("search", f"{fam} failed", "excluded from the comparison", skipped[fam])

        # ---------------- scoring ---------------------------------------------------------------------------------
        n_sel = len(plan.select)
        actual = np.array([ctx.y[o + 1: o + 1 + H] for o in plan.backtest])
        scale = np.array([ctx.scale_at(o) for o in plan.backtest])

        def mase_vec(P):
            return np.mean(np.abs(P - actual), axis=1) / scale

        real = [k for k in preds if run[k].family != "naive"]
        sel_mean = {k: mase_vec(preds[k])[:n_sel].mean() for k in real}
        if len(real) >= 2:
            top = sorted(sel_mean, key=sel_mean.get)[:3]
            preds["ensemble"] = np.mean([preds[k] for k in top], axis=0)
            ens_members = top
            log.add("search", "Ensemble candidate", "mean of " + ", ".join(top),
                    "built from the 3 best families on the selection windows only",
                    "an average of diverse models is often more stable than any one of them")
        else:
            ens_members = []
        fam_of = {k: (run[k].family if k in run else "ensemble") for k in preds}
        label_of = {k: (run[k].label if k in run else "Ensemble (mean of top 3)") for k in preds}
        cx = {k: (run[k].complexity if k in run else 7) for k in preds}
        mv = {k: mase_vec(preds[k]) for k in preds}
        sel_scores = {k: v[:n_sel] for k, v in mv.items()}
        winner, best_raw, tie_rows = decide(sel_scores, cx, cfg.tie_margin)
        log.add("selection", "Winner", f"{winner} ({label_of[winner]})",
                f"lowest selection MASE: {best_raw} ({np.mean(sel_scores[best_raw]):.3f}); "
                f"winner's selection MASE {np.mean(sel_scores[winner]):.3f}",
                f"models within {cfg.tie_margin:.0%} of the best, or statistically indistinguishable (paired t-test p>=0.10 and gap<{5 * cfg.tie_margin:.0%}), "
                "form a tie; the simplest of them wins",
                "choose by raw minimum")
        if fam_of[winner] == "naive":
            log.warn("selection", "No model beats the naive benchmark", f"{winner} selected",
                     "the series may be too noisy or too short for the learned models to add value")

        rows = []
        for k in preds:
            P = preds[k]
            ts = slice(n_sel, None)
            err = (P[ts] - actual[ts])
            rows.append(dict(model=k, family=fam_of[k], description=(run[k].describe() if k in run else "+".join(ens_members)),
                             select_mase=float(np.mean(sel_scores[k])), test_mase=float(np.mean(mv[k][n_sel:])),
                             test_mae=float(np.mean(np.abs(err))), test_rmse=float(np.sqrt(np.mean(err ** 2))),
                             test_bias=float(np.mean(err)),
                             fit_s=float(getattr(run.get(k), "fit_seconds", np.nan)) if k in run else np.nan,
                             tune_s=float(getattr(run.get(k), "tune_seconds", 0.0)) if k in run else np.nan,
                             complexity=cx[k], tied_with_best=bool([r for r in tie_rows if r["model"] == k][0]["tied"]),
                             is_winner=k == winner))
        lb = pd.DataFrame(rows).sort_values("select_mase").reset_index(drop=True)

        naive_best = lb[lb.family == "naive"].sort_values("select_mase").iloc[0]
        wrow = lb[lb.model == winner].iloc[0]
        log.add("selection", "Untouched test windows", f"winner MASE {wrow.test_mase:.3f} vs best naive {naive_best.test_mase:.3f}",
                "winner was chosen without seeing these windows",
                "the test score is the honest estimate of out-of-sample accuracy")

        # per-horizon error of the winner and best naive
        ph = pd.DataFrame({"horizon": np.arange(1, H + 1)})
        for k in {winner, naive_best.model}:
            ph[k] = np.mean(np.abs(preds[k] - actual) / scale[:, None], axis=0)

        # ---------------- final fit + forecast -----------------------------------------------------------------------
        self._say(f"[final] refitting {winner} on all {T} observations ...")
        members = ens_members if winner == "ensemble" else [winner]
        fc = []
        for k in members:
            run[k].fit(T - 1)
            fc.append(ctx.to_y(np.asarray(run[k].predict(), float)))
        point = np.mean(fc, axis=0)

        # ---------------- intervals -------------------------------------------------------------------------------------
        sel_o, test_o = plan.select, plan.test
        S_sel = scale_matrix(ctx.y, sel_o, H, m_scale)
        S_test = scale_matrix(ctx.y, test_o, H, m_scale)
        S_fin = scale_matrix(ctx.y, [T - 1], H, m_scale)[0]
        E_sel = np.abs(preds[winner][:n_sel] - actual[:n_sel]) / S_sel
        E_test = np.abs(preds[winner][n_sel:] - actual[n_sel:]) / S_test
        fidx = pd.date_range(start=y.index[-1], periods=H + 1, freq=freq)[1:]
        out = pd.DataFrame({"forecast": point}, index=fidx)
        cov_rows = []
        for lev in cfg.interval_levels:
            q = conformal_q(E_sel, lev)
            lo, hi = point - q * S_fin, point + q * S_fin
            if transform.nonnegative or prof.nonnegative:
                lo = np.maximum(lo, 0.0)
            tag = f"{int(round(lev * 100))}"
            out[f"lo_{tag}"], out[f"hi_{tag}"] = lo, hi
            tlo = preds[winner][n_sel:] - q * S_test
            thi = preds[winner][n_sel:] + q * S_test
            hit = (actual[n_sel:] >= tlo) & (actual[n_sel:] <= thi)
            cov_rows.append(dict(level=lev, test_coverage=float(hit.mean()), n_points=int(hit.size),
                                 scores_used=int(E_sel.size), mean_width_test=float(np.mean(thi - tlo))))
        cov = pd.DataFrame(cov_rows)
        log.add("intervals", "Prediction intervals", f"levels {', '.join(f'{l:.0%}' for l in cfg.interval_levels)}",
                f"{E_sel.size} normalised backtest errors per level (pooled over neighbouring horizons)",
                "split-conformal: band = forecast +/- q x seasonal-change scale, q = finite-sample quantile of |error|/scale",
                "Gaussian intervals from model residuals (assume correct model and normal errors)")
        for _, r in cov.iterrows():
            if r.test_coverage < r.level - 0.15:
                log.warn("intervals", f"{r.level:.0%} band under-covers on the test windows",
                         f"observed {r.test_coverage:.0%}", f"only {int(r.n_points)} test points; read with caution")

        explanations = {}
        for k, m in run.items():
            try:
                explanations[k] = m.explain(None)
            except Exception as e:
                explanations[k] = [dict(kind="text", text=f"(explanation unavailable: {type(e).__name__}: {e})")]

        timings["total"] = time.time() - t_start
        res = Result(forecast=out, leaderboard=lb, winner=winner, decisions=log, cfg=cfg, ctx=ctx, plan=plan,
                     history=y, models=run, preds=preds, tie_rows=tie_rows, coverage=cov, per_horizon=ph,
                     timings=timings, explanations=explanations, skipped=skipped, raw_index=raw_range,
                     raw_head=raw_head, n_raw_rows=len(data))
        res.actual = actual
        res.ens_members = ens_members
        res.interval_q = {lev: conformal_q(E_sel, lev) for lev in cfg.interval_levels}
        return res
