"""Prophet with custom seasonalities from the confirmed periods; no external regressors."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from .base import Model

TRAIN_CAP = 2000


class ProphetModel(Model):
    family = "prophet"
    name = "prophet"
    label = "Prophet"
    complexity = 5

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        self.params.setdefault("changepoint_prior_scale", 0.05)
        self.params.setdefault("seasonality_prior_scale", 5.0)
        self.params.setdefault("seasonality_mode", "additive")
        self.flat = ctx.profile.trend_strength < 0.05
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)

    def min_obs(self):
        return max(30, int(2 * (self.ctx.p_main or 1)) + 10)

    def tune(self, tune_origins):
        pos = bool(self.ctx.z.min() > 0)
        modes = ["additive", "multiplicative"] if pos else ["additive"]

        def space(t):
            return dict(changepoint_prior_scale=t.suggest_float("changepoint_prior_scale", 0.001, 0.5, log=True),
                        seasonality_prior_scale=t.suggest_float("seasonality_prior_scale", 0.01, 10.0, log=True),
                        seasonality_mode=t.suggest_categorical("seasonality_mode", modes))
        best, _ = self.search(space, tune_origins, self.ctx.preset["prophet_trials"], default=dict(self.params))
        self.params = best

    def _df(self, lo, hi):
        return pd.DataFrame({"ds": self.ctx.index[lo:hi], "y": self.ctx.z[lo:hi]})

    def fit(self, o):
        from prophet import Prophet
        for nm in ("cmdstanpy", "prophet"):
            lg = logging.getLogger(nm)
            lg.setLevel(logging.CRITICAL)
            lg.disabled = True
        ctx = self.ctx
        lo = max(0, o + 1 - TRAIN_CAP)
        p = self.params
        m = Prophet(growth="flat" if self.flat else "linear", yearly_seasonality=False, weekly_seasonality=False,
                    daily_seasonality=False, seasonality_mode=p["seasonality_mode"],
                    changepoint_prior_scale=p["changepoint_prior_scale"],
                    seasonality_prior_scale=p["seasonality_prior_scale"], uncertainty_samples=0)
        n_train = o + 1 - lo
        self.used = []
        for per in ctx.periods[:3]:
            days = per * ctx.info.step_days
            if per < 2 or n_train < 2 * per:
                continue
            order = int(min(10 if days > 300 else 6 if days > 20 else 4, max(1, per // 2)))
            m.add_seasonality(name=f"p{per:g}", period=days, fourier_order=order)
            self.used.append((per, days, order))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(self._df(lo, o + 1))
        self.m = m
        self.o = o
        self.lo = lo
        self.last_fit_o = o

    def predict(self):
        ctx = self.ctx
        fut = pd.DataFrame({"ds": ctx.future_index(self.o, ctx.H)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.m.predict(fut)["yhat"].to_numpy()

    def describe(self):
        p = self.params
        return (f"{'flat' if self.flat else 'linear'} trend, {p['seasonality_mode']} seasonality, "
                f"changepoint prior {p['changepoint_prior_scale']:.3g}, seasonality prior {p['seasonality_prior_scale']:.3g}")

    def explain(self, fig_dir):
        out = []
        hist = self._df(self.lo, self.o + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comp = self.m.predict(hist)
        cols = [c for c in ["trend"] + [f"p{u[0]:g}" for u in self.used] if c in comp]
        var = {c: float(np.var(comp[c])) for c in cols}
        tot = sum(var.values()) + 1e-12
        rows = [dict(component=c, variance_share=var[c] / tot) for c in cols]
        out.append(dict(kind="table", title="Share of fitted variance by component", df=pd.DataFrame(rows).round(3)))
        if self.used:
            out.append(dict(kind="table", title="Seasonalities used", df=pd.DataFrame(
                [dict(period_steps=u[0], period_days=round(u[1], 3), fourier_order=u[2]) for u in self.used])))
        delta = np.abs(np.asarray(self.m.params["delta"]).ravel()) if "delta" in self.m.params else np.array([])
        if delta.size:
            out.append(dict(kind="text", text=f"{int((delta > 0.01).sum())} of {delta.size} candidate changepoints "
                                             f"have a non-negligible rate change (|delta| > 0.01)."))
        if self.trials:
            out.append(dict(kind="trials", trials=self.trials))
        return out
