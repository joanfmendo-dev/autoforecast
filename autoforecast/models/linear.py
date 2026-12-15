"""Multiple linear regression with L1 / L2 regularisation (Ridge, Lasso, Elastic Net), one model per horizon."""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import enet_path

from ..features import linear_matrix, make_spec
from .base import Model

L1_GRID = {"fast": (0.0, 0.5, 1.0), "balanced": (0.0, 0.2, 0.5, 0.8, 1.0), "thorough": (0.0, 0.2, 0.5, 0.8, 1.0)}
FRACS = np.logspace(-4, 0, 13)[::-1]          # alpha as a fraction of alpha_max, strongest penalty first
ROW_CAP = 2500


def _standardize(X, y):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd, y - y.mean(), mu, sd, y.mean()


def _path(Xs, ys, l1, fracs):
    """Coefficients (len(fracs), p) on standardised data for each penalty fraction."""
    n, p = Xs.shape
    if l1 <= 0:                                        # pure ridge via eigendecomposition
        G = Xs.T @ Xs / n
        w, V = np.linalg.eigh(G)
        b = V.T @ (Xs.T @ ys / n)
        amax = w.max()
        return np.array([V @ (b / (w + f * amax)) for f in fracs])
    amax = np.max(np.abs(Xs.T @ ys)) / (n * l1)
    alphas = np.maximum(amax * np.asarray(fracs), 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, coefs, _ = enet_path(Xs, ys, l1_ratio=l1, alphas=alphas, max_iter=3000, tol=1e-4)
    return coefs.T


class LinearReg(Model):
    family = "linear"
    name = "linear"
    label = "Regularised linear (Ridge / Lasso / Elastic Net)"
    complexity = 2

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        self.spec = make_spec(ctx.p_main, ctx.periods, ctx.T, ctx.H)
        self.coefs = None
        self.feature_names = None
        self.tune_table = None

    def min_obs(self):
        return self.spec.L + 3 * self.ctx.H + 10

    def _rows(self, o, h):
        first = self.spec.L - 1
        last = o - h
        lo = max(first, last - ROW_CAP + 1)
        return np.arange(lo, last + 1)

    def _design(self, o, h):
        rows = self._rows(o, h)
        X, y, _, names = linear_matrix(self.ctx.z, rows, h, self.spec, True)
        return X, y, names

    def tune(self, tune_origins):
        ctx = self.ctx
        t0 = time.time()
        hs = sorted({int(round(x)) for x in np.linspace(1, ctx.H, 5)})
        grid = L1_GRID[ctx.cfg.speed]
        table = np.zeros((len(grid), len(FRACS)))
        for gi, l1 in enumerate(grid):
            for o in tune_origins:
                err = np.zeros(len(FRACS))
                for h in hs:
                    X, y, _ = self._design(o, h)
                    Xs, ys, mu, sd, ym = _standardize(X, y)
                    C = _path(Xs, ys, l1, FRACS)
                    xo, _, base, _ = linear_matrix(ctx.z, np.array([o]), h, self.spec, False)
                    pred = ((xo - mu) / sd) @ C.T + ym                    # (1, n_fracs) relative to base
                    zhat = pred[0] + base[0]
                    yhat = ctx.to_y(zhat)
                    actual = ctx.y[o + h]
                    err += np.abs(actual - yhat) / ctx.scale_at(o)
                table[gi] += err / len(hs)
        table /= max(1, len(tune_origins))
        gi, fi = np.unravel_index(np.argmin(table), table.shape)
        self.params = dict(l1_ratio=float(grid[gi]), alpha_frac=float(FRACS[fi]))
        self.tune_table = dict(l1=list(grid), fracs=list(FRACS), mase=table)
        self.trials = [dict(number=i * len(FRACS) + j, value=float(table[i, j]), state="COMPLETE",
                            params=dict(l1_ratio=float(grid[i]), alpha_frac=float(FRACS[j])))
                       for i in range(len(grid)) for j in range(len(FRACS))]
        self.tune_seconds += time.time() - t0

    def fit(self, o):
        ctx = self.ctx
        l1, fr = self.params["l1_ratio"], self.params["alpha_frac"]
        self.models = []
        for h in range(1, ctx.H + 1):
            X, y, names = self._design(o, h)
            Xs, ys, mu, sd, ym = _standardize(X, y)
            C = _path(Xs, ys, l1, [f for f in FRACS if f >= fr * (1 - 1e-9)])[-1]   # warm-started path ends at fr
            self.models.append((C, mu, sd, ym))
            if h == 1:
                self.feature_names = names
        self.o = o
        self.last_fit_o = o

    def predict(self):
        ctx = self.ctx
        out = np.zeros(ctx.H)
        for h in range(1, ctx.H + 1):
            C, mu, sd, ym = self.models[h - 1]
            xo, _, base, _ = linear_matrix(ctx.z, np.array([self.o]), h, self.spec, False)
            out[h - 1] = (((xo - mu) / sd) @ C + ym)[0] + base[0]
        return out

    def describe(self):
        l1 = self.params.get("l1_ratio")
        kind = "Ridge (L2)" if l1 == 0 else "Lasso (L1)" if l1 == 1 else f"Elastic Net (l1_ratio={l1:g})"
        return f"{kind}, penalty = {self.params.get('alpha_frac'):.2g} x alpha_max, {self.spec.L} lags"

    def explain(self, fig_dir):
        out = []
        H = self.ctx.H
        names = self.feature_names
        # aggregate standardized |coef| by group, for h=1 and h=H
        def group(n):
            if n.startswith("lag_"):
                return "recent lags"
            if n.startswith("same_phase"):
                return "same-phase lags (" + n.split("_")[2] + ")"
            if n.startswith("phase_"):
                return "phase dummies (" + n.split("_")[1].split("=")[0] + ")"
            if n.startswith(("sin", "cos")):
                return "Fourier terms (" + n.split("_")[1] + ")"
            return n
        groups = sorted({group(n) for n in names})
        rows = {}
        for h in sorted({1, max(1, H // 2), H}):
            C = self.models[h - 1][0]
            tot = np.abs(C).sum() + 1e-12
            rows[f"h={h}"] = [float(sum(abs(C[i]) for i, n in enumerate(names) if group(n) == g) / tot) for g in groups]
        import pandas as pd
        share = pd.DataFrame(rows, index=groups)
        out.append(dict(kind="table", title="Share of total |standardised coefficient| by feature group",
                        df=share.sort_values(share.columns[0], ascending=False).round(3)))
        nz = [int((np.abs(self.models[h][0]) > 1e-10).sum()) for h in range(H)]
        out.append(dict(kind="text", text=f"Non-zero coefficients per horizon: min {min(nz)}, median {int(np.median(nz))}, "
                                         f"max {max(nz)} of {len(names)} features."))
        h1 = self.models[0][0]
        order = np.argsort(-np.abs(h1))[:15]
        out.append(dict(kind="bar", title="Largest standardised coefficients, horizon 1",
                        labels=[names[i] for i in order], values=[float(h1[i]) for i in order], signed=True))
        if self.tune_table:
            tt = self.tune_table
            out.append(dict(kind="lines", title="Tuning: MASE vs penalty strength",
                            x=[float(f) for f in tt["fracs"]], xlabel="penalty (fraction of alpha_max, log scale)",
                            ylabel="MASE (tuning origins)", logx=True,
                            series={("Ridge" if l1 == 0 else "Lasso" if l1 == 1 else f"l1_ratio={l1:g}"): list(tt["mase"][i])
                                    for i, l1 in enumerate(tt["l1"])}))
        return out
