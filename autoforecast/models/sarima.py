"""SARIMA via statsforecast (fast C-like ARIMA). Orders chosen by unit-root tests + stepwise AICc search,
the top candidates are then compared by rolling-origin error."""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy import stats

from .base import Model

TRAIN_CAP = 1500
SEARCH_CAP = 900


def _fourier(t, periods, K):
    cols = []
    for p, k in zip(periods, K):
        for j in range(1, k + 1):
            cols += [np.sin(2 * np.pi * j * t / p), np.cos(2 * np.pi * j * t / p)]
    return np.column_stack(cols) if cols else None


def _kpss_d(x, maxd=2):
    from statsmodels.tsa.stattools import kpss
    d = 0
    for _ in range(maxd + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = kpss(x, regression="c", nlags="auto")[1]
        except Exception:
            break
        if p >= 0.05 or d == maxd:
            break
        x = np.diff(x)
        d += 1
    return d


def acf_pacf_orders(w, S, pmax=5, qmax=5, Pmax=2, Qmax=2):
    """Box-Jenkins identification on a (differenced) series.

    p = last significant PACF lag among 1..pmax, q = last significant ACF lag among 1..qmax; the seasonal orders look
    at lags S, 2S, ... in the same way. Significance band is +-1.96/sqrt(n)."""
    from statsmodels.tsa.stattools import acf, pacf
    n = len(w)
    nlags = int(min(max(3 * S, 20) if S > 1 else 20, n // 2 - 1))
    a = acf(w, nlags=nlags, fft=True)
    pa = pacf(w, nlags=nlags, method="ywm")
    band = 1.96 / np.sqrt(n)

    def last_sig(vals, upto):
        sig = [k for k in range(1, min(upto, len(vals) - 1) + 1) if abs(vals[k]) > band]
        return max(sig) if sig else 0

    p = last_sig(pa, pmax)
    q = last_sig(a, qmax)
    P = Q = 0
    if S > 1:
        P = sum(1 for k in range(1, Pmax + 1) if k * S < len(pa) and abs(pa[k * S]) > band)
        Q = sum(1 for k in range(1, Qmax + 1) if k * S < len(a) and abs(a[k * S]) > band)
    return dict(p=p, q=q, P=P, Q=Q, acf=a, pacf=pa, band=band, nlags=nlags)


class SARIMA(Model):
    family = "sarima"
    name = "sarima"
    label = "SARIMA (statsforecast)"
    complexity = 3

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        ps = [p for p in ctx.periods if 2 <= round(p)]
        small = [p for p in ps if round(p) <= 24]
        self.S = int(round(small[0])) if small else 1
        self.fourier_p = [p for p in ps[:3] if not (small and p == small[0])]
        self.K = [int(min(4 if p < 100 else 3, p // 2)) for p in self.fourier_p]
        self.candidates = []
        self.ident = None
        self.diag = None
        self.sel_notes = {}

    def min_obs(self):
        return max(30, 3 * self.S + 10)

    def _xreg(self, positions):
        return _fourier(np.asarray(positions, dtype=float), self.fourier_p, self.K)

    def _model(self, order, sorder):
        from statsforecast.models import ARIMA
        d = order[1] + (sorder[1] if self.S > 1 else 0)
        return ARIMA(order=tuple(order), season_length=self.S, seasonal_order=tuple(sorder) if self.S > 1 else (0, 0, 0),
                     include_mean=(d == 0), include_drift=False)

    def _fit_raw(self, z, pos0, order, sorder):
        m = self._model(order, sorder)
        X = self._xreg(np.arange(pos0, pos0 + len(z)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(z, X=X)
        return m

    def _aicc(self, m):
        a = m.model_.get("aicc", np.inf)
        return float(a) if np.isfinite(a) else np.inf

    def tune(self, tune_origins):
        ctx, t0 = self.ctx, time.time()
        o0 = tune_origins[0] if tune_origins else ctx.plan_first_origin
        z = ctx.z[max(0, o0 + 1 - SEARCH_CAP): o0 + 1]
        pos0 = max(0, o0 + 1 - SEARCH_CAP)
        # --- differencing orders ---------------------------------------------------------------
        D = 0
        if self.S > 1:
            ps = [p for p in ctx.profile.confirmed if round(p.period) == self.S]
            fs = ps[0].strength if ps else 0.0
            D = 1 if (fs > 0.64 and len(z) >= 3 * self.S) else 0
        zz = z
        if D:
            zz = z[self.S:] - z[:-self.S]
        d = _kpss_d(zz)
        while d + D > 2:
            d -= 1
        w = np.diff(zz, n=d) if d else zz
        try:
            self.ident = acf_pacf_orders(w, self.S)
            self.ident["raw"] = acf_pacf_orders(z - z.mean(), self.S)
        except Exception:
            self.ident = None
        self.sel_notes = dict(D=D, d=d, S=self.S, fourier=[f"{p:g} (K={k})" for p, k in zip(self.fourier_p, self.K)])
        ctx.log.add("sarima", "Differencing", f"d={d}, D={D}, seasonal length S={self.S}",
                    f"seasonal strength {fs:.2f}" if self.S > 1 and ps else "no seasonal ARIMA part",
                    "D=1 if seasonal strength > 0.64; d by KPSS (alpha 0.05) on the seasonally differenced series; d+D <= 2",
                    "ADF test, no differencing")
        if self.fourier_p:
            ctx.log.add("sarima", "Long / secondary periods", ", ".join(self.sel_notes["fourier"]),
                        "ARIMA cannot hold seasons longer than 24 steps natively",
                        "periods > 24 (or secondary periods) enter as Fourier regressors with ARIMA errors")
        # --- stepwise search ----------------------------------------------------------------------
        seasonal = self.S > 1
        pmax, qmax, Pmax, Qmax = 5, 5, 2, 2
        seen = {}

        def evaluate(c):
            if c in seen or len(seen) >= ctx.preset["sarima_max_fits"]:
                return seen.get(c, np.inf)
            p, q, P, Q = c
            try:
                m = self._fit_raw(z, pos0, (p, d, q), (P, D, Q))
                a = self._aicc(m)
            except Exception:
                a = np.inf
            seen[c] = a
            return a

        seeds = [(2, 2, 1, 1), (0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)] if seasonal else [(2, 2, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)]
        if self.ident:
            idn = self.ident
            guess = (min(idn["p"], pmax), min(idn["q"], qmax), min(idn["P"], Pmax) if seasonal else 0,
                     min(idn["Q"], Qmax) if seasonal else 0)
            seeds = [guess] + [x for x in seeds if x != guess]
            ctx.log.add("sarima", "ACF / PACF identification",
                        f"starting guess p={guess[0]}, q={guess[1]}" + (f", P={guess[2]}, Q={guess[3]}" if seasonal else ""),
                        f"last significant PACF lag -> p, last significant ACF lag -> q"
                        + (f"; seasonal lags {self.S}, {2 * self.S} -> P, Q" if seasonal else "")
                        + f" (band +-{idn['band']:.3f})",
                        "Box-Jenkins rules on the differenced series; the guess is only the first candidate, "
                        "the stepwise search then explores its neighbours",
                        "fixed generic seeds only")
        for s in seeds:
            evaluate(s)
        improved = True
        while improved and len(seen) < ctx.preset["sarima_max_fits"]:
            improved = False
            cur = min(seen, key=seen.get)
            p, q, P, Q = cur
            nbrs = [(p + 1, q, P, Q), (p - 1, q, P, Q), (p, q + 1, P, Q), (p, q - 1, P, Q),
                    (p + 1, q + 1, P, Q), (p - 1, q - 1, P, Q)]
            if seasonal:
                nbrs += [(p, q, P + 1, Q), (p, q, P - 1, Q), (p, q, P, Q + 1), (p, q, P, Q - 1)]
            for c in nbrs:
                if min(c) < 0 or c[0] > pmax or c[1] > qmax or c[2] > Pmax or c[3] > Qmax or c in seen:
                    continue
                if evaluate(c) < seen[cur] - 1e-9:
                    improved = True
                if len(seen) >= ctx.preset["sarima_max_fits"]:
                    break
        ranked = sorted((c for c in seen if np.isfinite(seen[c])), key=seen.get)[:3]
        if not ranked:
            raise RuntimeError("no SARIMA candidate could be fitted")
        # --- compare finalists on tuning origins -----------------------------------------------------
        rows = []
        for c in ranked:
            p, q, P, Q = c
            self.params = dict(order=(p, d, q), sorder=(P, D, Q))
            sc = self.score(dict(self.params), tune_origins) if tune_origins else np.nan
            rows.append(dict(order=(p, d, q), seasonal=(P, D, Q, self.S) if seasonal else None,
                             aicc=seen[c], tune_mase=sc))
        self.candidates = rows
        self.n_search_fits = len(seen)
        best = min(rows, key=lambda r: (r["tune_mase"] if np.isfinite(r["tune_mase"]) else r["aicc"]))
        self.params = dict(order=best["order"], sorder=(best["seasonal"][:3] if seasonal else (0, 0, 0)))
        self.trials = [dict(number=i, value=r["tune_mase"], state="COMPLETE", params=dict(order=str(r["order"]))) for i, r in enumerate(rows)]
        ctx.log.add("sarima", "Order search", f"order {best['order']}" + (f" x seasonal {best['seasonal']}" if seasonal else ""),
                    f"{len(seen)} stepwise fits ranked by AICc; top {len(rows)} re-ranked by rolling-origin MASE",
                    "Hyndman-Khandakar stepwise search with fixed d and D; AICc to shortlist, backtest error to decide",
                    "full grid search (too slow), auto-ARIMA on AICc alone")
        self.tune_seconds += time.time() - t0

    def fit(self, o):
        lo = max(0, o + 1 - TRAIN_CAP)
        self.model = self._fit_raw(self.ctx.z[lo:o + 1], lo, self.params["order"], self.params["sorder"])
        self.o = o
        self.last_fit_o = o

    def predict(self):
        H = self.ctx.H
        X = self._xreg(np.arange(self.o + 1, self.o + 1 + H))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(self.model.predict(h=H, X=X)["mean"], dtype=float)

    def describe(self):
        p = self.params
        s = f"ARIMA{p['order']}"
        if self.S > 1:
            s += f" x {tuple(p['sorder'])}[{self.S}]"
        if self.fourier_p:
            s += " + Fourier(" + ", ".join(self.sel_notes["fourier"]) + ")"
        return s

    def explain(self, fig_dir):
        import pandas as pd
        from statsmodels.stats.diagnostic import acorr_ljungbox
        out = []
        if getattr(self, "ident", None):
            idn = self.ident
            k = min(len(idn["acf"]) - 1, 40)
            out.append(dict(kind="bar", title=f"ACF of the stationary series (d={self.sel_notes['d']}, D={self.sel_notes['D']})",
                            labels=[str(j) for j in range(1, k + 1)], values=[float(v) for v in idn["acf"][1:k + 1]],
                            signed=True, band=float(idn["band"]), vertical=True))
            out.append(dict(kind="bar", title="PACF of the stationary series",
                            labels=[str(j) for j in range(1, k + 1)], values=[float(v) for v in idn["pacf"][1:k + 1]],
                            signed=True, band=float(idn["band"]), vertical=True))
        out.append(dict(kind="table", title="Candidates compared", df=pd.DataFrame(self.candidates).round(4)))
        res = np.asarray(self.model.model_["residuals"], dtype=float)
        res = res[np.isfinite(res)]
        res = res[self.S + 1:] if len(res) > 3 * self.S else res
        nl = int(min(max(10, 2 * self.S), len(res) // 5))
        k = len(self.params["order"]) and (self.params["order"][0] + self.params["order"][2] + sum(self.params["sorder"][0::2]))
        lb = acorr_ljungbox(res, lags=[nl], model_df=min(k, nl - 1))
        pval = float(lb["lb_pvalue"].iloc[0])
        out.append(dict(kind="text", text=f"Ljung-Box on residuals (lag {nl}): p = {pval:.3f} -> "
                                         + ("no leftover autocorrelation detected." if pval >= 0.05 else
                                            "some autocorrelation remains; intervals come from backtest errors, so they stay honest.")))
        nlag = min(40, max(10, 2 * self.S + 1), len(res) // 3)
        r = res - res.mean()
        ac = np.array([np.sum(r[j:] * r[:len(r) - j]) / np.sum(r * r) for j in range(1, nlag + 1)])
        out.append(dict(kind="bar", title="Residual autocorrelation", labels=[str(j) for j in range(1, nlag + 1)],
                        values=[float(a) for a in ac], signed=True, band=float(1.96 / np.sqrt(len(res))), vertical=True))
        return out
