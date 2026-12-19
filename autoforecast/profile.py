"""Series profiling: everything the models need to know, decided once and logged."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .decisions import DecisionLog
from .freq import FreqInfo
from .transforms import Transform, choose_transform

import warnings


@dataclass
class PeriodInfo:
    period: float
    label: str
    source: str            # 'natural' | 'declared' | 'detected'
    strength: float = 0.0
    confirmed: bool = False
    reason: str = ""


@dataclass
class Profile:
    n: int
    start: pd.Timestamp
    end: pd.Timestamp
    transform: Transform
    periods: List[PeriodInfo] = field(default_factory=list)
    trend_strength: float = 0.0
    zero_frac: float = 0.0
    integer_valued: bool = False
    nonnegative: bool = False
    adi: float = 1.0
    cv2: float = 0.0
    demand_class: str = "regular"
    outlier_dates: list = field(default_factory=list)
    n_outliers: int = 0
    stl: Optional[dict] = None        # components for plotting (trend, seasonal by period, resid)
    outlier_mask: Optional[np.ndarray] = None

    @property
    def confirmed(self) -> List[PeriodInfo]:
        return sorted([p for p in self.periods if p.confirmed], key=lambda p: -p.strength)

    @property
    def main_period(self) -> Optional[float]:
        c = self.confirmed
        return c[0].period if c else None


# ---------------------------------------------------------------------------------------------
# History window (regime) detection
# ---------------------------------------------------------------------------------------------
def find_regime_start(y: pd.Series, block: int, ratio: float, log: DecisionLog) -> int:
    """Position where the series first reaches (and stays in) the same order of magnitude as today.

    Seasonal troughs cannot trigger this: only the *leading* stretch of the series is considered.
    """
    v = y.to_numpy()
    n = len(v)
    block = max(1, block)
    nb = n // block
    if nb < 16 or v.min() < 0:
        log.add("data", "History window", "all data kept",
                "series too short for a level-regime check" if nb < 16 else "negative values: ratio test not applicable")
        return 0
    B = v[n - nb * block:].reshape(nb, block).mean(1)
    recent = max(4, min(12, nb // 4))
    L = float(np.median(B[-recent:]))
    if L <= 0:
        log.add("data", "History window", "all data kept", "recent level is zero")
        return 0
    inr = (B >= L / ratio) & (B <= L * ratio)
    k = 3
    first = None
    for j in range(0, nb - k + 1):
        if inr[j:j + k].all():
            first = j
            break
    if first is None or first == 0:
        log.add("data", "History window", "all data kept",
                f"the series starts at today's order of magnitude (recent block level {L:,.4g}; accepted band "
                f"{L / ratio:,.4g} to {L * ratio:,.4g})")
        return 0
    pos = n - nb * block + first * block
    kept = n - pos
    if kept < max(10 * block, 50):
        log.warn("data", "History window", "all data kept",
                 f"older regime detected but only {kept} observations would remain")
        return 0
    old = float(np.median(B[:first]))
    log.add("data", "History window", f"start at {y.index[pos].date()} (dropping {pos:,} older observations)",
            f"before that date the typical block level was {old:,.4g}, versus {L:,.4g} today "
            f"({old / L:.1%}); the level first stays within a factor {ratio:g} of today's from that date on",
            f"regime_ratio = {ratio:g}; 3 consecutive blocks of {block} steps inside the band",
            "keep everything (history='all')")
    return int(pos)


# ---------------------------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------------------------
LONG_PERIOD = 400
EXTRA_MIN_STRENGTH = 0.5      # stricter bar for periods that were not natural or declared


def _decompose(z: np.ndarray, periods: List[float]):
    """STL (one period) / MSTL (several) for periods up to LONG_PERIOD; Fourier regression for longer ones.

    Returns (trend, {period: seasonal component}, remainder).
    """
    from statsmodels.tsa.seasonal import MSTL, STL
    n = len(z)
    ints, longs = [], []
    for p in periods:
        ip = int(round(p))
        if ip < 2:
            continue
        if ip <= LONG_PERIOD:
            if ip not in ints:
                ints.append(ip)
        else:
            longs.append(float(p))
    ints = sorted(ints)
    seas = {}
    s = pd.Series(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(ints) == 1:
            res = STL(s, period=ints[0], robust=True).fit()
            seas[ints[0]] = np.asarray(res.seasonal)
            trend, resid = np.asarray(res.trend), np.asarray(res.resid)
        elif len(ints) > 1:
            res = MSTL(s, periods=ints).fit()
            sd = np.asarray(res.seasonal).reshape(n, -1)
            for i, p in enumerate(ints):
                seas[p] = sd[:, i]
            trend, resid = np.asarray(res.trend), np.asarray(res.resid)
        else:
            w = max(5, min(n // 4, max(15, n // 20)) | 1)
            trend = s.rolling(w, center=True, min_periods=1).median().to_numpy()
            resid = z - trend
    if longs:
        t = np.arange(n, dtype=float)
        cols, owner = [], []
        for p in longs:
            for k in range(1, min(6, int(p // 2)) + 1):
                cols += [np.sin(2 * np.pi * k * t / p), np.cos(2 * np.pi * k * t / p)]
                owner += [p, p]
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, resid - resid.mean(), rcond=None)
        owner = np.array(owner)
        for p in longs:
            comp = X[:, owner == p] @ beta[owner == p]
            seas[p] = comp
            resid = resid - comp
    return trend, seas, resid


def _strength(resid, comp):
    vr = np.var(resid)
    d = np.var(comp + resid)
    return float(max(0.0, 1.0 - vr / d)) if d > 0 else 0.0


def _detect_extra_period(resid: np.ndarray, known: List[float]) -> Optional[float]:
    """Fisher g-test on the periodogram of the (winsorised) remainder."""
    n = len(resid)
    if n < 40:
        return None
    r = resid - np.median(resid)
    mad = 1.4826 * np.median(np.abs(r)) + 1e-12
    r = np.clip(r, -5 * mad, 5 * mad)
    I = np.abs(np.fft.rfft(r - r.mean())) ** 2
    freqs = np.fft.rfftfreq(n)
    ok = (freqs > 0) & (1.0 / np.maximum(freqs, 1e-12) <= n / 8) & (1.0 / np.maximum(freqs, 1e-12) >= 2)
    if ok.sum() < 5:
        return None
    Iok, fok = I[ok], freqs[ok]
    k = int(np.argmax(Iok))
    g = Iok[k] / Iok.sum()
    m = len(Iok)
    pval = min(1.0, m * (1 - g) ** (m - 1))
    period = 1.0 / fok[k]
    if pval > 0.001:
        return None
    for q in known:
        for mult, tol in ((1, 0.2), (2, 0.1), (0.5, 0.1), (3, 0.1), (1 / 3, 0.1)):
            if abs(period - q * mult) <= tol * q * mult:
                return None
    return float(round(period) if period < 60 else round(period, 1))


def profile_series(y: pd.Series, info: FreqInfo, cfg: Config, log: DecisionLog) -> Profile:
    v = y.to_numpy(dtype=float)
    n = len(v)
    nonneg = bool(v.min() >= 0) if cfg.nonnegative is None else bool(cfg.nonnegative)
    prof = Profile(n=n, start=y.index[0], end=y.index[-1], transform=Transform(), nonnegative=nonneg)
    prof.zero_frac = float((v == 0).mean())
    prof.integer_valued = bool(np.allclose(v, np.round(v)))
    log.add("profile", "Design window", f"{n:,} observations, {y.index[0].date()} to {y.index[-1].date()}",
            "decisions below use only data before the final test windows",
            "avoids letting test-period information shape the transform or the seasonal periods")

    # ---- intermittency ------------------------------------------------------------------
    nz = v[v != 0]
    if prof.zero_frac > 0 and len(nz) > 1:
        prof.adi = n / len(nz)
        prof.cv2 = float((nz.std(ddof=1) / nz.mean()) ** 2) if nz.mean() != 0 else 0.0
        if prof.adi > 1.32:
            prof.demand_class = "lumpy" if prof.cv2 > 0.49 else "intermittent"
        elif prof.cv2 > 0.49:
            prof.demand_class = "erratic"
    msg = (f"{prof.zero_frac:.1%} zeros; average interval between non-zero values {prof.adi:.2f} steps; "
           f"CV² of non-zero values {prof.cv2:.2f}")
    (log.warn if prof.demand_class in ("intermittent", "lumpy") else log.add)(
        "profile", "Demand type", prof.demand_class, msg, "Syntetos-Boylan: ADI > 1.32 is intermittent, CV² > 0.49 erratic",
        "Intermittent series are hard for every method; MASE remains valid, percentage errors are not")

    # ---- transform ---------------------------------------------------------------------------
    tr, ev = choose_transform(v, info.level_block, cfg.transform, nonneg)
    prof.transform = tr
    log.add("profile", "Variance-stabilising transform", tr.describe(), ev,
            "Guerrero's method; log if lambda < 0.25, none if > 0.85, Box-Cox otherwise",
            "none / log / Box-Cox (transform= overrides)")
    z = tr.forward(v)

    # ---- candidate periods --------------------------------------------------------------------
    cands: List[PeriodInfo] = []
    if cfg.season_periods is not None:
        for p in cfg.season_periods:
            cands.append(PeriodInfo(float(p), f"{p:g} steps", "declared"))
    else:
        for label, p in info.cycles:
            cands.append(PeriodInfo(p, label, "natural"))
    usable = []
    for c in cands:
        if n >= 2 * c.period and c.period >= 2:
            usable.append(c)
        else:
            c.reason = f"needs 2 full cycles ({2 * c.period:.0f} observations), only {n} available"
            prof.periods.append(c)

    def run(us):
        return _decompose(z, [c.period for c in us])

    dec = run(usable) if usable else None
    # extra periods (only when the user did not declare any)
    if cfg.season_periods is None and n >= 60:
        for _ in range(2):
            base_resid = dec[2] if dec is not None else (z - pd.Series(z).rolling(max(3, min(15, n // 10)), center=True,
                                                                                  min_periods=1).median().to_numpy())
            extra = _detect_extra_period(base_resid, [c.period for c in usable])
            if extra is None or n < 2 * extra:
                break
            new = PeriodInfo(extra, f"{extra:g} steps", "detected")
            prev_dec = dec
            usable.append(new)
            dec = run(usable)
            key = int(round(extra)) if int(round(extra)) <= LONG_PERIOD else float(extra)
            st = _strength(dec[2], dec[1][key]) if key in dec[1] else 0.0
            need = max(cfg.min_seasonal_strength, EXTRA_MIN_STRENGTH)
            if st < need:      # a periodogram peak alone is not enough: the cycle must also explain real variance
                usable.pop()
                dec = prev_dec
                log.add("profile", "Extra periodicity rejected", f"period ≈ {extra:g} steps",
                        f"periodogram peak is significant but seasonal strength is only {st:.2f} (< {need:g})",
                        "detected periods need both a significant peak (Fisher g-test p < 0.001) and strength >= "
                        f"{EXTRA_MIN_STRENGTH:g}; declare it in season_periods to force it")
                break
            log.add("profile", "Extra periodicity found", f"period ≈ {extra:g} steps",
                    f"periodogram peak of the remainder is significant (Fisher g-test p < 0.001), strength {st:.2f}",
                    "peaks within 10-20% of an existing period or its harmonics are ignored")
    if dec is not None:
        trend, seas, resid = dec
        by_key = {}
        for c in usable:
            ip = int(round(c.period))
            by_key[ip if ip <= LONG_PERIOD else float(c.period)] = c
        for key, comp in seas.items():
            by_key[key].strength = _strength(resid, comp)
        prof.trend_strength = _strength(resid, trend - trend.mean())
        for c in usable:
            declared = c.source == "declared"
            c.confirmed = declared or c.strength >= cfg.min_seasonal_strength
            c.reason = ("declared by the user" if declared else
                        f"seasonal strength {c.strength:.2f} {'≥' if c.confirmed else '<'} {cfg.min_seasonal_strength:g}")
            prof.periods.append(c)
        prof.stl = {"trend": trend, "seasonal": {by_key[k].period: s for k, s in seas.items()}, "resid": resid,
                    "index": y.index}
        resid_for_out = resid
    else:
        for c in usable:
            prof.periods.append(c)
        w = max(3, min(15, n // 10))
        trend = pd.Series(z).rolling(w, center=True, min_periods=1).median().to_numpy()
        resid_for_out = z - trend
        prof.trend_strength = _strength(resid_for_out, trend - trend.mean())
        prof.stl = {"trend": trend, "seasonal": {}, "resid": resid_for_out, "index": y.index}

    for c in sorted(prof.periods, key=lambda c: -c.strength):
        log.add("profile", f"Seasonal period {c.period:g} ({c.label})",
                "confirmed" if c.confirmed else "not used", c.reason,
                f"STL/MSTL seasonal strength F = max(0, 1 - Var(R)/Var(S+R)) ≥ {cfg.min_seasonal_strength:g}")
    if not prof.confirmed:
        log.add("profile", "Seasonality", "none confirmed", "no candidate period reached the strength threshold",
                "", "models run without seasonal terms")
    log.add("profile", "Trend strength", f"{prof.trend_strength:.2f}",
            "F_T = max(0, 1 - Var(R)/Var(T+R)) from the decomposition")

    # ---- outliers (scale estimated separately for each position in the main cycle) ----------------------
    r = np.asarray(resid_for_out, dtype=float)
    pm = prof.main_period
    dev = np.zeros(n)
    if pm is not None and n >= 8 * pm:
        phase = (np.arange(n) % int(round(pm)))
        for k in np.unique(phase):
            m = phase == k
            med = np.median(r[m])
            mad = 1.4826 * np.median(np.abs(r[m] - med)) + 1e-12
            dev[m] = np.abs(r[m] - med) / mad
        how = f"per position in the {pm:g}-step cycle"
    else:
        med = np.median(r)
        dev = np.abs(r - med) / (1.4826 * np.median(np.abs(r - med)) + 1e-12)
        how = "over the whole series"
    flag = dev > 5
    prof.n_outliers = int(flag.sum())
    order = np.argsort(-dev)[: min(10, prof.n_outliers)]
    prof.outlier_dates = [(y.index[i], float(v[i])) for i in order]
    prof.outlier_mask = flag
    (log.warn if prof.n_outliers > 0.02 * n else log.add)(
        "profile", "Unusual observations", f"{prof.n_outliers} flagged (kept, not modified)",
        f"remainder further than 5 robust SDs from its median, scale estimated {how} ({prof.n_outliers / n:.1%} of points)",
        "flag-only: removing them silently changes what is being forecast", "winsorise / interpolate")
    return prof
