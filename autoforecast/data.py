"""Turn user input (DataFrame or Series) into one clean, regular pandas Series, logging every step."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import Config
from .decisions import DecisionLog
from .freq import FreqInfo, alias_from_index, freq_info

_AGGS = ("sum", "mean", "last", "max", "min", "median")


@dataclass
class Prepared:
    y: pd.Series            # regular DatetimeIndex, float, no NaN
    freq: str
    info: FreqInfo
    value_name: str


def prepare(data, cfg: Config, log: DecisionLog, date_col: Optional[str] = None,
            value_col: Optional[str] = None) -> Prepared:
    # ---- 1. extract (timestamp, value) -------------------------------------
    if isinstance(data, pd.Series):
        s = data.copy()
        name = str(s.name) if s.name is not None else "value"
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index, errors="coerce")
    elif isinstance(data, pd.DataFrame):
        if date_col is None or value_col is None:
            raise ValueError("For a DataFrame pass date_col=... and value_col=...")
        s = pd.Series(pd.to_numeric(data[value_col], errors="coerce").to_numpy(dtype=float),
                      index=pd.to_datetime(data[date_col], errors="coerce"), name=value_col)
        name = value_col
    else:
        raise TypeError("data must be a pandas Series (DatetimeIndex) or DataFrame")
    s = pd.to_numeric(s, errors="coerce").astype(float)
    n_raw = len(s)
    bad_time = int(s.index.isna().sum())
    if bad_time:
        s = s[~s.index.isna()]
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    log.add("data", "Input", f"{n_raw:,} rows", f"{bad_time} rows had unreadable timestamps and were dropped"
            if bad_time else "all timestamps readable")
    if len(s) < 3:
        raise ValueError("Need at least 3 observations")

    # ---- 2. repeated timestamps ---------------------------------------------
    n_dup = int(s.index.duplicated().sum())
    if n_dup:
        if cfg.agg is None:
            raise ValueError(
                f"{n_dup:,} timestamps appear more than once. Say how to combine them: agg='sum' (counts, "
                "revenue), 'mean' (rates, prices), 'last', 'max', 'min' or 'median'.")
        if cfg.agg not in _AGGS:
            raise ValueError(f"agg must be one of {_AGGS}")
        s = s.groupby(level=0).agg(cfg.agg)
        log.add("data", "Aggregation of repeated timestamps", f"'{cfg.agg}'",
                f"{n_dup:,} repeated timestamps collapsed into {len(s):,} periods",
                "User-declared; there is no safe automatic default")
    s = s.sort_index()

    # ---- 3. frequency ----------------------------------------------------------
    if cfg.freq:
        alias, how = cfg.freq, "declared by the user"
        if cfg.agg and not n_dup:
            s = s.resample(alias).agg(cfg.agg)
    else:
        alias, idx, how = alias_from_index(s.index)
        if idx is not s.index:
            s.index = idx
            s = s[~s.index.duplicated(keep="last")]
    info = freq_info(alias)
    log.add("data", "Frequency", f"'{alias}' (one step = {info.step_days:.4g} days)", how,
            "Declared value wins; otherwise inferred from the timestamps")

    # ---- 4. regular grid + gaps --------------------------------------------------------
    full = pd.date_range(s.index.min(), s.index.max(), freq=alias)
    s = s.reindex(full)
    first, last = s.first_valid_index(), s.last_valid_index()
    if first is None:
        raise ValueError("No numeric values found")
    trimmed = int((s.index < first).sum() + (s.index > last).sum())
    s = s.loc[first:last]
    n_gap = int(s.isna().sum())
    if n_gap:
        mode = cfg.fill_gaps
        nonneg = bool((s.dropna() >= 0).all())
        if mode == "auto":
            mode = "zero" if (cfg.agg == "sum" and nonneg) else "interpolate"
            why = ("a missing period in summed non-negative data most likely means nothing happened"
                   if mode == "zero" else "a missing period is treated as an unobserved value")
        else:
            why = "declared by the user"
        if mode == "zero":
            s = s.fillna(0.0)
        elif mode == "ffill":
            s = s.ffill().bfill()
        elif mode == "interpolate":
            s = s.interpolate(method="time", limit_direction="both")
        else:
            raise ValueError("fill_gaps must be 'auto', 'zero', 'interpolate' or 'ffill'")
        share = n_gap / len(s)
        (log.warn if share > 0.05 else log.add)(
            "data", "Missing periods", f"{n_gap:,} filled with '{mode}' ({share:.1%} of the series)", why,
            "fill_gaps='auto': zero for summed non-negative data, time interpolation otherwise",
            "zero / interpolate / ffill")
    else:
        log.add("data", "Missing periods", "none", "the series is already regular")
    if trimmed:
        log.add("data", "Edges", f"{trimmed} empty periods trimmed at the ends")
    s.name = name
    return Prepared(y=s.astype(float), freq=alias, info=info, value_name=name)


def check_last_period(y: pd.Series, period: int, cfg: Config, log: DecisionLog) -> pd.Series:
    """Detect a final observation that looks like an unfinished period (e.g. a day exported half-way)."""
    mode = cfg.last_period
    if mode == "keep" or len(y) < 12:
        return y
    p = period if (period >= 2 and len(y) >= 6 * period) else 1
    v = y.to_numpy()
    k = 4 if p > 1 else 5
    # expectation for each point = median of its previous k same-phase values
    start = k * p
    if len(v) <= start + 8:
        return y
    idx = np.arange(start, len(v))
    ref = np.stack([v[idx - j * p] for j in range(1, k + 1)])
    expect = np.median(ref, axis=0)
    resid = v[idx] - expect
    hist, last = resid[:-1], resid[-1]
    mad = 1.4826 * np.median(np.abs(hist - np.median(hist))) + 1e-12
    z = (last - np.median(hist)) / mad
    e_last = expect[-1]
    ratio = v[-1] / e_last if e_last > 0 else np.nan
    flagged = bool(z < -6.0 and e_last > 0 and ratio < 0.5)
    if not flagged:
        return y
    msg = (f"last value {v[-1]:,.6g} on {y.index[-1].date()} is {ratio:.1%} of the {e_last:,.6g} typical for that "
           f"position (robust z = {z:.1f})")
    if mode == "drop" or mode == "auto":
        log.warn("data", "Possibly incomplete last period", "last observation dropped", msg,
                 "z < -6 and below 50% of expectation; last_period='keep' retains it",
                 "keep it (it would drag every lag-based model down at the forecast origin)")
        return y.iloc[:-1]
    return y
