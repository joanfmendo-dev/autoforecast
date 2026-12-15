"""Frequency helpers: what a 'step' is, and which natural cycles (day, week, year...) it can contain."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

_DOW = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]


@dataclass
class FreqInfo:
    alias: str
    unit: str                      # 'sub-hour' | 'hour' | 'day' | 'week' | 'month' | 'quarter' | 'year'
    step_days: float               # nominal length of one step in days
    cycles: List[Tuple[str, float]] = field(default_factory=list)   # natural cycles, in steps
    level_block: int = 1           # block length used to average out seasonality when looking at the level
    default_horizon: int = 1


def freq_info(alias: str) -> FreqInfo:
    off = to_offset(alias)
    n = int(getattr(off, "n", 1)) or 1
    cls = type(off).__name__
    if cls in ("MonthBegin", "MonthEnd"):
        unit, step_days = "month", 30.4375 * n
    elif cls in ("QuarterBegin", "QuarterEnd"):
        unit, step_days = "quarter", 91.3125 * n
    elif cls in ("YearBegin", "YearEnd"):
        unit, step_days = "year", 365.25 * n
    elif cls == "Week":
        unit, step_days = "week", 7.0 * n
    else:
        try:
            step = pd.Timedelta(off.nanos, unit="ns")
        except Exception:
            r = pd.date_range("2001-01-01", periods=2, freq=off)
            step = r[1] - r[0]
        step_days = step / pd.Timedelta(days=1)
        unit = ("sub-hour" if step_days < 1 / 24 - 1e-12 else "hour" if step_days < 1 - 1e-12 else "day")
    spd = 1.0 / step_days                       # steps per day
    cycles: List[Tuple[str, float]] = []

    def add(label, p):
        if p >= 2 - 1e-9:
            cycles.append((label, float(p)))

    if unit in ("sub-hour", "hour"):
        if unit == "sub-hour":
            add("hour", spd / 24)
        add("day", spd)
        add("week", 7 * spd)
        add("year", 365.25 * spd)
        block = int(round(spd)) if spd >= 2 else 1
        horizon = int(round(spd)) if unit == "hour" else int(round(spd))
    elif unit == "day":
        w = 7 / step_days
        if abs(w - round(w)) < 1e-9:
            add("week", round(w))
        add("year", 365.25 / step_days)
        block, horizon = (int(round(w)) if abs(w - round(w)) < 1e-9 and w >= 2 else 7), 14
    elif unit == "week":
        add("year", 365.25 / step_days)
        block, horizon = 4, 13
    elif unit == "month":
        add("year", 12 / n)
        block, horizon = 3, 12
    elif unit == "quarter":
        add("year", 4 / n)
        block, horizon = 2, 8
    else:
        block, horizon = 1, 3
    return FreqInfo(alias, unit, step_days, cycles, max(1, block), max(1, horizon))


def alias_from_index(index: pd.DatetimeIndex) -> Tuple[str, pd.DatetimeIndex, str]:
    """Infer a regular frequency alias from (possibly gappy) timestamps.

    Returns (alias, possibly-snapped index, how). Raises ValueError if no regular grid fits.
    """
    if len(index) >= 3:
        try:
            f = pd.infer_freq(index)
        except Exception:
            f = None
        if f:
            return f, index, "pandas.infer_freq on the timestamps"
    d = pd.Series(index).diff().dropna()
    if d.empty:
        raise ValueError("Need at least two timestamps to infer a frequency; pass freq=...")
    med_days = d.median() / pd.Timedelta(days=1)
    snapped = index
    if 27 <= med_days <= 32:
        if (index.day == 1).mean() > 0.5:
            alias = "MS"
        elif index.is_month_end.mean() > 0.5:
            alias = "ME"
        else:
            snapped, alias = index.to_period("M").to_timestamp(), "MS"
    elif 88 <= med_days <= 93:
        if (index.is_quarter_start).mean() > 0.5:
            alias = "QS"
        elif index.is_quarter_end.mean() > 0.5:
            alias = "QE"
        else:
            snapped, alias = index.to_period("Q").to_timestamp(), "QS"
    elif 360 <= med_days <= 370:
        if index.is_year_start.mean() > 0.5:
            alias = "YS"
        elif index.is_year_end.mean() > 0.5:
            alias = "YE"
        else:
            snapped, alias = index.to_period("Y").to_timestamp(), "YS"
    elif abs(med_days - 7) < 1e-9:
        alias = "W-" + _DOW[int(pd.Series(index.dayofweek).mode().iloc[0])]
    elif abs(med_days - 1) < 1e-9:
        alias = "D"
    else:
        alias = to_offset(d.median()).freqstr
    grid = pd.date_range(snapped.min(), snapped.max(), freq=alias)
    share = float(np.isin(snapped.values, grid.values).mean())
    if share < 0.9:
        raise ValueError(
            f"Timestamps do not sit on a regular '{alias}' grid ({share:.0%} aligned). "
            "Pass freq=... (and agg=...) to resample explicitly.")
    return alias, snapped, f"median spacing {med_days:.3g} days -> '{alias}' ({share:.0%} of timestamps on the grid)"
