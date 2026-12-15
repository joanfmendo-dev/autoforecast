"""Shared run state handed to every model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .decisions import DecisionLog
from .freq import FreqInfo
from .profile import Profile
from .transforms import Transform


@dataclass
class Context:
    cfg: Config
    preset: dict
    log: DecisionLog
    y: np.ndarray                    # original scale, the history window actually used
    z: np.ndarray                    # transformed
    index: pd.DatetimeIndex
    freq: str
    info: FreqInfo
    profile: Profile
    H: int
    periods: List[float]             # confirmed periods, strongest first (at most 3 are modelled)
    transform: Transform
    seed: int = 42
    m_scale: int = 1                 # lag used for MASE scaling and phase scaling
    _cs: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        m = self.m_scale
        d = np.abs(self.y[m:] - self.y[:-m]) if len(self.y) > m else np.zeros(1)
        self._cs = np.cumsum(d)

    @property
    def T(self) -> int:
        return len(self.y)

    @property
    def p_main(self) -> Optional[float]:
        return self.periods[0] if self.periods else None

    def scale_at(self, o: int) -> float:
        """In-sample mean |y_t - y_{t-m}| using data up to position o (MASE denominator)."""
        m = self.m_scale
        k = o - m
        if k < 0:
            return float(max(np.mean(np.abs(self.y[: o + 1])), 1e-9))
        s = self._cs[k] / (k + 1)
        if s <= 1e-12:
            s = float(np.mean(np.abs(self.y[: o + 1])))
        return float(max(s, 1e-9))

    def mase(self, o: int, y_pred: np.ndarray) -> float:
        actual = self.y[o + 1: o + 1 + len(y_pred)]
        return float(np.mean(np.abs(actual - y_pred)) / self.scale_at(o))

    def to_y(self, z_pred: np.ndarray) -> np.ndarray:
        return self.transform.inverse(z_pred)

    def future_index(self, o: int, h: int) -> pd.DatetimeIndex:
        return pd.date_range(start=self.index[o], periods=h + 1, freq=self.freq)[1:]
