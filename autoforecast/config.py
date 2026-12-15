"""Run configuration and speed presets."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

ALL_MODELS = ("linear", "lightgbm", "sarima", "prophet", "lstm")

# Everything that scales compute lives here, so "fast" vs "thorough" is one switch.
SPEED_PRESETS = {
    "fast": dict(n_select=4, n_test=1, n_tune=2, lgbm_trials=8, prophet_trials=6, lstm_trials=3,
                 sarima_max_fits=10, lstm_seeds=1, lstm_epochs=20, lstm_warm_epochs=3),
    "balanced": dict(n_select=8, n_test=2, n_tune=3, lgbm_trials=16, prophet_trials=10, lstm_trials=6,
                     sarima_max_fits=20, lstm_seeds=2, lstm_epochs=30, lstm_warm_epochs=4),
    "thorough": dict(n_select=13, n_test=3, n_tune=4, lgbm_trials=40, prophet_trials=25, lstm_trials=20,
                     sarima_max_fits=40, lstm_seeds=3, lstm_epochs=60, lstm_warm_epochs=6),
}


@dataclass
class Config:
    # --- what to forecast -------------------------------------------------
    horizon: Optional[int] = None          # steps ahead; None -> default for the frequency
    freq: Optional[str] = None             # pandas alias; None -> inferred
    agg: Optional[str] = None              # 'sum' | 'mean' | 'last' | 'max' | 'min' (required if timestamps repeat)
    fill_gaps: str = "auto"                # 'auto' | 'zero' | 'interpolate' | 'ffill'
    # --- series understanding ---------------------------------------------
    season_periods: Optional[Sequence[float]] = None   # in steps; None -> detected
    min_seasonal_strength: float = 0.2     # a period is kept only above this STL strength
    transform: str = "auto"                # 'auto' | 'none' | 'log' | 'boxcox'
    nonnegative: Optional[bool] = None     # None -> True iff history has no negatives
    history: object = "auto"               # 'auto' | 'all' | int (last n obs) | pandas offset string ('730D')
    regime_ratio: float = 3.0              # 'auto' history: drop older data whose level is < 1/ratio of today's
    last_period: str = "auto"              # 'auto' | 'keep' | 'drop' (possibly incomplete final observation)
    # --- model search -------------------------------------------------------
    models: Optional[Sequence[str]] = None  # subset of ALL_MODELS; None -> all
    speed: str = "balanced"
    n_select: Optional[int] = None         # selection origins (override preset)
    n_test: Optional[int] = None           # final test origins (override preset)
    time_budget_s: Optional[float] = None  # stop starting new families after this many seconds
    tie_margin: float = 0.02               # relative MASE gap treated as a tie
    interval_levels: Sequence[float] = (0.8, 0.95)
    seed: int = 42
    n_jobs: int = field(default_factory=lambda: max(1, min(4, os.cpu_count() or 1)))
    verbose: bool = True

    def preset(self) -> dict:
        if self.speed not in SPEED_PRESETS:
            raise ValueError(f"speed must be one of {list(SPEED_PRESETS)}")
        p = dict(SPEED_PRESETS[self.speed])
        if self.n_select is not None:
            p["n_select"] = self.n_select
        if self.n_test is not None:
            p["n_test"] = self.n_test
        return p

    def families(self) -> list:
        fam = list(self.models) if self.models is not None else list(ALL_MODELS)
        bad = [m for m in fam if m not in ALL_MODELS]
        if bad:
            raise ValueError(f"unknown models {bad}; choose from {list(ALL_MODELS)}")
        return fam

    def to_dict(self) -> dict:
        d = asdict(self)
        d["season_periods"] = None if self.season_periods is None else list(self.season_periods)
        d["interval_levels"] = list(self.interval_levels)
        return d
