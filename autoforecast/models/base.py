"""Common interface for all forecasters."""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
import optuna

from ..context import Context

optuna.logging.set_verbosity(optuna.logging.WARNING)


class Model:
    family = "base"
    name = "base"
    label = "Base"
    complexity = 0          # tie-break order: lower = simpler

    def __init__(self, ctx: Context, params: Optional[dict] = None):
        self.ctx = ctx
        self.params = dict(params or {})
        self.fit_seconds = 0.0
        self.tune_seconds = 0.0
        self.trials: List[dict] = []
        self.last_fit_o: Optional[int] = None

    # -- to be provided by subclasses -------------------------------------------------------
    def min_obs(self) -> int:
        return 10

    def tune(self, tune_origins: List[int]) -> None:
        pass

    def fit(self, o: int) -> None:
        raise NotImplementedError

    def predict(self) -> np.ndarray:
        """z-space forecast for steps 1..H after the last fit."""
        raise NotImplementedError

    def explain(self, fig_dir) -> List[dict]:
        return []

    def describe(self) -> str:
        return ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params.items())

    # -- shared machinery ------------------------------------------------------------------------
    def clone(self, params: dict):
        return type(self)(self.ctx, params)

    def backtest(self, origins: List[int]) -> List[np.ndarray]:
        out = []
        for o in origins:
            t0 = time.time()
            self.fit(o)
            out.append(np.asarray(self.predict(), dtype=float))
            self.fit_seconds += time.time() - t0
        return out

    def score(self, params: dict, tune_origins: List[int], trial=None) -> float:
        """Mean MASE (original scale) of a parameter set over the tuning origins."""
        m = self.clone(params)
        vals = []
        for i, o in enumerate(tune_origins):
            m.fit(o)
            vals.append(self.ctx.mase(o, self.ctx.to_y(m.predict())))
            if trial is not None:
                trial.report(float(np.mean(vals)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(vals))

    def search(self, space: Callable, tune_origins: List[int], n_trials: int, default: Optional[dict] = None):
        """Optuna TPE search; `space(trial) -> params`. Returns the best params and records the history."""
        ctx = self.ctx
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=ctx.seed),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0))
        if default:
            study.enqueue_trial(default)

        def objective(trial):
            params = space(trial)
            try:
                return self.score(params, tune_origins, trial)
            except optuna.TrialPruned:
                raise
            except Exception:
                return float("inf")

        t0 = time.time()
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        self.tune_seconds += time.time() - t0
        self.trials = [dict(number=t.number, value=(t.value if t.value is not None else np.nan),
                            state=str(t.state).split(".")[-1], params=t.params) for t in study.trials]
        done = [t for t in study.trials if t.value is not None and np.isfinite(t.value)]
        if not done:
            raise RuntimeError("every tuning trial failed")
        best = min(done, key=lambda t: t.value)
        return dict(best.params), float(best.value)
