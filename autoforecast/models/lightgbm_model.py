"""LightGBM with the direct multi-horizon strategy (horizon is a feature; target relative to a local level)."""
from __future__ import annotations

import numpy as np
import lightgbm as lgb

from ..features import make_spec, tree_matrix
from .base import Model

ORIGIN_CAP = 2500


class LightGBM(Model):
    family = "lightgbm"
    name = "lightgbm"
    label = "LightGBM (direct, global over horizons)"
    complexity = 4

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        self.spec = make_spec(ctx.p_main, ctx.periods, ctx.T, ctx.H)
        self.booster = None
        self.names = None
        self.params.setdefault("num_leaves", 15)
        self.params.setdefault("learning_rate", 0.05)
        self.params.setdefault("n_estimators", 200)
        self.params.setdefault("min_child_samples", 20)
        self.params.setdefault("feature_fraction", 0.8)
        self.params.setdefault("lambda_l2", 1.0)
        self.params.setdefault("objective", "l1")

    def min_obs(self):
        return self.spec.L + 3 * self.ctx.H + 20

    def tune(self, tune_origins):
        c = self.ctx.preset["lgbm_trials"]

        def space(t):
            return dict(num_leaves=t.suggest_int("num_leaves", 4, 48, log=True),
                        learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                        n_estimators=t.suggest_int("n_estimators", 80, 400, step=40),
                        min_child_samples=t.suggest_int("min_child_samples", 5, 60, log=True),
                        feature_fraction=t.suggest_float("feature_fraction", 0.5, 1.0),
                        lambda_l2=t.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
                        objective=t.suggest_categorical("objective", ["l1", "l2"]))
        best, _ = self.search(space, tune_origins, c, default=dict(self.params))
        self.params = best

    def _train_matrix(self, o):
        ctx = self.ctx
        Xs, ys = [], []
        for h in range(1, ctx.H + 1):
            last = o - h
            lo = max(self.spec.L - 1, last - ORIGIN_CAP + 1)
            if last < lo:
                continue
            X, y, _, _, names = tree_matrix(ctx.z, np.arange(lo, last + 1), [h], self.spec, True)
            Xs.append(X)
            ys.append(y)
        self.names = names
        return np.vstack(Xs), np.concatenate(ys)

    def fit(self, o):
        X, y = self._train_matrix(o)
        p = self.params
        self.booster = lgb.LGBMRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
            min_child_samples=p["min_child_samples"], colsample_bytree=p["feature_fraction"],
            reg_lambda=p["lambda_l2"], objective=p["objective"], subsample=0.8, subsample_freq=1,
            random_state=self.ctx.seed, n_jobs=self.ctx.cfg.n_jobs, verbose=-1, deterministic=True,
            force_row_wise=True)
        self.booster.fit(X, y)
        self.o = o
        self.last_fit_o = o

    def predict(self):
        ctx = self.ctx
        X, _, _, base, _ = tree_matrix(ctx.z, np.array([self.o]), range(1, ctx.H + 1), self.spec, False)
        return self.booster.predict(X) + base[0]

    def explain(self, fig_dir):
        import pandas as pd
        gain = self.booster.booster_.feature_importance("gain")
        share = gain / max(gain.sum(), 1e-12)
        order = np.argsort(-share)[:15]
        out = [dict(kind="bar", title="Feature importance (share of total gain)",
                    labels=[self.names[i] for i in order], values=[float(share[i]) for i in order])]
        hz = share[self.names.index("horizon")]
        out.append(dict(kind="text", text=f"{len(self.names)} features, trained on {self.booster.n_features_in_} columns; "
                                         f"the horizon feature carries {hz:.1%} of the gain."))
        if self.trials:
            out.append(dict(kind="trials", trials=self.trials))
        return out
