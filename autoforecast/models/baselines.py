"""Naive benchmarks: any real model has to beat them."""
from __future__ import annotations

import numpy as np

from .base import Model


class Naive(Model):
    family = "naive"
    name = "naive"
    label = "Naive (last value)"
    complexity = 0

    def fit(self, o):
        self.last = self.ctx.z[o]
        self.last_fit_o = o

    def predict(self):
        return np.full(self.ctx.H, self.last)


class SeasonalNaive(Model):
    family = "naive"
    complexity = 1

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        self.period = int(round(self.params["period"]))
        self.name = f"snaive_{self.period}"
        self.label = f"Seasonal naive ({self.period} steps)"

    def min_obs(self):
        return self.period

    def fit(self, o):
        self.o = o
        self.last_fit_o = o

    def predict(self):
        z, o, p, H = self.ctx.z, self.o, self.period, self.ctx.H
        idx = np.array([o + h - (-(-h // p)) * p for h in range(1, H + 1)])
        return z[np.clip(idx, 0, None)]
