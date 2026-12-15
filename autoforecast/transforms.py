"""Variance-stabilising transforms (log / Box-Cox) with exact inverses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class Transform:
    kind: str = "none"        # 'none' | 'log' | 'boxcox'
    lam: float = 1.0
    shift: float = 0.0
    nonnegative: bool = False  # clip back-transformed values at 0

    def forward(self, y):
        y = np.asarray(y, dtype=float)
        if self.kind == "none":
            return y.copy()
        u = np.maximum(y + self.shift, 1e-12)
        if self.kind == "log":
            return np.log(u)
        return (u ** self.lam - 1.0) / self.lam

    def inverse(self, z):
        z = np.asarray(z, dtype=float)
        if self.kind == "none":
            y = z.copy()
        elif self.kind == "log":
            y = np.exp(np.clip(z, -50, 50)) - self.shift
        else:
            base = np.maximum(self.lam * z + 1.0, 1e-12)
            y = base ** (1.0 / self.lam) - self.shift
        return np.maximum(y, 0.0) if self.nonnegative else y

    def describe(self) -> str:
        if self.kind == "none":
            return "none"
        sh = f" with shift {self.shift:g}" if self.shift else ""
        return "log" + sh if self.kind == "log" else f"Box-Cox (lambda = {self.lam:.2f})" + sh


def guerrero_lambda(y: np.ndarray, block: int, lo: float = -0.5, hi: float = 1.5) -> float:
    """Guerrero (1993): choose lambda that makes the spread-to-level relation as constant as possible."""
    m = max(2, int(block))
    nb = len(y) // m
    if nb < 4:
        return 1.0
    Y = y[len(y) - nb * m:].reshape(nb, m)
    mean, sd = Y.mean(1), Y.std(1, ddof=1)
    ok = (mean > 0) & (sd > 0)
    if ok.sum() < 4:
        return 1.0
    mean, sd = mean[ok], sd[ok]

    def cv(l):
        r = sd / mean ** (1.0 - l)
        return r.std(ddof=1) / r.mean()

    return float(minimize_scalar(cv, bounds=(lo, hi), method="bounded").x)


def choose_transform(y: np.ndarray, block: int, mode: str, nonnegative: bool):
    """Returns (Transform, evidence string)."""
    mn = float(np.min(y))
    if mode == "none":
        return Transform("none", 1.0, 0.0, nonnegative), "declared by the user"
    if mn < 0:
        return Transform("none", 1.0, 0.0, nonnegative), f"series has negative values (min {mn:g}); log/Box-Cox undefined"
    integer = bool(np.allclose(y, np.round(y)))
    pos = y[y > 0]
    if len(pos) == 0:
        return Transform("none", 1.0, 0.0, nonnegative), "series has no positive values"
    shift = 0.0
    if mn == 0:
        shift = 1.0 if integer else 0.5 * float(pos.min())
    lam = guerrero_lambda(y + shift, block)
    if mode == "log":
        return Transform("log", 0.0, shift, nonnegative), "declared by the user"
    if mode == "boxcox":
        return Transform("boxcox", lam, shift, nonnegative), f"declared by the user; Guerrero lambda = {lam:.2f}"
    ev = f"Guerrero lambda = {lam:.2f} on blocks of {block} steps"
    if lam < 0.25:
        return Transform("log", 0.0, shift, nonnegative), ev + " (< 0.25: spread grows proportionally with level)"
    if lam > 0.85:
        return Transform("none", 1.0, 0.0, nonnegative), ev + " (> 0.85: spread is roughly constant)"
    return Transform("boxcox", lam, shift, nonnegative), ev + " (between 0.25 and 0.85)"
