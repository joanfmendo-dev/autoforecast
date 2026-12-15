"""Normalised split-conformal prediction intervals from rolling-origin errors."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def phase_scale(y: np.ndarray, o: int, h: int, p: int, K: int = 30) -> float:
    """Typical size of the seasonal change at the target position: mean |y_s - y_{s-p}| over earlier same-phase points."""
    p = max(1, int(p))
    t = o + h
    s = t - p
    vals = []
    # points s' <= o with the same phase as t (and s'-p >= 0)
    first = t - p * (-(-h // p))          # latest same-phase position that is already observed
    while first - p >= 0 and len(vals) < K:
        vals.append(abs(y[first] - y[first - p]))
        first -= p
    if len(vals) < 3:
        d = np.abs(np.diff(y[: o + 1]))[-60:]
        return float(max(d.mean() if len(d) else 1.0, 1e-9))
    return float(max(np.mean(vals), 1e-9))


def scale_matrix(y: np.ndarray, origins: List[int], H: int, p: int) -> np.ndarray:
    return np.array([[phase_scale(y, o, h, p) for h in range(1, H + 1)] for o in origins])


def conformal_q(scores: np.ndarray, level: float, pool: int = 1) -> np.ndarray:
    """scores: (n_origins, H) normalised absolute errors. Returns q_h with pooling of horizons h-pool..h+pool."""
    n, H = scores.shape
    q = np.zeros(H)
    for h in range(H):
        lo, hi = max(0, h - pool), min(H, h + pool + 1)
        s = np.sort(scores[:, lo:hi].ravel())
        k = math.ceil((len(s) + 1) * level)
        q[h] = s[-1] if k > len(s) else s[k - 1]
    return q
