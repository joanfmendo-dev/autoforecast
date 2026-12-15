"""Lag / seasonal-phase features shared by the regularized linear model and LightGBM.

Direct strategy: for an origin o (last observed position) and horizon h the target is z[o+h] - base(o), where
base(o) is the mean of the last `b` values. Working relative to a recent level lets models cope with drifting series.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class FeatureSpec:
    L: int                       # lags used
    b: int                       # base window
    periods: List[float]         # seasonal periods modelled (<= 3)
    H: int
    one_hot_max: int = 31        # linear model: periods up to this length get dummies, longer ones Fourier terms
    fourier_k: int = 4

    def lag_names(self):
        return [f"lag_{j}" for j in range(self.L)]


def make_spec(p_main: Optional[float], periods: List[float], n: int, H: int) -> FeatureSpec:
    periods = [p for p in periods[:3] if p >= 2]
    if p_main is None:
        L = int(min(14, max(3, n // 10)))
        b = min(L, 3)
    else:
        ip = int(round(p_main))
        if ip <= 60:
            L = int(min(60, max(8, 2 * ip)))
            b = int(min(ip, L))
        else:
            L, b = 28, 7
    return FeatureSpec(L=L, b=b, periods=periods, H=H)


def origin_block(z: np.ndarray, origins: np.ndarray, spec: FeatureSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(origins)[:, None]
    lags = z[o - np.arange(spec.L)[None, :]]
    base = lags[:, : spec.b].mean(1)
    return lags - base[:, None], base, lags[:, : spec.b].std(1)


def same_phase_block(z: np.ndarray, origins: np.ndarray, h: int, base: np.ndarray, spec: FeatureSpec):
    """Values one and two cycles before the target time, for every period (NaN when unavailable)."""
    o = np.asarray(origins)
    cols, names = [], []
    for p in spec.periods:
        ip = int(round(p))
        k0 = -(-h // ip)
        for j, k in enumerate((k0, k0 + 1)):
            idx = o + h - k * ip
            val = np.where(idx >= 0, z[np.clip(idx, 0, None)], np.nan)
            cols.append(val - base)
            names.append(f"same_phase_{p:g}_cycle{j + 1}")
    if not cols:
        return np.empty((len(o), 0)), []
    return np.column_stack(cols), names


def phase_block(origins: np.ndarray, h: int, spec: FeatureSpec):
    t = np.asarray(origins) + h
    if not spec.periods:
        return np.empty((len(t), 0)), []
    cols = [np.floor(np.mod(t, p)) for p in spec.periods]
    return np.column_stack(cols), [f"phase_{p:g}" for p in spec.periods]


def tree_matrix(z: np.ndarray, origins: np.ndarray, hs, spec: FeatureSpec, with_target: bool):
    """Stacked design for tree models: one row per (origin, horizon), horizon as a feature."""
    origins = np.asarray(origins)
    rel, base, vol = origin_block(z, origins, spec)
    names = spec.lag_names() + ["level_vol"]
    Xs, ys, hh = [], [], []
    for h in hs:
        sp, sp_names = same_phase_block(z, origins, h, base, spec)
        ph, ph_names = phase_block(origins, h, spec)
        X = np.column_stack([rel, vol, sp, ph, np.full(len(origins), h, dtype=float)])
        Xs.append(X)
        if with_target:
            ys.append(z[origins + h] - base)
        hh.append(np.full(len(origins), h))
    names = names + sp_names + ph_names + ["horizon"]
    return np.vstack(Xs), (np.concatenate(ys) if with_target else None), np.concatenate(hh), base, names


def linear_matrix(z: np.ndarray, origins: np.ndarray, h: int, spec: FeatureSpec, with_target: bool):
    """Design for one horizon of the linear model: lags, same-phase lags, target-phase dummies / Fourier terms."""
    origins = np.asarray(origins)
    rel, base, vol = origin_block(z, origins, spec)
    sp, sp_names = same_phase_block(z, origins, h, base, spec)
    sp = np.nan_to_num(sp, nan=0.0)
    cols = [rel, vol[:, None], sp]
    names = spec.lag_names() + ["level_vol"] + sp_names
    t = origins + h
    for p in spec.periods:
        ip = int(round(p))
        if ip <= spec.one_hot_max and abs(p - ip) < 1e-9:
            ph = np.floor(np.mod(t, p)).astype(int)
            D = np.zeros((len(t), ip - 1))
            for k in range(1, ip):
                D[:, k - 1] = ph == k
            cols.append(D)
            names += [f"phase_{p:g}={k}" for k in range(1, ip)]
        else:
            K = int(min(spec.fourier_k, p // 2))
            F = []
            for k in range(1, K + 1):
                F += [np.sin(2 * np.pi * k * t / p), np.cos(2 * np.pi * k * t / p)]
                names += [f"sin{k}_{p:g}", f"cos{k}_{p:g}"]
            cols.append(np.column_stack(F))
    X = np.column_stack(cols)
    y = (z[origins + h] - base) if with_target else None
    return X, y, base, names
