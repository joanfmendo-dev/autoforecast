"""Rolling-origin plan: tuning origins < selection origins < test origins, with non-overlapping target windows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class Plan:
    tune: List[int]
    select: List[int]
    test: List[int]
    H: int
    T: int
    min_train: int

    @property
    def backtest(self) -> List[int]:
        return self.select + self.test


def make_plan(T: int, H: int, n_tune: int, n_select: int, n_test: int, min_train: int) -> Plan:
    """Origins o_j = T-1-H*k (k = 1..). The newest `n_test` windows are the untouched test set, the `n_select`
    windows before them pick the winner, and `n_tune` windows before those tune hyper-parameters.  If history is
    too short every count is reduced (tuning first, then selection) so the earliest origin keeps `min_train` points."""
    max_windows = (T - 1 - min_train) // H
    if max_windows < 3:                       # very short history: keep the windows, relax the training floor
        floor = 8
        max_windows = (T - 1 - floor) // H
        if max_windows < 2:
            raise ValueError(f"History of {T} steps is too short for a horizon of {H}: need at least {2 * H + 9}.")
        max_windows = min(max_windows, 2)
        n_test, n_select, n_tune = 1, 1, 0
    n_test = max(1, min(n_test, max_windows // 3 or 1))
    avail = max_windows - n_test
    n_sel = max(1, min(n_select, avail))
    n_tu = max(0, min(n_tune, avail - n_sel))
    total = n_test + n_sel + n_tu
    ks = list(range(total, 0, -1))
    origins = [T - 1 - H * k for k in ks]
    return Plan(tune=origins[:n_tu], select=origins[n_tu:n_tu + n_sel], test=origins[n_tu + n_sel:], H=H, T=T,
                min_train=min_train)
