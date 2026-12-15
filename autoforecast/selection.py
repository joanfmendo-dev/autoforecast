"""Winner selection: lowest mean MASE on selection origins, ties broken towards the simplest model."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import stats


def decide(score_by_model: Dict[str, np.ndarray], complexity: Dict[str, int], margin: float):
    """score_by_model: per-origin MASE vectors. Returns (winner, tie_table).

    A model ties with the leader if its mean is within `margin` of it, or if a paired t-test on per-origin MASE
    cannot separate them (p >= 0.10) and the gap is below 5 x margin. The simplest model in the tie set wins."""
    means = {k: float(np.mean(v)) for k, v in score_by_model.items()}
    best = min(means, key=means.get)
    rows = []
    tied = []
    for k, v in score_by_model.items():
        gap = (means[k] - means[best]) / max(means[best], 1e-12)
        if k == best:
            p = np.nan
        else:
            d = np.asarray(v) - np.asarray(score_by_model[best])
            if len(d) > 2 and np.std(d) > 1e-12:
                p = float(stats.ttest_1samp(d, 0.0).pvalue)
            else:
                p = np.nan
        is_tie = (k == best) or gap < margin or (np.isfinite(p) and p >= 0.10 and gap < 5 * margin)
        rows.append(dict(model=k, mean_mase=means[k], gap_vs_best=gap, p_value=p, tied=is_tie,
                         complexity=complexity[k]))
        if is_tie:
            tied.append(k)
    winner = min(tied, key=lambda k: (complexity[k], means[k]))
    return winner, best, rows
