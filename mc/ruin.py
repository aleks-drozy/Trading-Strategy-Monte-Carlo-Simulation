"""Probability of breaching a critical drawdown, on a fixed-$ account model."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import max_drawdown


def drawdown_breach_probability(pnls: Sequence[float], start_capital: float,
                                threshold_pct: float, n_sims: int = 10000,
                                horizon: int | None = None, seed: int = 0) -> float:
    arr = np.asarray(pnls, dtype=float)
    h = horizon or len(arr)
    limit = start_capital * threshold_pct
    rng = np.random.default_rng(seed)
    breaches = 0
    for _ in range(n_sims):
        sample = rng.choice(arr, size=h, replace=True)
        if max_drawdown(sample) >= limit:
            breaches += 1
    return breaches / n_sims
