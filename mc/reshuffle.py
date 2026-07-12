"""Order-permutation distributions of path-dependent risk metrics."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import max_drawdown, longest_losing_streak


def reshuffle(pnls: Sequence[float], n_sims: int = 10000, seed: int = 0) -> dict[str, np.ndarray]:
    arr = np.asarray(pnls, dtype=float)
    rng = np.random.default_rng(seed)
    dd = np.empty(n_sims)
    streak = np.empty(n_sims)
    for i in range(n_sims):
        perm = rng.permutation(arr)
        dd[i] = max_drawdown(perm)
        streak[i] = longest_losing_streak(perm)
    return {"max_drawdown": dd, "longest_losing_streak": streak}
