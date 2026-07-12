"""Bootstrap (resample-with-replacement) distributions of outcome metrics."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from mc.metrics import total_pnl, profit_factor, max_drawdown, win_rate


def bootstrap(pnls: Sequence[float], n_sims: int = 10000,
              horizon: int | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    arr = np.asarray(pnls, dtype=float)
    h = horizon or len(arr)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_sims) for k in ("total_pnl", "profit_factor", "max_drawdown", "win_rate")}
    for i in range(n_sims):
        # mc.metrics functions expect a plain Sequence[float]; win_rate's `if not pnls`
        # empty-check raises on a numpy array's ambiguous truth value, so convert here.
        sample = rng.choice(arr, size=h, replace=True).tolist()
        out["total_pnl"][i] = total_pnl(sample)
        out["profit_factor"][i] = profit_factor(sample)
        out["max_drawdown"][i] = max_drawdown(sample)
        out["win_rate"][i] = win_rate(sample)
    return out


def summarize(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    return {
        "mean": float(finite.mean()),
        "p5": float(np.percentile(finite, 5)),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
    }
