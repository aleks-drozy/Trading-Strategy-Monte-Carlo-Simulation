"""End-to-end Monte Carlo run: results.json + charts from the real FYP trades."""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.schema import from_tradingview_csv, pnls as to_pnls
from mc.metrics import total_pnl, profit_factor, max_drawdown, win_rate, equity_curve
from mc.bootstrap import bootstrap, summarize
from mc.reshuffle import reshuffle
from mc.ruin import drawdown_breach_probability

# Drawdown-risk is conditional on account size + fixed 1-contract sizing, so we SWEEP a grid
# rather than report a single point (one figure is an artifact of the chosen account size).
CAPITAL_SWEEP = [25_000.0, 50_000.0, 100_000.0]
THRESHOLD_SWEEP = [0.10, 0.20]
POSITION_BASIS = {
    "contracts": 1,
    "instrument": "NQ futures",
    "approx_notional_usd": 430_000,
    "note": ("per-trade P&L is fixed-$ for 1 contract; breach probability is conditional on account "
             "size and this sizing (a $100k account against ~$430k notional is heavily leveraged)."),
}


def _break_even(boot: dict) -> dict:
    """Honest 'is there an edge' summary: fraction of resampled 72-trade runs at/below break-even.
    The bootstrap measures the SPREAD of a 72-trade run, not significance vs a no-edge null."""
    return {
        "p_profit_factor_le_1": float(np.mean(boot["profit_factor"] <= 1.0)),
        "p_total_pnl_le_0": float(np.mean(boot["total_pnl"] <= 0.0)),
    }


def run_analysis(csv_path: str = "data/NQ1_optimised.csv",
                 n_sims: int = 10000, seed: int = 0) -> dict:
    p = to_pnls(from_tradingview_csv(csv_path))
    boot = bootstrap(p, n_sims=n_sims, seed=seed)
    resh = reshuffle(p, n_sims=n_sims, seed=seed)
    ruin_sweep = [
        {"start_capital": cap, "threshold_pct": thr,
         "breach_probability": drawdown_breach_probability(p, cap, thr, n_sims=n_sims, seed=seed)}
        for cap in CAPITAL_SWEEP for thr in THRESHOLD_SWEEP
    ]
    return {
        "n_trades": len(p),
        "n_sims": n_sims,
        "seed": seed,
        "observed": {
            "total_pnl": total_pnl(p),
            "profit_factor": profit_factor(p),
            "max_drawdown": max_drawdown(p),
            "win_rate": win_rate(p),
        },
        "bootstrap": {k: summarize(v) for k, v in boot.items()},
        "break_even": _break_even(boot),
        "reshuffle": {k: summarize(v) for k, v in resh.items()},
        "ruin_sweep": ruin_sweep,
        "position_basis": POSITION_BASIS,
    }


def _save_charts(csv_path: str, n_sims: int, seed: int) -> None:
    os.makedirs("charts", exist_ok=True)
    p = to_pnls(from_tradingview_csv(csv_path))
    boot = bootstrap(p, n_sims=n_sims, seed=seed)
    resh = reshuffle(p, n_sims=n_sims, seed=seed)

    def _hist(values, title, fname, observed=None):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values[np.isfinite(values)], bins=50, color="#2dd4bf", alpha=0.85)
        if observed is not None:
            ax.axvline(observed, color="#f87171", lw=2, label=f"observed = {observed:,.2f}")
            ax.legend()
        ax.set_title(title)
        fig.tight_layout(); fig.savefig(f"charts/{fname}", dpi=130); plt.close(fig)

    _hist(boot["profit_factor"], "Bootstrap profit factor (n=%d)" % n_sims,
          "bootstrap_profit_factor.png", observed=profit_factor(p))
    _hist(boot["total_pnl"], "Bootstrap total P&L", "bootstrap_total_pnl.png",
          observed=total_pnl(p))
    _hist(resh["max_drawdown"], "Max drawdown across trade orderings",
          "reshuffle_max_drawdown.png", observed=max_drawdown(p))

    # equity fan: observed curve vs a few reshuffled paths
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(seed)
    for _ in range(40):
        ax.plot(equity_curve(rng.permutation(p)), color="#334155", alpha=0.25, lw=0.8)
    ax.plot(equity_curve(p), color="#2dd4bf", lw=2.2, label="observed order")
    ax.set_title("Equity curve — observed vs reshuffled orderings")
    ax.legend(); fig.tight_layout(); fig.savefig("charts/equity_fan.png", dpi=130); plt.close(fig)

    # ruin sweep: breach probability vs account size, one line per drawdown threshold
    fig, ax = plt.subplots(figsize=(7, 4))
    for thr in THRESHOLD_SWEEP:
        ys = [drawdown_breach_probability(p, cap, thr, n_sims=n_sims, seed=seed) for cap in CAPITAL_SWEEP]
        ax.plot(CAPITAL_SWEEP, ys, marker="o", label=f"{int(thr * 100)}% drawdown")
    ax.set_xlabel("account size (USD)"); ax.set_ylabel("breach probability")
    ax.set_title("Drawdown-breach probability by account size (1 NQ contract)")
    ax.legend(); fig.tight_layout(); fig.savefig("charts/ruin_sweep.png", dpi=130); plt.close(fig)


def main() -> None:
    results = run_analysis()
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    _save_charts("data/NQ1_optimised.csv", n_sims=results["n_sims"], seed=results["seed"])
    print("Wrote results.json and charts/*.png")


if __name__ == "__main__":
    main()
