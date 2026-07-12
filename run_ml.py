"""End-to-end ML take/skip study: ml_results.json + charts from the real ~167 trades."""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from data.combine import load_combined_trades
from ml.market import load_ndx_daily
from ml.features import build_features
from ml.model import make_model, make_tree
from ml.evaluate import walk_forward, regime_split, random_skip_baseline, economic_summary


def _features():
    return build_features(load_combined_trades(), load_ndx_daily())


def run_ml_analysis(seed: int = 0) -> dict:
    X, y, meta = _features()
    times, pnl = meta["entry_time"], meta["pnl"]
    wf = walk_forward(X, y, times, pnl, lambda: make_model(seed))
    wf_tree = walk_forward(X, y, times, pnl, lambda: make_tree(seed))
    oos = wf.pop("_oos")                       # same universe the model chose from
    wf_tree.pop("_oos")
    rand = random_skip_baseline(oos["pnl"], n_taken=wf["filtered"]["n"], seed=seed)
    return {
        "n_trades_used": int(len(X)), "seed": seed,
        "feature_names": list(X.columns),
        "take_all": economic_summary(list(pnl)),
        "walk_forward_logreg": wf,
        "walk_forward_tree": wf_tree,
        "regime_split": regime_split(X, y, meta["period"], pnl, lambda: make_model(seed)),
        "random_skip_baseline": rand,
    }


def _save_charts(seed: int = 0) -> None:
    os.makedirs("charts", exist_ok=True)
    X, y, meta = _features()
    wf = walk_forward(X, y, meta["entry_time"], meta["pnl"], lambda: make_model(seed))
    oos = wf["_oos"]
    rand = random_skip_baseline(oos["pnl"], n_taken=wf["filtered"]["n"], seed=seed)

    # 1. feature importance (standardized logistic coefficients on the full fit; illustrative)
    model = make_model(seed).fit(np.asarray(X, float), np.asarray(y, int))
    coefs = model.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([X.columns[i] for i in order], [coefs[i] for i in order], color="#2dd4bf")
    ax.set_title("Logistic coefficients (standardized) — do not over-read at N~167")
    fig.tight_layout(); fig.savefig("charts/ml_feature_importance.png", dpi=130); plt.close(fig)

    # 2. HEADLINE (count-controlled): filtered PF vs the same-count random-skip PF null
    def _cap(v): return min(v, 5.0) if np.isfinite(v) else 5.0
    rpf = rand["profit_factor"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["model-filtered", "random-skip\n(same count, same trades)"],
           [_cap(wf["filtered"]["profit_factor"]), rpf["p50"]], color=["#2dd4bf", "#334155"])
    ax.errorbar(1, rpf["p50"], yerr=[[rpf["p50"] - rpf["p5"]], [rpf["p95"] - rpf["p50"]]],
                fmt="none", ecolor="black", capsize=6, label="random-skip 5-95%")
    ax.axhline(_cap(wf["take_all"]["profit_factor"]), color="#f87171", ls="--",
               label=f"take-all PF={wf['take_all']['profit_factor']:.2f}")
    ax.axhline(1.0, color="#999", ls=":", label="break-even")
    ax.set_ylabel("profit factor (out-of-sample, count-controlled)")
    ax.set_title("Does the model's take/skip beat coin-flip skipping of the same count?")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("charts/ml_pf_vs_random.png", dpi=130); plt.close(fig)

    # 3. ROC on pooled out-of-sample predictions
    fpr, tpr, _ = roc_curve(oos["true"], oos["prob"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2dd4bf", lw=2, label=f"AUC={auc(fpr, tpr):.2f}")
    ax.plot([0, 1], [0, 1], ls="--", color="#999", label="no skill (0.5)")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Walk-forward ROC (pooled out-of-sample)"); ax.legend()
    fig.tight_layout(); fig.savefig("charts/ml_roc.png", dpi=130); plt.close(fig)

    # 4. out-of-sample cumulative P&L: filtered vs take-all
    p = np.array(oos["pnl"]); take = np.array(oos["take"], dtype=bool)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.cumsum(p), color="#334155", lw=2, label="take-all")
    ax.plot(np.cumsum(np.where(take, p, 0.0)), color="#2dd4bf", lw=2, label="model-filtered")
    ax.set_xlabel("out-of-sample trade #"); ax.set_ylabel("cumulative P&L (USD)")
    ax.set_title("Out-of-sample equity: filtered vs take-all"); ax.legend()
    fig.tight_layout(); fig.savefig("charts/ml_equity_curve.png", dpi=130); plt.close(fig)


def _json_safe(o):
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_json_safe(v) for v in o]
    return o


def main() -> None:
    results = run_ml_analysis()
    with open("ml_results.json", "w", encoding="utf-8") as fh:
        json.dump(_json_safe(results), fh, indent=2)   # inf (all-wins PF) -> null for strict JSON
    _save_charts(results["seed"])
    print("Wrote ml_results.json and charts/ml_*.png")


if __name__ == "__main__":
    main()
