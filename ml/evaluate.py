"""Honest evaluation: walk-forward, regime split, PF uplift vs take-all, same-universe random-skip null."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from mc.metrics import profit_factor, total_pnl, win_rate, max_drawdown


def economic_summary(pnls) -> dict:
    p = list(pnls)
    return {
        "n": len(p),
        "total_pnl": total_pnl(p) if p else 0.0,
        "profit_factor": profit_factor(p) if p else 0.0,
        "win_rate": win_rate(p) if p else 0.0,
        "max_drawdown": max_drawdown(p) if p else 0.0,
    }


def walk_forward(X, y, entry_times, pnl, model_factory, n_splits=5, threshold=0.5) -> dict:
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=int)
    pa = np.asarray(pnl, dtype=float)
    times = pd.to_datetime(pd.Series(list(entry_times)).reset_index(drop=True))
    oos_pnl, oos_true, oos_prob, oos_take, taken = [], [], [], [], []
    accs, aucs, precs, recs, per_fold = [], [], [], [], []
    for tr, te in TimeSeriesSplit(n_splits=n_splits).split(Xa):
        # strict '<' is the causality invariant; entry timestamps are distinct at minute resolution
        # for a one-trade-per-session strategy, so no legitimate boundary tie occurs.
        if not (times.iloc[tr].max() < times.iloc[te].min()):
            raise ValueError("walk-forward leakage: train dates must strictly precede test dates")
        model = model_factory().fit(Xa[tr], ya[tr])
        prob = model.predict_proba(Xa[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        take = prob >= threshold
        oos_pnl.extend(pa[te].tolist()); oos_true.extend(ya[te].tolist())
        oos_prob.extend(prob.tolist()); oos_take.extend(take.tolist())
        taken.extend(pa[te][take].tolist())
        accs.append(float((pred == ya[te]).mean()))
        if len(np.unique(ya[te])) == 2:
            aucs.append(float(roc_auc_score(ya[te], prob)))
        precs.append(float(precision_score(ya[te], pred, zero_division=0)))
        recs.append(float(recall_score(ya[te], pred, zero_division=0)))
        per_fold.append({"n_test": int(len(te)), "n_taken": int(take.sum()),
                         "take_rate": float(take.mean())})
    base = float(np.mean(ya))
    return {
        "n_splits": n_splits, "threshold": threshold,
        "accuracy_mean": float(np.mean(accs)),
        "majority_class_accuracy": max(base, 1 - base),   # no-skill anchor (NOT 0.5)
        "roc_auc_mean": float(np.mean(aucs)) if aucs else None,
        "precision_mean": float(np.mean(precs)),
        "recall_mean": float(np.mean(recs)),
        "per_fold": per_fold,
        "filtered": economic_summary(taken),
        "take_all": economic_summary(oos_pnl),
        "_oos": {"pnl": oos_pnl, "true": oos_true, "prob": oos_prob, "take": oos_take},
    }


def _fit_predict_take(Xtr, ytr, Xte, pte, model_factory, threshold):
    model = model_factory().fit(np.asarray(Xtr, float), np.asarray(ytr, int))
    prob = model.predict_proba(np.asarray(Xte, float))[:, 1]
    take = prob >= threshold
    return {"filtered": economic_summary(np.asarray(pte, float)[take].tolist()),
            "take_all": economic_summary(list(pte))}


def regime_split(X, y, period, pnl, model_factory, threshold=0.5) -> dict:
    period = pd.Series(list(period)).reset_index(drop=True)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(list(y)).reset_index(drop=True)
    pnl = pd.Series(list(pnl)).reset_index(drop=True)
    out_m = period == "out_sample_2023_24"
    in_m = period == "in_sample_2025_26"
    return {
        # realistic FORWARD generalization: train on the earlier losing regime, test on the later winning one
        "train_out_test_in": _fit_predict_take(X[out_m], y[out_m], X[in_m], pnl[in_m], model_factory, threshold),
        # ANTI-CAUSAL symmetry probe: trains on the LATER regime to score the EARLIER one (not deployable)
        "train_in_test_out": _fit_predict_take(X[in_m], y[in_m], X[out_m], pnl[out_m], model_factory, threshold),
    }


def _band(a: np.ndarray) -> dict:
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return {"mean": float("nan"), "p5": float("nan"), "p50": float("nan"), "p95": float("nan")}
    return {"mean": float(finite.mean()), "p5": float(np.percentile(finite, 5)),
            "p50": float(np.percentile(finite, 50)), "p95": float(np.percentile(finite, 95))}


def random_skip_baseline(pnl, n_taken, seed=0, n_boot=1000) -> dict:
    """Same-count random skipping FROM THE SAME UNIVERSE the model was evaluated on.
    Pass the pooled out-of-sample pnl (walk_forward()['_oos']['pnl']), NOT the full sample."""
    pa = np.asarray(pnl, dtype=float)
    k = int(min(n_taken, len(pa)))
    rng = np.random.default_rng(seed)
    totals, pfs, wrs = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        s = pa[rng.choice(len(pa), size=k, replace=False)]
        totals[i] = s.sum(); pfs[i] = profit_factor(s.tolist()); wrs[i] = win_rate(s.tolist())
    return {"n_taken": k, "n_boot": n_boot,
            "total_pnl": _band(totals), "profit_factor": _band(pfs), "win_rate": _band(wrs)}
