from run_ml import run_ml_analysis

def test_ml_results_structure_and_same_universe_control():
    r = run_ml_analysis(seed=0)
    assert r["n_trades_used"] >= 130
    for k in ("take_all", "walk_forward_logreg", "walk_forward_tree",
              "regime_split", "random_skip_baseline", "feature_names"):
        assert k in r
    wf = r["walk_forward_logreg"]
    assert {"filtered", "take_all", "accuracy_mean", "majority_class_accuracy",
            "precision_mean", "roc_auc_mean", "per_fold"} <= set(wf)
    assert "_oos" not in wf                                  # raw arrays not persisted
    # the random-skip null is drawn from the SAME universe the model chose from
    assert r["random_skip_baseline"]["n_taken"] == wf["filtered"]["n"]
    assert "profit_factor" in r["random_skip_baseline"]     # PF null band on the primary metric
    assert len(r["feature_names"]) == 12
