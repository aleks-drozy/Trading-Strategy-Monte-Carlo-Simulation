import numpy as np
from sklearn.pipeline import Pipeline
from ml.model import make_model, make_tree

def test_logreg_pipeline_fits_and_predicts_proba():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)); y = (X[:, 0] > 0).astype(int)
    m = make_model(seed=0)
    assert isinstance(m, Pipeline)
    m.fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert p.min() >= 0.0 and p.max() <= 1.0

def test_tree_is_shallow_and_deterministic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4)); y = (X[:, 1] > 0).astype(int)
    t1 = make_tree(seed=0).fit(X, y); t2 = make_tree(seed=0).fit(X, y)
    assert t1.get_params()["max_depth"] == 3
    assert (t1.predict(X) == t2.predict(X)).all()
