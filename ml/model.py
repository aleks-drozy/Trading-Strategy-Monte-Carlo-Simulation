"""Small, regularized models — deliberately simple for N~167 (no gradient-boosting)."""
from __future__ import annotations
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def make_model(seed: int = 0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=seed)),
    ])


def make_tree(seed: int = 0) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=3, random_state=seed)
