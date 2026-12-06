"""Gradient boosting for squared loss on top of RegressionTree."""
from __future__ import annotations

import numpy as np

from .tree import RegressionTree


class GradientBoostingRegressor:
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_leaf: int = 5,
                 subsample: float = 1.0, seed: int = 0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed
        self.trees: list[RegressionTree] = []
        self.train_mse: list[float] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.base_ = float(y.mean())
        pred = np.full(len(y), self.base_)
        self.trees = []
        self.train_mse = []
        n = len(y)
        for _ in range(self.n_estimators):
            residual = y - pred
            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(2, int(n * self.subsample)), replace=False)
            else:
                idx = np.arange(n)
            tree = RegressionTree(self.max_depth, self.min_samples_leaf).fit(X[idx], residual[idx])
            pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
            self.train_mse.append(float(((y - pred) ** 2).mean()))
        return self

    def staged_predict(self, X):
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.base_)
        yield pred.copy()
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
            yield pred.copy()

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.base_)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(X)
        return pred
