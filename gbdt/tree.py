"""A small CART regression tree with variance-reduction splits."""
from __future__ import annotations

import numpy as np


class RegressionTree:
    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.tree = None
        self.n_splits_evaluated = 0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_features = X.shape[1]
        self.tree = self._build(X, y, depth=0)
        return self

    def _build(self, X, y, depth):
        node = {"value": float(y.mean())}
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node
        split = self._best_split(X, y)
        if split is None:
            return node
        feature, thr = split
        mask = X[:, feature] <= thr
        node["feature"] = feature
        node["threshold"] = thr
        node["left"] = self._build(X[mask], y[mask], depth + 1)
        node["right"] = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y):
        """Exact best split per feature using sorted prefix sums (O(p n log n))."""
        n, p = X.shape
        total = float(((y - y.mean()) ** 2).sum())
        min_leaf = self.min_samples_leaf
        best = None
        for f in range(p):
            order = np.argsort(X[:, f], kind="mergesort")
            xs = X[order, f]
            ys = y[order]
            cs = np.cumsum(ys)
            cs2 = np.cumsum(ys * ys)
            left_n = np.arange(1, n)
            right_n = n - left_n
            valid = (left_n >= min_leaf) & (right_n >= min_leaf) & (xs[1:] > xs[:-1])
            if not valid.any():
                continue
            self.n_splits_evaluated += int(valid.sum())
            sse_left = cs2[:-1] - cs[:-1] ** 2 / left_n
            sse_right = (cs2[-1] - cs2[:-1]) - (cs[-1] - cs[:-1]) ** 2 / right_n
            gain = np.where(valid, total - (sse_left + sse_right), -np.inf)
            j = int(np.argmax(gain))
            if best is None or gain[j] > best[0]:
                best = (float(gain[j]), f, float((xs[j] + xs[j + 1]) / 2.0))
        if best is None:
            return None
        return best[1], best[2]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X), dtype=float)
        self._predict(self.tree, X, np.arange(len(X)), out)
        return out

    def _predict(self, node, X, idx, out):
        if "feature" not in node:
            out[idx] = node["value"]
            return
        mask = X[idx, node["feature"]] <= node["threshold"]
        self._predict(node["left"], X, idx[mask], out)
        self._predict(node["right"], X, idx[~mask], out)
