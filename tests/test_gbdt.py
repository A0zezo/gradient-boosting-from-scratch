import numpy as np
import pytest

from gbdt import GradientBoostingRegressor, RegressionTree


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.random((300, 4))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 3 * X[:, 3]
    return X, y


def test_stump_predicts_the_mean(data):
    X, y = data
    tree = RegressionTree(max_depth=0).fit(X, y)
    assert np.allclose(tree.predict(X), y.mean())


def test_tree_fits_a_step_function():
    X = np.linspace(0, 1, 200).reshape(-1, 1)
    y = np.where(X[:, 0] < 0.5, 0.0, 10.0)
    tree = RegressionTree(max_depth=2, min_samples_leaf=5).fit(X, y)
    mse = ((tree.predict(X) - y) ** 2).mean()
    assert mse < 0.5


def test_tree_depth_limits_number_of_leaves(data):
    X, y = data
    tree = RegressionTree(max_depth=2, min_samples_leaf=5).fit(X, y)
    leaves = []

    def walk(node):
        if "feature" not in node:
            leaves.append(node["value"])
            return
        walk(node["left"])
        walk(node["right"])

    walk(tree.tree)
    assert len(leaves) <= 4


def test_boosting_reduces_train_mse(data):
    X, y = data
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3).fit(X, y)
    assert len(model.train_mse) == 100
    assert model.train_mse[-1] < 0.3 * model.train_mse[0]


def test_more_trees_do_not_hurt_on_train(data):
    X, y = data
    small = GradientBoostingRegressor(n_estimators=5).fit(X, y)
    big = GradientBoostingRegressor(n_estimators=60).fit(X, y)
    assert big.train_mse[-1] <= small.train_mse[-1]


def test_staged_predict_matches_final(data):
    X, y = data
    model = GradientBoostingRegressor(n_estimators=7, learning_rate=0.2).fit(X, y)
    stages = list(model.staged_predict(X))
    assert len(stages) == 8
    assert np.allclose(stages[-1], model.predict(X))


def test_deterministic_with_same_seed(data):
    X, y = data
    a = GradientBoostingRegressor(n_estimators=20, subsample=0.7, seed=3).fit(X, y)
    b = GradientBoostingRegressor(n_estimators=20, subsample=0.7, seed=3).fit(X, y)
    assert np.allclose(a.predict(X), b.predict(X))


def test_predictions_are_finite(data):
    X, y = data
    model = GradientBoostingRegressor(n_estimators=15).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))
    assert model.predict(X[:3]).shape == (3,)
