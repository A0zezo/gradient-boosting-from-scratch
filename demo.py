import time

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor as SkGBR

from gbdt import GradientBoostingRegressor

rng = np.random.default_rng(0)
n, p = 800, 5
X = rng.random((n, p))
y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
     + 5 * X[:, 3] + 3 * X[:, 4] + rng.normal(scale=0.5, size=n))
Xtr, ytr, Xte, yte = X[:600], y[:600], X[600:], y[600:]


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


print(f"target: Friedman-1 style function, {n} rows, {p} features, noise sd 0.5")
print(f"train {len(ytr)} rows, test {len(yte)} rows")
print(f"predict-the-mean baseline: test RMSE {rmse(np.full(len(yte), ytr.mean()), yte):.3f}")

t0 = time.perf_counter()
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3).fit(Xtr, ytr)
fit_s = time.perf_counter() - t0
print("\nour GBM: 200 trees, depth 3, lr 0.05")
print(f"  fit time {fit_s:.2f}s")
print(f"  train RMSE {rmse(model.predict(Xtr), ytr):.3f}, test RMSE {rmse(model.predict(Xte), yte):.3f}")
marks = [1, 5, 10, 25, 50, 100, 200]
print("  train RMSE by tree: " + ", ".join(f"{i}:{model.train_mse[i - 1]:.3f}" for i in marks))

t0 = time.perf_counter()
sk = SkGBR(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=0).fit(Xtr, ytr)
sk_s = time.perf_counter() - t0
print(f"  sklearn, same settings: train {rmse(sk.predict(Xtr), ytr):.3f}, "
      f"test {rmse(sk.predict(Xte), yte):.3f} (fit {sk_s:.2f}s)")

print("\nlearning rate, 100 trees each")
print(f"  {'lr':>6} {'train RMSE':>11} {'test RMSE':>10}")
for lr in (0.01, 0.05, 0.2, 1.0):
    m = GradientBoostingRegressor(n_estimators=100, learning_rate=lr, max_depth=3).fit(Xtr, ytr)
    print(f"  {lr:>6} {rmse(m.predict(Xtr), ytr):>11.3f} {rmse(m.predict(Xte), yte):>10.3f}")

print("\ntree depth, 200 trees, lr 0.05")
print(f"  {'depth':>6} {'train RMSE':>11} {'test RMSE':>10}")
for d in (1, 2, 3, 6):
    m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=d).fit(Xtr, ytr)
    print(f"  {d:>6} {rmse(m.predict(Xtr), ytr):>11.3f} {rmse(m.predict(Xte), yte):>10.3f}")

m = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                              subsample=0.5, seed=1).fit(Xtr, ytr)
print(f"\nrow subsampling 0.5, 300 trees: train {rmse(m.predict(Xtr), ytr):.3f}, "
      f"test {rmse(m.predict(Xte), yte):.3f}")
