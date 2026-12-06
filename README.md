# gradient-boosting-from-scratch

Gradient boosting for squared loss, written from scratch on top of a small CART regression tree. No sklearn in the model code; sklearn only appears in the demo as a reference point.

## What is here

- `gbdt/tree.py` - `RegressionTree`: exact best-split search per feature using sorted prefix sums, `min_samples_leaf`, `max_depth`.
- `gbdt/boosting.py` - `GradientBoostingRegressor`: mean baseline, residual fitting, learning rate, optional row subsampling, `train_mse` per iteration, `staged_predict`.
- `tests/test_gbdt.py` - stump equals the mean, a step function is fit exactly, leaf count respects depth, train MSE falls, staged predictions match the final model, determinism.
- `demo.py` - Friedman-1 style target, sklearn comparison, learning-rate and depth sweeps, subsampling.

## Run it

```
pip install numpy scikit-learn pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
target: Friedman-1 style function, 800 rows, 5 features, noise sd 0.5
train 600 rows, test 200 rows
predict-the-mean baseline: test RMSE 4.026

our GBM: 200 trees, depth 3, lr 0.05
  fit time 0.37s
  train RMSE 0.608, test RMSE 1.125
  train RMSE by tree: 1:16.502, 5:12.662, 10:9.487, 25:4.897, 50:2.219, 100:0.845, 200:0.369
  sklearn, same settings: train 0.599, test 1.144 (fit 0.25s)

learning rate, 100 trees each
      lr  train RMSE  test RMSE
    0.01       2.457      2.543
    0.05       0.919      1.366
     0.2       0.438      1.062
     1.0       0.182      1.512

tree depth, 200 trees, lr 0.05
   depth  train RMSE  test RMSE
       1       1.604      1.798
       2       0.937      1.322
       3       0.608      1.125
       6       0.157      1.143

row subsampling 0.5, 300 trees: train 0.441, test 0.892
```

Tests: `8 passed in 0.35s`

## What the numbers say

- 200 trees at depth 3 and lr 0.05 land at test RMSE 1.125, close to sklearn's 1.144 with identical settings, and both are far below the predict-the-mean baseline of 4.026.
- Train RMSE keeps falling (16.5 after one tree, 0.37 after 200) while test RMSE bottoms out around 1.1. That gap is the usual boosting overfit and the reason for early stopping on a validation set.
- lr 1.0 drives train RMSE to 0.182 but test RMSE back up to 1.512; lr 0.2 gives the best test RMSE in this sweep (1.062) with 100 trees.
- Depth 6 cuts train RMSE to 0.157 and does nothing for test RMSE (1.143). Depth 1 (stumps) underfits badly at 1.798.
- Row subsampling at 0.5 with 300 trees gives the best test RMSE in the whole run: 0.892. That is one seed, so treat it as an observation, not a tuned result.

## Limits

- Squared loss only. No classification, no quantile or Huber loss, no regularisation of leaf values, no early stopping, no categorical features or missing values.
- Exact split search is O(p n log n) per node, which is fine for the sizes here and too slow for wide data; real libraries use histogram binning.
- One data set, one seed per configuration. The sweep numbers show the shape of the trade-off, not a recommended hyper-parameter set.
