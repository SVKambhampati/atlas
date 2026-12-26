import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from atlas.planner.policies import _FastTrees


def test_fast_trees_match_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 6))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = np.nan_to_num(X[:, 0]) * 3 + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(size=2000)
    for loss in ({"loss": "squared_error"}, {"loss": "quantile", "quantile": 0.95}):
        m = HistGradientBoostingRegressor(max_iter=50, random_state=0, **loss).fit(X, y)
        f = _FastTrees(m)
        Xt = rng.normal(size=(300, 6))
        Xt[rng.random(Xt.shape) < 0.1] = np.nan
        np.testing.assert_allclose([f(r.tolist()) for r in Xt], m.predict(Xt), rtol=1e-9, atol=1e-9)
