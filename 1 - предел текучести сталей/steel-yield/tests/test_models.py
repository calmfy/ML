import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from steel_yield.evaluate import evaluate_split
from steel_yield.models import MinNormOLS, build_models
from steel_yield.stability import verdict, vif

GRIDS = {
    "ridge": [-3, 1, 5],
    "lasso": [-2, 1, 4],
    "enet": [-2, 1, 4],
    "enet_l1_ratio": [0.5],
    "poly_degree": [1, 2],
    "poly_ridge": [-2, 1, 4],
}


def make(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series(2 * X.a - X.b + 5 + rng.normal(scale=0.1, size=n))
    return X, y


def test_min_norm_ols_matches_sklearn_on_full_rank():
    X, y = make()
    ours, ref = MinNormOLS().fit(X, y), LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_)
    assert ours.intercept_ == pytest.approx(ref.intercept_)


def test_min_norm_ols_splits_duplicated_column():
    X, y = make()
    X["a2"] = X.a
    m = MinNormOLS().fit(X, y)
    assert m.rank_ == 3
    assert m.coef_[0] == pytest.approx(m.coef_[3])
    assert m.coef_[0] + m.coef_[3] == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize("name", ["ols_full", "ridge", "lasso", "poly"])
def test_test_targets_do_not_influence_training(name):
    """Изменение y на тесте не меняет ни подбор, ни предсказания."""
    X, y = make()
    spec = build_models(GRIDS)[name]
    train, test = next(KFold(4).split(X))
    row, pred = evaluate_split(spec, X, y, train, test, 3, 1)
    corrupted = y.copy()
    corrupted.iloc[test] = 1e6
    row2, pred2 = evaluate_split(spec, X, corrupted, train, test, 3, 1)
    np.testing.assert_array_equal(pred, pred2)
    assert row["params"] == row2["params"] and row["cv_rmse"] == row2["cv_rmse"]


def test_vif_detects_exact_collinearity():
    X, _ = make()
    X["d"] = X.a + X.b
    v = vif(X)
    assert np.isinf(v[["a", "b", "d"]]).all() and v.c < 1.2


@pytest.mark.parametrize(
    "pos, neg, expected, text",
    [
        (0.96, 0.04, 1, "поддержана"),
        (0.96, 0.04, -1, "опровергнута"),
        (0.7, 0.3, 1, "не определена"),
        (0.0, 0.96, -1, "поддержана"),
    ],
)
def test_verdict(pos, neg, expected, text):
    row = {"share_positive": pos, "share_negative": neg}
    assert verdict(row, expected) == text
