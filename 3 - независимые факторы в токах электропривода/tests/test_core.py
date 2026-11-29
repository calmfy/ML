import numpy as np
import pytest

from drive_factors import core
from drive_factors.embed_stage import neighbour_purity
from drive_factors.extra_stage import distinct_columns
from drive_factors.fa_stage import congruence


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    mixing = rng.normal(size=(6, 6))
    return rng.normal(size=(400, 6)) @ mixing + 5.0


@pytest.mark.parametrize("name", ["standard", "robust", "asinh", "quantile"])
def test_fit_uses_training_rows_only(table, name):
    train = table[:300]
    s1, p1 = core.fit_pca(train, name)
    changed = table.copy()
    changed[300:] *= 1000
    s2, p2 = core.fit_pca(changed[:300], name)
    np.testing.assert_allclose(p1.components_, p2.components_)
    np.testing.assert_allclose(s1.transform(table), s2.transform(table))
    np.testing.assert_allclose(p1.mean_, s1.transform(train).mean(axis=0))


def test_unknown_scaler():
    with pytest.raises(ValueError):
        core.make_scaler("другой")


def test_reconstruction_matches_inverse_transform(table):
    s, pca = core.fit_pca(table[:300])
    Z = s.transform(table[300:])
    errors = core.reconstruction_errors(pca, Z)
    relative = errors["relative"]
    assert relative[0] == pytest.approx(1.0)
    assert relative[-1] == pytest.approx(0.0, abs=1e-10)
    assert np.all(np.diff(relative) <= 1e-12)
    k = 3
    P = pca.components_[:k]
    back = pca.mean_ + (Z - pca.mean_) @ P.T @ P
    expected = ((Z - back) ** 2).sum() / ((Z - pca.mean_) ** 2).sum()
    assert relative[k] == pytest.approx(expected)


def test_n_for_variance(table):
    _, pca = core.fit_pca(table)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k = core.n_for_variance(pca, 0.9)
    assert cumulative[k - 1] >= 0.9
    assert k == 1 or cumulative[k - 2] < 0.9


def test_parallel_analysis_finds_one_common_factor():
    rng = np.random.default_rng(1)
    common = rng.normal(size=(1000, 1))
    Z = common + 0.5 * rng.normal(size=(1000, 5))
    assert core.parallel_analysis(Z, 30, 0)[0] == 1


def test_eta_squared_limits():
    groups = np.repeat([0, 1], 500)
    noise = np.random.default_rng(0).normal(size=1000)
    values = np.column_stack([groups.astype(float), noise])
    separated, random = core.eta_squared(values, groups)
    assert separated == pytest.approx(1.0)
    assert random < 0.02


def test_congruence_ignores_order_and_sign():
    a = np.random.default_rng(0).normal(size=(3, 10))
    b = a[[2, 0, 1]] * np.array([[-1.0], [1.0], [-1.0]])
    np.testing.assert_allclose(congruence(a, b), 1.0)


def test_neighbour_purity():
    points = np.r_[np.arange(10.0), np.arange(100.0, 110.0)][:, None]
    assert neighbour_purity(points, np.repeat([0, 1], 10)) == 1.0


def test_distinct_columns_drops_copies():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 200))
    Z = np.column_stack([a, 2 * a, b, -b])
    assert distinct_columns(Z) == [0, 2]
