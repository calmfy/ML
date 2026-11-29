import numpy as np
import pytest

from concrete_strength import data, models, trend_stage


@pytest.fixture(scope="module")
def d():
    return data.load()


@pytest.mark.parametrize("name", models.FEATURE_SETS)
def test_target_is_not_a_feature(d, name):
    changed = d.table.assign(strength=-1.0)
    np.testing.assert_array_equal(
        models.features(d.table, name), models.features(changed, name)
    )


def test_physical_features(d):
    t = d.table
    X = models.features(t, "physical")
    assert X.shape == (1030, 9)
    np.testing.assert_allclose(X[:, 7], np.log(t.age))
    np.testing.assert_allclose(X[:, 8], t.water / (t.cement + t.slag + t.ash))
    with pytest.raises(ValueError):
        models.features(t, "другие")


@pytest.mark.parametrize(
    "kind,params", [("ridge", {"alpha": 1.0}), ("mlp", {"width": 4, "alpha": 1.0})]
)
def test_fit_ignores_held_out_rows(d, kind, params):
    X, y = models.features(d.table, "physical"), d.table.strength.to_numpy()
    first = models.fit(kind, params, X[:300], y[:300])
    X2, y2 = X.copy(), y.copy()
    X2[300:] *= 100
    y2[300:] = 0
    second = models.fit(kind, params, X2[:300], y2[:300])
    np.testing.assert_allclose(first.predict(X), second.predict(X))


def test_unknown_model():
    with pytest.raises(ValueError):
        models.make_model("лес", {})


def test_metrics():
    m = models.metrics(np.array([1.0, 3.0]), np.array([2.0, 4.0]))
    assert (m["rmse"], m["mae"], m["bias"], m["r2"]) == (1.0, 1.0, 1.0, 0.0)


def test_max_drop_and_rise():
    values = np.array([[1.0, 5.0, 3.0, 6.0], [1.0, 2.0, 3.0, 4.0]])
    assert trend_stage.max_drop(values).tolist() == [2.0, 0.0]
    assert trend_stage.max_rise(values).tolist() == [5.0, 3.0]


def test_age_grid_contains_reference_ages():
    ages = trend_stage.age_grid(120)
    assert ages[0] == 1 and ages[-1] == 365
    assert {3.0, 28.0} <= set(ages)
    assert np.all(np.diff(ages) > 0)


def test_example_mixes_follow_rule(d):
    shown = trend_stage.example_mixes(d)
    counts = d.table.groupby(d.exact_mix).age.nunique()
    ratio = models.water_binder(trend_stage.mixes(d))
    assert len(set(shown)) == 4 and all(counts[m] >= 5 for m in shown)
    assert np.all(np.diff(ratio[shown]) > 0)
