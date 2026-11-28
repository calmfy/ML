import numpy as np
import pytest

from steel_yield import data, features

RADIUS = "radius_miracle_pm"


@pytest.fixture(scope="module")
def loaded():
    fractions, y = data.load_steels()
    return fractions, y, data.load_elements()


def test_dataset_shape_and_ranges(loaded):
    fractions, y, _ = loaded
    assert fractions.shape == (312, 14) and len(y) == 312
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0, atol=1e-12)
    assert (fractions >= 0).all().all()
    assert y.min() == pytest.approx(1005.9) and y.max() == pytest.approx(2510.3)


def test_fractions_are_atomic(loaded):
    """Обратный пересчёт в массовые % даёт 'круглые' значения-заглушки (0.01 %)."""
    fractions, _, elements = loaded
    mass = fractions * elements.loc[fractions.columns, "atomic_mass_u"]
    wt = 100 * mass.div(mass.sum(axis=1), axis=0)
    for element in ["Mn", "Si", "Nb"]:
        assert wt[element].round(3).mode()[0] == pytest.approx(0.01)


@pytest.mark.parametrize("bad", ["", "Fe0.5C", "Fe0.5Fe0.5", "Fe0.2C0.1", "fe1.0"])
def test_bad_formula_rejected(bad):
    with pytest.raises(ValueError):
        data.parse_formula(bad)


def test_descriptors_for_binary_alloy(loaded):
    _, _, elements = loaded
    import pandas as pd

    f = pd.DataFrame({"Fe": [0.75, 1.0], "Ni": [0.25, 0.0]})
    d = features.descriptors(f, elements, RADIUS)
    a, b = elements.loc["Fe", "atomic_number"], elements.loc["Ni", "atomic_number"]
    assert d.mean_Z[0] == pytest.approx(0.75 * a + 0.25 * b)
    assert d.std_Z[0] == pytest.approx(np.sqrt(0.75 * 0.25) * abs(a - b))
    assert d.std_Z[1] == 0 and d.std_radius[1] == 0


def test_means_are_exact_linear_combinations(loaded):
    fractions, _, elements = loaded
    X = features.full_features(fractions, elements, RADIUS)
    A = np.c_[np.ones(len(X)), X.filter(regex="^x_")]
    for column in ["mean_mass", "mean_Z", "mean_chi", "mean_radius"]:
        coef = np.linalg.lstsq(A, X[column], rcond=None)[0]
        np.testing.assert_allclose(A @ coef, X[column], rtol=1e-10)
    assert X.shape[1] == 21 and np.linalg.matrix_rank(X - X.mean(), tol=1e-8) == 17


def test_features_do_not_depend_on_other_rows(loaded):
    """Нет утечки: признаки части выборки равны признакам из полной."""
    fractions, _, elements = loaded
    part = fractions.iloc[10:20]
    for build in (
        lambda f: features.full_features(f, elements, RADIUS),
        features.physical_features,
    ):
        np.testing.assert_allclose(build(part), build(fractions).loc[part.index])
