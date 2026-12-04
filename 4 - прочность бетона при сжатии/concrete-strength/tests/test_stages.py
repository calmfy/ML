"""Отложенная выборка, кластеризация и формулы возраста."""

import numpy as np
import pandas as pd
import pytest

from concrete_strength import age_stage, arch_stage, cluster_stage, compare_stage, data


@pytest.fixture(scope="module")
def d():
    return data.load()


@pytest.mark.parametrize("split", ["record", "mix"])
def test_holdout_is_disjoint_and_about_a_fifth(d, split):
    train, test = compare_stage.holdout(d, split, 0)
    groups = getattr(d, split)
    assert not set(groups[train]) & set(groups[test])
    assert len(train) + len(test) == len(d.table)
    assert 0.15 < len(test) / len(d.table) < 0.25
    counts = np.bincount(data.age_bins(d.table.age.to_numpy()[test]), minlength=7)
    assert counts.min() >= 8


def test_holdout_depends_on_seed(d):
    first = compare_stage.holdout(d, "record", 0)[1]
    second = compare_stage.holdout(d, "record", 1)[1]
    assert not np.array_equal(first, second)


def test_architectures_keep_best_alpha_per_shape():
    candidates = [
        {"layers": [8], "activation": "tanh", "alpha": 0.1},
        {"layers": [8], "activation": "tanh", "alpha": 1.0},
        {"layers": [8], "activation": "relu", "alpha": 0.1},
    ]
    results = [(5.0, 0, 1), (4.0, 0, 1), (6.0, 0, 1)]
    best = compare_stage.architectures(candidates, results)
    assert [(p["activation"], p["alpha"]) for p, _ in best] == [
        ("tanh", 1.0),
        ("relu", 0.1),
    ]


def test_cluster_rules_follow_config():
    scan = pd.DataFrame(
        {
            "method": [
                "kmeans",
                "kmeans",
                "ward",
                "ward",
                "dbscan",
                "dbscan",
                "dbscan",
            ],
            "param": [2, 3, 2, 3, 0.5, 0.9, 1.3],
            "n_clusters": [2, 3, 2, 3, 4, 3, 2],
            "noise_share": [0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.5],
            "silhouette": [0.2, 0.3, 0.2, 0.25, 0.3, 0.4, 0.9],
        }
    )
    cfg = {"cluster": {"dbscan_max_noise": 0.25}}
    assert cluster_stage.choose(scan, cfg) == (3, 0.9)


def test_cluster_input_has_no_age_and_one_row_per_mix(d):
    recipe, Z = cluster_stage.standardized(d)
    assert recipe.shape == (d.exact_mix.max() + 1, 7)
    assert "age" not in recipe.columns
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-9)


def test_silhouette_needs_two_clusters():
    Z = np.array([[0.0], [1.0], [10.0], [11.0]])
    assert np.isnan(cluster_stage.silhouette(Z, np.array([0, 0, 0, 0])))
    assert cluster_stage.silhouette(Z, np.array([0, 0, 1, 1])) > 0.8
    noisy = np.array([0, 0, 1, -1])
    assert not np.isnan(cluster_stage.silhouette(Z, noisy))


def test_laws_recover_known_curve():
    t = np.array([1.0, 3.0, 7.0, 28.0, 90.0])
    s = age_stage.saturation(t, 40.0, 10.0)
    law, start, bounds = age_stage.LAWS["saturation"]
    from scipy.optimize import curve_fit

    popt, _ = curve_fit(law, t, s, p0=start, bounds=bounds)
    np.testing.assert_allclose(popt, [40.0, 10.0], rtol=1e-3)


def test_relative_strength_is_one_at_reference_age(d):
    observed = age_stage.observed_relative(d)
    assert age_stage.REFERENCE_AGE not in observed.age.tolist()
    assert (observed.q25 <= observed["median"]).all()
    assert (observed["median"] <= observed.q75).all()
    row = observed[observed.age == 3.0].iloc[0]
    assert 0.3 < row["median"] < 0.6


def test_subset_best_selects_only_inside_subset():
    candidates = [
        {"layers": [8], "activation": "tanh", "alpha": 0.1},
        {"layers": [8, 8], "activation": "relu", "alpha": 0.1},
        {"layers": [8, 8, 8], "activation": "relu", "alpha": 1.0},
    ]
    results = [(4.0, 0, 1), (5.0, 0, 1), (6.0, 0, 1)]
    pick = {
        k: arch_stage.subset_best(candidates, results, f)
        for k, f in arch_stage.SUBSETS.items()
    }
    assert pick["all"][0] == candidates[0]
    assert pick["multi_layer"] == (candidates[1], 5.0)
    assert pick["relu"] == (candidates[1], 5.0)
    assert pick["one_layer"] == (candidates[0], 4.0)
    assert pick["tanh"] == (candidates[0], 4.0)
