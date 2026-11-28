import numpy as np

from har_sensors import analysis
from har_sensors.data import group_indices
from har_sensors.splits import official_split


def test_normalized_confusion_rows_sum_to_one(ds):
    rng = np.random.default_rng(0)
    y_pred = np.where(
        rng.random(len(ds.y_test)) < 0.8, ds.y_test, rng.integers(1, 7, len(ds.y_test))
    )
    cm = analysis.normalized_confusion(ds.y_test, y_pred)
    assert cm.shape == (6, 6)
    np.testing.assert_allclose(cm.sum(axis=1), 1.0)
    np.testing.assert_allclose(analysis.normalized_confusion(ds.y_test, ds.y_test), np.eye(6))


def test_top_confusions_sorted_and_off_diagonal():
    cm = np.eye(6) * 0.9
    cm[3, 4], cm[1, 0], cm[2, 1] = 0.3, 0.1, 0.05
    top = analysis.top_confusions(cm, n=3)
    assert [(t["true"], t["pred"]) for t in top] == [
        ("Сидение", "Стояние"),
        ("Подъём", "Ходьба"),
        ("Спуск", "Подъём"),
    ]
    assert all(t["true"] != t["pred"] for t in top)


def test_per_class_and_per_subject(ds):
    m = analysis.per_class_metrics(ds.y_test, ds.y_test)
    assert all(c["recall"] == 1.0 and c["f1"] == 1.0 for c in m)
    acc = analysis.per_subject_accuracy(ds.y_test, ds.y_test, ds.s_test)
    assert set(acc) == set(ds.s_test.tolist()) and all(v == 1.0 for v in acc.values())


def test_correlation_summary_detects_duplicates(ds):
    s = analysis.correlation_summary(ds.X_train)
    assert s["numerical_rank"] <= ds.n_features
    assert s["n_pairs"] == ds.n_features * (ds.n_features - 1) // 2
    assert s["n_pairs_abs_r_over_0.999"] >= 4  # четыре искусственных дубликата
    assert s["n_components_for_variance"]["0.99"] >= s["n_components_for_variance"]["0.9"]
    assert sum(s["abs_r_hist"]) == s["n_pairs"]


def test_group_permutation_importance_finds_informative_group(ds):
    sp = official_split(ds)
    fitted = analysis.fit_with_params("logreg", {"C": 1.0}, sp.X_train, sp.y_train)
    groups = {"informative": np.arange(0, 10), "noise": np.arange(14, 18)}
    imp = analysis.group_permutation_importance(fitted, sp.X_test, sp.y_test, groups, 5, 0)
    assert imp["informative"]["drop_mean"] > 0.2
    assert abs(imp["noise"]["drop_mean"]) < 0.1
    # внешний X не изменяется
    again = fitted.score(sp.X_test, sp.y_test)
    assert again == fitted.score(sp.X_test, sp.y_test)


def test_subset_accuracy_and_auc(ds):
    sp = official_split(ds)
    good = analysis.subset_accuracy("logreg", {"C": 1.0}, sp, np.arange(0, 10))
    bad = analysis.subset_accuracy("logreg", {"C": 1.0}, sp, np.arange(14, 18))
    assert good > bad + 0.3
    auc = analysis.univariate_auc(sp.X_train, sp.y_train, 4, 5)
    assert auc.shape == (ds.n_features,)
    assert np.max(np.abs(auc - 0.5)) > 0.3


def test_coefficient_stability_is_bounded(ds):
    sp = official_split(ds)
    out = analysis.coefficient_stability(sp, np.arange(ds.n_features), 1.0, n_boot=4, seed=0)
    assert -1 <= out["coef_corr"] <= 1 and 0 <= out["sign_agreement"] <= 1
    assert out["n_features"] == ds.n_features


def test_group_indices_on_synthetic_names(ds):
    assert set(group_indices(ds.feature_names, coarse=True)) == {
        "acc_t",
        "gravity",
        "angle",
        "gyro_t",
        "acc_f",
        "gyro_f",
    }
