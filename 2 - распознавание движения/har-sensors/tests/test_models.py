import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV

from har_sensors.evaluate import tune_and_score
from har_sensors.models import VARIANTS, CorrelationFilter, build_pipeline, param_grid
from har_sensors.splits import cv_splits, official_split


def test_correlation_filter_drops_redundant_columns():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(200, 3))
    X = np.column_stack([base, base[:, 0] * 2 + 1, base[:, 1] + rng.normal(0, 1e-3, 200)])
    f = CorrelationFilter(0.95).fit(X)
    assert f.support_.tolist() == [0, 1, 2]
    assert f.transform(X).shape == (200, 3)


def test_correlation_filter_uses_only_fit_data():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(100, 4))
    B = np.column_stack([A[:, 0], A[:, 0], A[:, 2], A[:, 3]])  # в B колонки 0 и 1 совпадают
    f = CorrelationFilter(0.95).fit(A)
    assert f.support_.tolist() == [0, 1, 2, 3]  # решение принято по A, а не по B
    assert f.transform(B).shape == (100, 4)


def test_correlation_filter_handles_constant_column():
    X = np.column_stack([np.arange(50.0), np.ones(50), np.sin(np.arange(50.0))])
    assert CorrelationFilter(0.95).fit(X).support_.size >= 2


def test_pipeline_structure_scaler_first_clf_last():
    for model in ("logreg", "knn"):
        for variant in VARIANTS:
            names = [n for n, _ in build_pipeline(model, variant).steps]
            assert names[0] == "scaler" and names[-1] == "clf"
            assert ("reduce" in names) == (variant != "full")


def test_invalid_model_or_variant_rejected():
    with pytest.raises(ValueError):
        build_pipeline("svm")
    with pytest.raises(ValueError):
        build_pipeline("knn", "other")
    with pytest.raises(ValueError):
        param_grid("svm", (1.0,), (1,))


def test_scaler_statistics_come_from_training_fold_only(ds):
    sp = official_split(ds)
    folds = cv_splits("subject", sp.y_train, sp.g_train, 3, 0)
    pipe = build_pipeline("logreg")
    search = GridSearchCV(pipe, {"clf__C": [1.0]}, cv=folds, refit=True)
    search.fit(sp.X_train, sp.y_train)
    np.testing.assert_allclose(search.best_estimator_["scaler"].mean_, sp.X_train.mean(axis=0))
    tr, _ = folds[0]
    fold_pipe = build_pipeline("logreg").fit(sp.X_train[tr], sp.y_train[tr])
    np.testing.assert_allclose(fold_pipe["scaler"].mean_, sp.X_train[tr].mean(axis=0))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("model", ["logreg", "knn"])
def test_tune_and_score_every_variant(ds, model, variant):
    sp = official_split(ds)
    res = tune_and_score(
        sp, "subject", model, variant=variant, C=(0.1, 1.0), k=(3, 7), n_folds=3, seed=0
    )
    assert len(res["y_pred"]) == len(sp.y_test)
    assert res["test_accuracy"] > 0.5  # синтетика легко разделима
    assert 1 <= res["n_features_used"] <= ds.n_features
    if variant == "filter":
        assert res["n_features_used"] < ds.n_features  # дубликаты удалены


def test_test_labels_do_not_influence_tuning(ds):
    """Подбор гиперпараметров не должен видеть test: меняем y_test — выбор тот же."""
    from dataclasses import replace

    sp = official_split(ds)
    shuffled = replace(sp, y_test=np.random.default_rng(0).permutation(sp.y_test))
    kwargs = dict(C=(0.01, 1.0, 100.0), k=(1, 5), n_folds=3, seed=0)
    for model in ("logreg", "knn"):
        a = tune_and_score(sp, "subject", model, **kwargs)
        b = tune_and_score(shuffled, "subject", model, **kwargs)
        assert a["best_params"] == b["best_params"]
        assert a["cv_accuracy"] == b["cv_accuracy"]
        assert a["test_accuracy"] != b["test_accuracy"]


TREE_KW = dict(
    C=(1.0,),
    k=(3,),
    n_folds=3,
    seed=0,
    grids={
        "tree_max_depth": (2, 6),
        "tree_min_samples_leaf": (1,),
        "rf_max_features": (0.3,),
        "rf_min_samples_leaf": (1,),
        "hgb_learning_rate": (0.2,),
        "hgb_max_depth": (3,),
    },
    n_estimators=10,
    max_iter=5,
)


def test_tree_models_pipeline_structure_and_variants():
    for model in ("tree", "rf", "hgb"):
        names = [n for n, _ in build_pipeline(model).steps]
        assert names == ["scaler", "clf"]
        with pytest.raises(ValueError):
            build_pipeline(model, "pca")  # только полный набор признаков
        with pytest.raises(ValueError):
            param_grid(model, (1.0,), (1,))  # без сеток нельзя


@pytest.mark.parametrize("model", ["tree", "rf", "hgb"])
def test_tune_and_score_tree_models(ds, model):
    sp = official_split(ds)
    for scheme in ("subject", "window"):
        res = tune_and_score(sp, scheme, model, **TREE_KW)
        assert len(res["y_pred"]) == len(sp.y_test)
        assert res["test_accuracy"] > 0.5
        assert res["n_features_used"] == ds.n_features


@pytest.mark.parametrize("model", ["tree", "rf", "hgb"])
def test_test_labels_do_not_influence_tree_tuning(ds, model):
    from dataclasses import replace

    sp = official_split(ds)
    shuffled = replace(sp, y_test=np.random.default_rng(0).permutation(sp.y_test))
    a = tune_and_score(sp, "subject", model, **TREE_KW)
    b = tune_and_score(shuffled, "subject", model, **TREE_KW)
    assert a["best_params"] == b["best_params"]
    assert a["cv_accuracy"] == b["cv_accuracy"]


def test_tree_models_are_reproducible_by_seed(ds):
    sp = official_split(ds)
    a = tune_and_score(sp, "window", "rf", **TREE_KW)
    b = tune_and_score(sp, "window", "rf", **TREE_KW)
    np.testing.assert_array_equal(a["y_pred"], b["y_pred"])
