"""Подбор гиперпараметров кросс-валидацией и оценка на отложенной части."""

import tempfile
from typing import Any

import numpy as np
from joblib import Memory
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV

from har_sensors.models import build_pipeline, param_grid
from har_sensors.splits import Split, cv_splits


def tune_and_score(
    split: Split,
    scheme: str,
    model: str,
    *,
    variant: str = "full",
    C: tuple[float, ...],
    k: tuple[int, ...],
    n_folds: int,
    seed: int,
    corr_threshold: float = 0.95,
    pca_variance: float = 0.95,
    grids: dict[str, tuple] | None = None,
    n_estimators: int = 100,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Подбор по CV на train (схема CV соответствует схеме разбиения), оценка на test.

    Test не участвует ни в подборе гиперпараметров, ни в настройке предобработки.
    """
    folds = cv_splits(scheme, split.y_train, split.g_train, n_folds, seed)
    with tempfile.TemporaryDirectory() as cache:  # кэш PCA/фильтра между значениями C и k
        pipe = build_pipeline(
            model,
            variant,
            corr_threshold,
            pca_variance,
            Memory(cache, verbose=0),
            random_state=seed,
            n_estimators=n_estimators,
            max_iter=max_iter,
        )
        search = GridSearchCV(pipe, param_grid(model, C, k, grids), cv=folds, scoring="accuracy")
        search.fit(split.X_train, split.y_train)
        y_pred = search.predict(split.X_test)
        n_out = int(search.best_estimator_[:-1].transform(split.X_test[:1]).shape[1])
    return {
        "best_params": {key.split("__")[1]: val for key, val in search.best_params_.items()},
        "cv_accuracy": float(search.best_score_),
        "test_accuracy": float(accuracy_score(split.y_test, y_pred)),
        "test_macro_f1": float(f1_score(split.y_test, y_pred, average="macro")),
        "n_features_used": n_out,
        "y_pred": np.asarray(y_pred),
    }
