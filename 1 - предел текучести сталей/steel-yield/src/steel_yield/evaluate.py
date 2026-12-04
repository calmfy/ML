"""Вложенная повторная кросс-валидация и кривые сложности."""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold

from steel_yield.models import Spec

SCORING = {
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mape": "neg_mean_absolute_percentage_error",
    "r2": "r2",
}


def metrics(y, pred) -> dict:
    return {
        "mae": mean_absolute_error(y, pred),
        "rmse": root_mean_squared_error(y, pred),
        "mape": 100 * mean_absolute_percentage_error(y, pred),  # в процентах
        "r2": r2_score(y, pred),
    }


def fit_search(spec: Spec, X, y, cv, scoring=None) -> GridSearchCV:
    """Подбор гиперпараметров только на переданной обучающей части."""
    scoring = scoring or SCORING
    search = GridSearchCV(
        clone(spec.pipeline),
        spec.grid,
        scoring=scoring,
        refit="mse" if isinstance(scoring, dict) else True,
        cv=cv,
        error_score="raise",
    )
    return search.fit(X, y)


def evaluate_split(spec: Spec, X, y, train, test, inner_splits: int, seed: int):
    inner = KFold(inner_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search = fit_search(spec, X.iloc[train], y.iloc[train], inner)
    row_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    best = search.best_index_
    pred_train = search.predict(X.iloc[train])
    pred_test = search.predict(X.iloc[test])
    row = {"n_convergence_warnings": row_warnings}
    for k, v in metrics(y.iloc[train], pred_train).items():
        row[f"train_{k}"] = v
    for k in ("mae", "rmse", "mape", "r2"):
        value = search.cv_results_[f"mean_test_{k}"][best]
        if k == "mape":
            value *= 100
        row[f"cv_{k}"] = value if k == "r2" else -value
    for k, v in metrics(y.iloc[test], pred_test).items():
        row[f"test_{k}"] = v
    row["params"] = {k: float(v) for k, v in search.best_params_.items()}
    row["at_grid_edge"] = [
        k
        for k, v in search.best_params_.items()
        if k == "model__alpha" and v in (min(spec.grid[k]), max(spec.grid[k]))
    ]
    return row, pred_test


def nested_cv(models, feature_sets, y, splits, inner_splits, seed, n_jobs):
    """splits: список (train, test). Возвращает метрики и предсказания вне обучения."""
    rows, preds = [], []
    for name, spec in models.items():
        X = feature_sets[spec.features]
        done = Parallel(n_jobs=n_jobs)(
            delayed(evaluate_split)(spec, X, y, tr, te, inner_splits, seed + i)
            for i, (tr, te) in enumerate(splits)
        )
        for i, ((row, pred), (_, test)) in enumerate(zip(done, splits, strict=True)):
            rows.append({"model": name, "split": i, **row})
            preds.append(
                pd.DataFrame(
                    {"model": name, "split": i, "id": y.index[test], "pred": pred}
                )
            )
        print(f"  {name}: test RMSE {np.mean([r['test_rmse'] for r, _ in done]):.1f}")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def validation_curve(pipeline, X, y, params: list[dict], splits) -> pd.DataFrame:
    """Ошибка на обучении и проверке при фиксированных значениях гиперпараметров."""
    rows = []
    for p in params:
        train_err, val_err = [], []
        for tr, te in splits:
            model = clone(pipeline).set_params(**p).fit(X.iloc[tr], y.iloc[tr])
            for part, store in ((tr, train_err), (te, val_err)):
                store.append(
                    root_mean_squared_error(y.iloc[part], model.predict(X.iloc[part]))
                )
        rows.append(
            {
                **p,
                "train_rmse": np.mean(train_err),
                "val_rmse": np.mean(val_err),
                "val_rmse_std": np.std(val_err, ddof=1),
                "val_rmse_median": np.median(val_err),
            }
        )
    return pd.DataFrame(rows)
