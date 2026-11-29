"""Признаки, модели, выбор параметров и метрики."""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from concrete_strength import data

FEATURE_SETS = ["raw", "log_age", "wb", "physical"]
KINDS = ["ridge", "mlp"]


def water_binder(t: pd.DataFrame) -> pd.Series:
    return t.water / (t.cement + t.slag + t.ash)


def features(t: pd.DataFrame, name: str) -> np.ndarray:
    """Матрица входов. Прочность (цель) здесь не используется."""
    if name not in FEATURE_SETS:
        raise ValueError(f"неизвестный набор признаков: {name}")
    columns = [t[c] for c in data.INGREDIENTS]
    columns.append(np.log(t.age) if name in ("log_age", "physical") else t.age)
    if name in ("wb", "physical"):
        columns.append(water_binder(t))
    return np.column_stack(columns)


def make_model(kind: str, params: dict, seed: int = 0, max_iter: int = 3000):
    if kind == "ridge":
        core = Ridge(alpha=params["alpha"])
    elif kind == "mlp":
        core = MLPRegressor(
            hidden_layer_sizes=(params["width"],),
            activation="tanh",
            solver="lbfgs",
            alpha=params["alpha"],
            max_iter=max_iter,
            max_fun=10 * max_iter,
            random_state=seed,
        )
    else:
        raise ValueError(f"неизвестная модель: {kind}")
    return TransformedTargetRegressor(
        make_pipeline(StandardScaler(), core), transformer=StandardScaler()
    )


def fit(kind, params, X, y, seed=0, max_iter=3000):
    model = make_model(kind, params, seed, max_iter)
    with warnings.catch_warnings():
        # Несходимость не скрывается: она считается через converged().
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(X, y)


def converged(model, max_iter: int) -> bool:
    core = model.regressor_[-1]
    return not isinstance(core, MLPRegressor) or core.n_iter_ < max_iter


def grid(kind: str, cfg: dict) -> list[dict]:
    if kind == "ridge":
        c = cfg["ridge"]
        values = np.logspace(c["alpha_log10_min"], c["alpha_log10_max"], c["n_alpha"])
        return [{"alpha": float(a)} for a in values]
    c = cfg["mlp"]
    return [{"width": w, "alpha": a} for w in c["widths"] for a in c["alphas"]]


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    error = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(error.mean()),
        "r2": float(1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2)),
    }


def score_params(kind, params, X, y, splits, max_iter):
    values, done = [], []
    for train, valid in splits:
        model = fit(kind, params, X[train], y[train], max_iter=max_iter)
        values.append(metrics(y[valid], model.predict(X[valid]))["rmse"])
        done.append(converged(model, max_iter))
    return float(np.mean(values)), float(np.mean(done))


def select(d, rows, feature_set, kind, split, seed, cfg) -> tuple[dict, dict]:
    """Параметры с наименьшим средним RMSE по внутренним блокам из rows."""
    X, y = features(d.table, feature_set), d.table.strength.to_numpy()
    splits = data.folds(d, rows, split, cfg["n_inner"], seed)
    candidates = grid(kind, cfg)
    results = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(score_params)(kind, p, X, y, splits, cfg["mlp"]["max_iter"])
        for p in candidates
    )
    best = int(np.argmin([score for score, _ in results]))
    info = {"inner_rmse": results[best][0], "inner_converged": results[best][1]}
    return candidates[best], info
