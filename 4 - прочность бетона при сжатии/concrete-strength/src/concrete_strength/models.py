"""Признаки, модели, выбор параметров и метрики."""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from concrete_strength import data

FEATURE_SETS = ["raw", "log_age", "wb", "physical"]
KINDS = ["ridge", "mlp"]
# Модели сравнения на отложенной выборке (compare_stage).
COMPARE_KINDS = ["ridge", "tree", "forest", "boost", "mlp", "mlp_deep"]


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
    elif kind == "mlp_deep":
        core = MLPRegressor(
            hidden_layer_sizes=tuple(params["layers"]),
            activation=params["activation"],
            solver="lbfgs",
            alpha=params["alpha"],
            max_iter=max_iter,
            max_fun=10 * max_iter,
            random_state=seed,
        )
    elif kind == "tree":
        core = DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
        )
    elif kind == "forest":
        core = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
            n_jobs=1,
        )
    elif kind == "boost":
        core = GradientBoostingRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            subsample=params["subsample"],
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
    if kind == "mlp":
        c = cfg["mlp"]
        return [{"width": w, "alpha": a} for w in c["widths"] for a in c["alphas"]]
    if kind == "mlp_deep":
        c = cfg["deep"]
        return [
            {"layers": layers, "activation": act, "alpha": a}
            for layers in c["layers"]
            for act in c["activations"]
            for a in c["alphas"]
        ]
    if kind == "tree":
        c = cfg["tree"]
        return [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth in c["max_depth"]
            for leaf in c["min_samples_leaf"]
        ]
    if kind == "forest":
        c = cfg["forest"]
        return [
            {
                "n_estimators": c["n_estimators"],
                "max_features": f,
                "min_samples_leaf": leaf,
            }
            for f in c["max_features"]
            for leaf in c["min_samples_leaf"]
        ]
    if kind == "boost":
        c = cfg["boost"]
        return [
            {
                "n_estimators": n,
                "learning_rate": rate,
                "max_depth": depth,
                "subsample": c["subsample"],
            }
            for n in c["n_estimators"]
            for rate in c["learning_rate"]
            for depth in c["max_depth"]
        ]
    raise ValueError(f"неизвестная модель: {kind}")


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    error = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(100 * np.mean(np.abs(error) / np.abs(y))),
        "bias": float(error.mean()),
        "r2": float(1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2)),
    }


def score_params(kind, params, X, y, splits, max_iter):
    values, percent, done = [], [], []
    for train, valid in splits:
        model = fit(kind, params, X[train], y[train], max_iter=max_iter)
        score = metrics(y[valid], model.predict(X[valid]))
        values.append(score["rmse"])
        percent.append(score["mape"])
        done.append(converged(model, max_iter))
    return float(np.mean(values)), float(np.mean(percent)), float(np.mean(done))


def select_all(d, rows, feature_set, kind, split, seed, cfg):
    """Все кандидаты сетки и их оценки (RMSE, MAPE, доля сошедшихся) по внутренним
    блокам из rows."""
    X, y = features(d.table, feature_set), d.table.strength.to_numpy()
    splits = data.folds(d, rows, split, cfg["n_inner"], seed)
    candidates = grid(kind, cfg)
    results = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(score_params)(kind, p, X, y, splits, cfg["mlp"]["max_iter"])
        for p in candidates
    )
    return candidates, results


def best_of(candidates, results) -> tuple[dict, dict]:
    best = int(np.argmin([score for score, _, _ in results]))
    info = {
        "inner_rmse": results[best][0],
        "inner_mape": results[best][1],
        "inner_converged": results[best][2],
    }
    return candidates[best], info


def select(d, rows, feature_set, kind, split, seed, cfg) -> tuple[dict, dict]:
    """Параметры с наименьшим средним RMSE по внутренним блокам из rows."""
    return best_of(*select_all(d, rows, feature_set, kind, split, seed, cfg))
