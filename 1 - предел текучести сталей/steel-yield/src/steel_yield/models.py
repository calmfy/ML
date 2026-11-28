"""Модели. Всё, что обучается по данным (масштаб, степень, alpha), лежит в Pipeline."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class MinNormOLS(RegressorMixin, BaseEstimator):
    """МНК через SVD с явным порогом ранга: при коллинеарности берётся решение
    минимальной нормы (в стандартизованных признаках)."""

    def __init__(self, rcond: float = 1e-10):
        self.rcond = rcond

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        u, s, vt = np.linalg.svd(X - x_mean, full_matrices=False)
        keep = s > self.rcond * s[0]
        self.rank_ = int(keep.sum())
        self.coef_ = vt[keep].T @ ((u[:, keep].T @ (y - y_mean)) / s[keep])
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_


@dataclass(frozen=True)
class Spec:
    label: str
    features: str  # имя набора признаков
    pipeline: Pipeline
    grid: dict


def _pipe(model) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def _poly(model) -> Pipeline:
    return Pipeline(
        [
            ("poly", PolynomialFeatures(include_bias=False)),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def log_grid(spec) -> np.ndarray:
    start, stop, num = spec
    return np.logspace(start, stop, int(num))


def build_models(grids: dict) -> dict[str, Spec]:
    lasso = Lasso(max_iter=500_000, tol=1e-4, precompute=True)
    enet = ElasticNet(max_iter=500_000, tol=1e-4, precompute=True)
    return {
        "mean": Spec(
            "Среднее (база)", "full", _pipe(DummyRegressor(strategy="mean")), {}
        ),
        "ols_full": Spec("МНК, все признаки", "full", _pipe(MinNormOLS()), {}),
        "physical": Spec("Физическая линейная", "physical", _pipe(MinNormOLS()), {}),
        "physical_nosqrt": Spec(
            "Физическая без корней", "physical_nosqrt", _pipe(MinNormOLS()), {}
        ),
        "poly": Spec(
            "Полиномиальная (МНК)",
            "poly",
            _poly(MinNormOLS()),
            {"poly__degree": grids["poly_degree"]},
        ),
        "poly_ridge": Spec(
            "Полиномиальная + Ridge",
            "poly",
            _poly(Ridge()),
            {
                "poly__degree": grids["poly_degree"],
                "model__alpha": log_grid(grids["poly_ridge"]),
            },
        ),
        "ridge": Spec(
            "Ridge", "full", _pipe(Ridge()), {"model__alpha": log_grid(grids["ridge"])}
        ),
        "lasso": Spec(
            "Lasso", "full", _pipe(lasso), {"model__alpha": log_grid(grids["lasso"])}
        ),
        "enet": Spec(
            "ElasticNet",
            "full",
            _pipe(enet),
            {
                "model__alpha": log_grid(grids["enet"]),
                "model__l1_ratio": grids["enet_l1_ratio"],
            },
        ),
    }
