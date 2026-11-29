"""Модели: нейросеть-аппроксиматор MPC и линейный бейзлайн."""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_mlp(hidden=(128, 128), activation="tanh", max_iter=300, seed=0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=tuple(hidden), activation=activation,
                             max_iter=max_iter, early_stopping=True, random_state=seed)),
    ])


def build_linear(alpha=1e-3) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha))])


def rmse_deg(model, X, Y) -> np.ndarray:
    """RMSE по каждому суставу в градусах."""
    err = model.predict(X) - np.asarray(Y)
    return np.rad2deg(np.sqrt((err ** 2).mean(axis=0)))


def save(model, path) -> None:
    joblib.dump(model, path)


def load(path):
    return joblib.load(path)
