"""Три схемы разбиения и две схемы кросс-валидации.

Схема «по испытуемым»: человек целиком в train или целиком в test.
Схема «по окнам»: окна всех людей перемешаны (соседние окна одного человека
перекрываются на 50 %, поэтому такая оценка завышена).
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from har_sensors.data import Dataset


@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    g_train: np.ndarray  # номера испытуемых (только для группировки, не признак)
    X_test: np.ndarray
    y_test: np.ndarray
    g_test: np.ndarray


def _take(
    X: np.ndarray, y: np.ndarray, g: np.ndarray, train: np.ndarray, test: np.ndarray
) -> Split:
    return Split(X[train], y[train], g[train], X[test], y[test], g[test])


def official_split(ds: Dataset) -> Split:
    return Split(ds.X_train, ds.y_train, ds.s_train, ds.X_test, ds.y_test, ds.s_test)


def random_window_split(ds: Dataset, seed: int) -> Split:
    """Случайное стратифицированное разбиение окон; размер test как в готовом разбиении."""
    X, y, g = ds.pooled()
    train, test = train_test_split(
        np.arange(len(y)), test_size=len(ds.y_test), stratify=y, random_state=seed
    )
    return _take(X, y, g, np.sort(train), np.sort(test))


def random_subject_split(ds: Dataset, seed: int) -> Split:
    """Случайный выбор испытуемых в test (столько же, сколько в готовом разбиении)."""
    X, y, g = ds.pooled()
    subjects = np.unique(g)
    n_test = len(np.unique(ds.s_test))
    test_subjects = np.random.default_rng(seed).choice(subjects, size=n_test, replace=False)
    is_test = np.isin(g, test_subjects)
    return _take(X, y, g, np.flatnonzero(~is_test), np.flatnonzero(is_test))


def cv_splits(
    scheme: str, y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Фолды кросс-валидации для подбора гиперпараметров.

    'subject' — один человек целиком в одной части (GroupKFold);
    'window' — обычная стратифицированная перемешанная CV по окнам.
    """
    X_stub = np.zeros((len(y), 1))
    splitter: Iterator[tuple[np.ndarray, np.ndarray]]
    if scheme == "subject":
        splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            X_stub, y, groups
        )
    elif scheme == "window":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            X_stub, y
        )
    else:
        raise ValueError("scheme должна быть 'subject' или 'window'")
    return list(splitter)
