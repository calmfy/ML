"""Масштабирование, PCA, реконструкция и вспомогательные меры."""

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

PROBES = {
    "knn": KNeighborsClassifier(5),
    "lda": LinearDiscriminantAnalysis(),
    "forest": RandomForestClassifier(100, random_state=0, n_jobs=2),
}


def make_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name == "asinh":
        return make_pipeline(
            RobustScaler(), FunctionTransformer(np.arcsinh), StandardScaler()
        )
    if name == "quantile":
        return QuantileTransformer(
            output_distribution="normal", n_quantiles=1000, subsample=None
        )
    raise ValueError(f"неизвестный способ масштабирования: {name}")


def fit_pca(X_train: np.ndarray, scaler: str = "standard"):
    """Масштаб и все компоненты обучаются только на X_train."""
    s = make_scaler(scaler).fit(X_train)
    pca = PCA(svd_solver="full").fit(s.transform(X_train))
    return s, pca


def reconstruction_errors(pca: PCA, Z: np.ndarray) -> dict[str, np.ndarray]:
    """Ошибки восстановления при k = 0..p компонент (в масштабированных единицах).

    relative: сумма квадратов остатков / сумма квадратов отклонений от среднего
    обучения; median_row: медиана по строкам среднего квадрата остатка.
    """
    centred = Z - pca.mean_
    scores = centred @ pca.components_.T
    total = (centred**2).sum(axis=1)
    explained = np.cumsum(scores**2, axis=1)
    rows = np.column_stack([total, total[:, None] - explained])
    rows = np.clip(rows, 0.0, None)
    return {
        "relative": rows.sum(axis=0) / total.sum(),
        "median_row": np.median(rows, axis=0) / Z.shape[1],
    }


def n_for_variance(pca: PCA, level: float) -> int:
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return int(np.searchsorted(cumulative, level - 1e-12) + 1)


def parallel_analysis(Z: np.ndarray, n_perm: int, seed: int) -> tuple[int, np.ndarray]:
    """Число ведущих собственных значений выше 95-го перцентиля для столбцов,
    перемешанных независимо друг от друга."""
    rng = np.random.default_rng(seed)
    real = np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False))[::-1]
    null = []
    for _ in range(n_perm):
        shuffled = rng.permuted(Z, axis=0)
        null.append(np.linalg.eigvalsh(np.corrcoef(shuffled, rowvar=False))[::-1])
    threshold = np.percentile(null, 95, axis=0)
    above = real > threshold
    return int(np.argmin(above) if not above.all() else len(real)), threshold


def probe(name: str, train, y_train, test, y_test) -> dict[str, float]:
    model = clone(PROBES[name]).fit(train, y_train)
    pred = model.predict(test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
    }


def eta_squared(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Доля дисперсии каждого столбца, объясняемая средними по группам."""
    centred = values - values.mean(axis=0)
    between = sum(
        (groups == g).sum() * centred[groups == g].mean(axis=0) ** 2
        for g in np.unique(groups)
    )
    return between / (centred**2).sum(axis=0)
