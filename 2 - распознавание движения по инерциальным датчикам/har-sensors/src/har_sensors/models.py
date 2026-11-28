"""Пайплайны моделей. Вся предобработка стоит внутри Pipeline: при кросс-валидации
и при финальном обучении она настраивается только на обучающей части."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ("logreg", "knn")
VARIANTS = ("full", "filter", "pca", "pca_whiten")


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Жадно удаляет признаки, у которых |r| с уже оставленными >= threshold.

    Корреляции считаются только по данным, переданным в fit.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CorrelationFilter":
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep: list[int] = []
        for j in range(corr.shape[0]):
            if not keep or corr[j, keep].max() < self.threshold:
                keep.append(j)
        self.support_ = np.array(keep)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.support_]


def build_pipeline(
    model: str,
    variant: str = "full",
    corr_threshold: float = 0.95,
    pca_variance: float = 0.95,
    memory=None,
) -> Pipeline:
    """StandardScaler -> [декорреляция] -> классификатор (параметры подбираются снаружи)."""
    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if variant == "filter":
        steps.append(("reduce", CorrelationFilter(corr_threshold)))
    elif variant in ("pca", "pca_whiten"):
        steps.append(
            (
                "reduce",
                PCA(
                    n_components=pca_variance,
                    svd_solver="full",
                    whiten=variant == "pca_whiten",
                    random_state=0,
                ),
            )
        )
    elif variant != "full":
        raise ValueError(f"неизвестный вариант признаков: {variant}")
    if model == "logreg":
        steps.append(("clf", LogisticRegression(max_iter=2000)))
    elif model == "knn":
        steps.append(("clf", KNeighborsClassifier()))
    else:
        raise ValueError(f"неизвестная модель: {model}")
    return Pipeline(steps, memory=memory)  # type: ignore[arg-type]


def param_grid(model: str, C: tuple[float, ...], k: tuple[int, ...]) -> dict[str, list]:
    if model == "logreg":
        return {"clf__C": list(C)}
    if model == "knn":
        return {"clf__n_neighbors": list(k)}
    raise ValueError(f"неизвестная модель: {model}")
