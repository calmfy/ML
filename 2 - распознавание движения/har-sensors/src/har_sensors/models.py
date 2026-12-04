"""Пайплайны моделей. Вся предобработка стоит внутри Pipeline: при кросс-валидации
и при финальном обучении она настраивается только на обучающей части."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODELS = ("logreg", "knn")  # основные модели задания (все варианты признаков)
TREE_MODELS = ("tree", "rf", "hgb")  # решающее дерево, случайный лес, бустинг
ALL_MODELS = MODELS + TREE_MODELS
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
    *,
    random_state: int = 0,
    n_estimators: int = 100,
    max_iter: int = 100,
) -> Pipeline:
    """StandardScaler -> [декорреляция] -> классификатор (параметры подбираются снаружи).

    Для tree/rf/hgb масштаб не влияет на результат (монотонное преобразование каждого
    признака), но шаг оставлен, чтобы структура конвейера была одинаковой у всех моделей.
    Эти модели используются только на полном наборе признаков (variant="full").
    """
    if model in TREE_MODELS and variant != "full":
        raise ValueError("деревья и ансамбли считаются только на полном наборе признаков")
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
    elif model == "tree":
        steps.append(("clf", DecisionTreeClassifier(random_state=random_state)))
    elif model == "rf":
        steps.append(
            (
                "clf",
                RandomForestClassifier(n_estimators=n_estimators, random_state=random_state),
            )
        )
    elif model == "hgb":
        steps.append(
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=max_iter, early_stopping=False, random_state=random_state
                ),
            )
        )
    else:
        raise ValueError(f"неизвестная модель: {model}")
    return Pipeline(steps, memory=memory)  # type: ignore[arg-type]


def param_grid(
    model: str,
    C: tuple[float, ...],
    k: tuple[int, ...],
    grids: dict[str, tuple] | None = None,
) -> dict[str, list]:
    """Сетка гиперпараметров. grids нужен для tree/rf/hgb (ключи как в Config)."""
    if model == "logreg":
        return {"clf__C": list(C)}
    if model == "knn":
        return {"clf__n_neighbors": list(k)}
    if model in TREE_MODELS:
        if grids is None:
            raise ValueError(f"для модели {model} нужны сетки grids")
        if model == "tree":
            return {
                "clf__max_depth": list(grids["tree_max_depth"]),
                "clf__min_samples_leaf": list(grids["tree_min_samples_leaf"]),
            }
        if model == "rf":
            return {
                "clf__max_features": list(grids["rf_max_features"]),
                "clf__min_samples_leaf": list(grids["rf_min_samples_leaf"]),
            }
        return {
            "clf__learning_rate": list(grids["hgb_learning_rate"]),
            "clf__max_depth": list(grids["hgb_max_depth"]),
        }
    raise ValueError(f"неизвестная модель: {model}")
