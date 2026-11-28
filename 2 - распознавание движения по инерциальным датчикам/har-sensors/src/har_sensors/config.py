"""Конфигурация экспериментов (TOML) с проверкой значений."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_origin


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/raw/UCI HAR Dataset"
    results_dir: str = "results"
    seed: int = 0
    n_repeats: int = 10  # повторов случайных разбиений в основном сравнении
    n_repeats_variants: int = 5  # повторов разбиений по испытуемым для вариантов признаков
    cv_folds: int = 5
    logreg_C: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    knn_k: tuple[int, ...] = (1, 3, 5, 10, 15, 25, 50)
    variant_logreg_C: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    variant_knn_k: tuple[int, ...] = (5, 15, 30)
    corr_threshold: float = 0.95  # порог |r| для удаления избыточных признаков
    pca_variance: float = 0.95  # доля сохраняемой дисперсии в PCA
    n_permutations: int = 10
    n_bootstrap: int = 12  # бутстрэп испытуемых для устойчивости коэффициентов

    def __post_init__(self) -> None:
        if min(self.n_repeats, self.n_repeats_variants, self.n_permutations) < 1:
            raise ValueError("число повторов должно быть >= 1")
        if self.n_bootstrap < 2 or self.cv_folds < 2:
            raise ValueError("n_bootstrap и cv_folds должны быть >= 2")
        if self.n_repeats_variants > self.n_repeats:
            raise ValueError("n_repeats_variants не может превышать n_repeats")
        if min(self.logreg_C + self.variant_logreg_C) <= 0:
            raise ValueError("C должно быть > 0")
        if min(self.knn_k + self.variant_knn_k) < 1:
            raise ValueError("k должно быть >= 1")
        if not (0 < self.corr_threshold < 1 and 0 < self.pca_variance < 1):
            raise ValueError("corr_threshold и pca_variance должны лежать в (0, 1)")


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    tuple_fields = {f.name for f in fields(Config) if get_origin(f.type) is tuple}
    for key in tuple_fields & set(raw):
        raw[key] = tuple(raw[key])
    return Config(**raw)  # неизвестные ключи -> TypeError
