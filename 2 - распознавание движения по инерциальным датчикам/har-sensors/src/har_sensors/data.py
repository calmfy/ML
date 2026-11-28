"""Загрузка UCI HAR, проверки целостности, группы признаков."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Номера классов 1..6 -> короткие русские названия (порядок как в activity_labels.txt).
CLASS_NAMES = ("Ходьба", "Подъём", "Спуск", "Сидение", "Стояние", "Лежание")
CLASS_IDS = (1, 2, 3, 4, 5, 6)
STATIC_IDS = (4, 5, 6)

_FILES = (
    "features.txt",
    "activity_labels.txt",
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
)


@dataclass(frozen=True)
class Dataset:
    """Готовое разбиение UCI HAR: 21 испытуемый в train и 9 в test.

    `s_*` — номера испытуемых. Они нужны только для разбиений и группировки
    в кросс-валидации и никогда не попадают в матрицу признаков.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    s_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    s_test: np.ndarray
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        n_feat = self.X_train.shape[1]
        if self.X_test.shape[1] != n_feat or len(self.feature_names) != n_feat:
            raise ValueError("несогласованное число признаков")
        for X, y, s in (
            (self.X_train, self.y_train, self.s_train),
            (self.X_test, self.y_test, self.s_test),
        ):
            if not (len(X) == len(y) == len(s)):
                raise ValueError("X, y и номера испытуемых должны быть одной длины")
            if not np.isfinite(X).all():
                raise ValueError("в признаках есть NaN или inf")
        if set(self.s_train.tolist()) & set(self.s_test.tolist()):
            raise ValueError("испытуемые train и test пересекаются")
        if not set(np.unique(self.y_train)) <= set(CLASS_IDS):
            raise ValueError("неизвестные метки классов")

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])

    def pooled(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Все окна (train + test): X, y, subject."""
        return (
            np.vstack([self.X_train, self.X_test]),
            np.concatenate([self.y_train, self.y_test]),
            np.concatenate([self.s_train, self.s_test]),
        )


def load_har(root: Path) -> Dataset:
    def mat(name: str) -> np.ndarray:
        return np.loadtxt(root / name)

    def vec(name: str) -> np.ndarray:
        return np.loadtxt(root / name, dtype=int)

    names = tuple(
        line.split(maxsplit=1)[1].strip()
        for line in (root / "features.txt").read_text(encoding="utf-8").splitlines()
    )
    return Dataset(
        mat("train/X_train.txt"),
        vec("train/y_train.txt"),
        vec("train/subject_train.txt"),
        mat("test/X_test.txt"),
        vec("test/y_test.txt"),
        vec("test/subject_test.txt"),
        names,
    )


def data_checksums(root: Path) -> dict[str, str]:
    """SHA-256 файлов набора (для воспроизводимости)."""
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _FILES}


def feature_family(name: str) -> str:
    """'tBodyAcc-mean()-X' -> 'tBodyAcc'; 'angle(...)' -> 'angle'."""
    if name.startswith("angle"):
        return "angle"
    return name.split("-")[0].replace("BodyBody", "Body")  # опечатка в именах набора


def coarse_group(family: str) -> str:
    """Шесть крупных групп: гравитация, углы, ускорение тела и гироскоп (время/частота)."""
    if family == "angle":
        return "angle"
    if "Gravity" in family:
        return "gravity"
    domain = "t" if family.startswith("t") else "f"
    return ("gyro_" if "Gyro" in family else "acc_") + domain


def group_indices(names: tuple[str, ...], coarse: bool) -> dict[str, np.ndarray]:
    """Разбиение индексов признаков на непересекающиеся группы по именам.

    Индексы, а не имена: в features.txt 84 имени повторяются.
    """
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        fam = feature_family(name)
        groups.setdefault(coarse_group(fam) if coarse else fam, []).append(i)
    return {k: np.array(v) for k, v in groups.items()}
