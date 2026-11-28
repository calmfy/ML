"""Синтетический набор с той же структурой, что и UCI HAR (быстрые тесты без скачивания)."""

from pathlib import Path

import numpy as np
import pytest

from har_sensors.data import Dataset

REAL_DATA = Path(__file__).parents[1] / "data/raw/UCI HAR Dataset"

NAMES = (
    "tBodyAcc-mean()-X",
    "tBodyAcc-std()-Y",
    "tGravityAcc-mean()-X",
    "tGravityAcc-min()-Y",
    "angle(X,gravityMean)",
    "tBodyGyro-mean()-X",
    "tBodyGyro-std()-Z",
    "fBodyAcc-mean()-X",
    "fBodyAcc-energy()-Y",
    "fBodyGyro-mean()-X",
    # копии первых четырёх + шум (коррелированные признаки)
    "tBodyAcc-max()-X",
    "tBodyAcc-min()-Y",
    "tGravityAcc-max()-X",
    "tGravityAcc-mean()-Y",
    "fBodyBodyGyroMag-mean()",
    "fBodyGyro-std()-Y",
    "tBodyGyro-max()-Z",
    "fBodyAcc-max()-Z",
)


def make_dataset(n_train: int = 6, n_test: int = 3, per_class: int = 8, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    n_feat = len(NAMES)
    means = rng.normal(0, 2.0, size=(6, n_feat))
    means[:, 10:14] = means[:, :4]  # дубликаты информативных признаков
    means[:, 14:] = 0.0  # чистый шум
    subjects = list(range(1, n_train + n_test + 1))

    def build(subs: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, y, g = [], [], []
        for s in subs:
            offset = rng.normal(0, 0.3, n_feat)
            for cls in range(6):
                block = means[cls] + offset + rng.normal(0, 1.0, size=(per_class, n_feat))
                block[:, 10:14] = block[:, :4] + rng.normal(0, 0.01, size=(per_class, 4))
                X.append(block)
                y += [cls + 1] * per_class
                g += [s] * per_class
        return np.vstack(X), np.array(y), np.array(g)

    perm = rng.permutation(subjects)
    Xtr, ytr, gtr = build(sorted(perm[:n_train].tolist()))
    Xte, yte, gte = build(sorted(perm[n_train:].tolist()))
    return Dataset(Xtr, ytr, gtr, Xte, yte, gte, NAMES)


@pytest.fixture(scope="session")
def ds() -> Dataset:
    return make_dataset()


requires_real_data = pytest.mark.skipif(
    not (REAL_DATA / "features.txt").exists(), reason="нет data/raw/UCI HAR Dataset"
)
