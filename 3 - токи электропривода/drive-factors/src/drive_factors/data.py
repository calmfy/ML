"""Загрузка Sensorless_drive_diagnosis.txt, восстановление блоков и выборки."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
FILE_NAME = "Sensorless_drive_diagnosis.txt"
SHA256 = "366b8c5c564a5a4d07600db9180d2871f51489104b554f6320781514059f35a9"
N_FEATURES = 48
N_CLASSES = 11
PER_CLASS = 5319
# Эвристика по порядку строк внутри состояния (см. PLAN.md), не часть набора.
BLOCK_SIZES = (198,) * 5 + (447,) * 3 + (747,) * 4


@dataclass(frozen=True)
class Drive:
    X: np.ndarray  # (n, 48), единицы в источнике не указаны
    state: np.ndarray  # 1..11
    block: np.ndarray  # 1..12, восстановленный номер блока


def feature_names() -> list[str]:
    return [f"f{i:02d}" for i in range(1, N_FEATURES + 1)]


def blocks_from_order(state: np.ndarray) -> np.ndarray:
    block = np.zeros(len(state), dtype=int)
    pattern = np.repeat(np.arange(1, len(BLOCK_SIZES) + 1), BLOCK_SIZES)
    for k in np.unique(state):
        rows = np.flatnonzero(state == k)
        if len(rows) != len(pattern) or np.any(np.diff(rows) != 1):
            raise ValueError("строки состояния не образуют ожидаемый непрерывный блок")
        block[rows] = pattern
    return block


def load(path: Path = RAW / FILE_NAME) -> Drive:
    if not path.exists():
        raise FileNotFoundError(f"положите файл данных в {path} (см. README.md)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"контрольная сумма данных не совпадает: {digest}")
    table = np.loadtxt(path)
    if table.shape != (N_CLASSES * PER_CLASS, N_FEATURES + 1):
        raise ValueError(f"неожиданный размер таблицы {table.shape}")
    X, state = table[:, :N_FEATURES], table[:, N_FEATURES].astype(int)
    if not np.isfinite(X).all() or set(state) != set(range(1, N_CLASSES + 1)):
        raise ValueError("пропуски или неожиданные метки")
    return Drive(X, state, blocks_from_order(state))


def stratified(rows: np.ndarray, state: np.ndarray, n: int, rng) -> np.ndarray:
    """n строк из rows, поровну по состояниям (остаток по одной на состояние)."""
    classes = np.unique(state[rows])
    base, extra = divmod(n, len(classes))
    bonus = set(rng.permutation(classes)[:extra].tolist())
    out = [
        rng.choice(rows[state[rows] == k], base + (k in bonus), replace=False)
        for k in classes
    ]
    return rng.permutation(np.concatenate(out))


def random_split(d: Drive, n_train: int, n_test: int, seed: int):
    rng = np.random.default_rng(seed)
    everything = np.arange(len(d.state))
    sample = stratified(everything, d.state, n_train + n_test, rng)
    test = stratified(sample, d.state, n_test, rng)
    train = rng.permutation(np.setdiff1d(sample, test))
    return train, test


def block_split(d: Drive, held: int, n_train: int, n_test: int, seed: int):
    """Обучение на 11 блоках, проверка на оставшемся."""
    rng = np.random.default_rng(seed)
    inside = np.flatnonzero(d.block == held)
    outside = np.flatnonzero(d.block != held)
    train = stratified(outside, d.state, n_train, rng)
    test = stratified(inside, d.state, min(n_test, len(inside)), rng)
    return train, test
