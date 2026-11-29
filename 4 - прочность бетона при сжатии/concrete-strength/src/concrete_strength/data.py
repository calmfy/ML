"""Загрузка Concrete_Data.xls, составы, группы возраста и разбиения."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
FILE_NAME = "Concrete_Data.xls"
SHA256 = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"
INGREDIENTS = ["cement", "slag", "ash", "water", "sp", "coarse", "fine"]
COLUMNS = [*INGREDIENTS, "age", "strength"]
# Начало названий столбцов в файле: защита от перестановки.
HEADERS = [
    "Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
    "Coarse Aggregate", "Fine Aggregate", "Age", "Concrete compressive strength",
]  # fmt: skip
# Группы возраста для стратификации: верхние границы включительно, сутки.
AGE_BIN_EDGES = [3, 7, 14, 28, 56, 100]


@dataclass(frozen=True)
class Concrete:
    table: pd.DataFrame  # столбцы COLUMNS; кг/м³, сутки, МПа
    record: np.ndarray  # номер уникальной пары (состав, возраст)
    mix: np.ndarray  # номер состава после округления (для проверки на новых)
    exact_mix: np.ndarray  # номер точного состава


def age_bins(age: np.ndarray) -> np.ndarray:
    return np.searchsorted(AGE_BIN_EDGES, age, side="left")


def group_ids(frame: pd.DataFrame) -> np.ndarray:
    return frame.groupby(list(frame.columns), sort=False).ngroup().to_numpy()


def build(table: pd.DataFrame) -> Concrete:
    rounded = table[INGREDIENTS].round({c: 1 if c == "sp" else 0 for c in INGREDIENTS})
    return Concrete(
        table=table,
        record=group_ids(table[[*INGREDIENTS, "age"]]),
        mix=group_ids(rounded),
        exact_mix=group_ids(table[INGREDIENTS]),
    )


def load(path: Path = RAW / FILE_NAME) -> Concrete:
    if not path.exists():
        raise FileNotFoundError(f"нет файла данных {path} (см. data/raw/README.md)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"контрольная сумма данных не совпадает: {digest}")
    table = pd.read_excel(path)
    names = [str(c).strip() for c in table.columns]
    if len(names) != len(HEADERS) or not all(
        n.startswith(h) for n, h in zip(names, HEADERS, strict=True)
    ):
        raise ValueError(f"неожиданные столбцы: {names}")
    table.columns = COLUMNS
    table = table.astype(float)
    if not np.isfinite(table.to_numpy()).all() or (table.age <= 0).any():
        raise ValueError("пропуски или неположительный возраст")
    return build(table)


def folds(d: Concrete, rows: np.ndarray, split: str, n_splits: int, seed: int):
    """Блоки внутри rows: стратификация по возрасту, группа не разрывается.

    split="record": группа — (состав, возраст); split="mix": группа — состав.
    Возвращает список пар (обучающие строки, проверочные строки).
    """
    groups = {"record": d.record, "mix": d.mix}[split][rows]
    strata = age_bins(d.table.age.to_numpy()[rows])
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return [(rows[a], rows[b]) for a, b in splitter.split(rows, strata, groups)]
