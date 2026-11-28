"""Загрузка и проверка matbench_steels и таблицы свойств элементов."""

import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
# Эталон из matminer/datasets/dataset_metadata.json
DATA_SHA256 = "473bc4957b2ea5e6465aef84bc29bb48ac34db27d69ea4ec5f508745c6fae252"
TARGET = "yield_strength_MPa"
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d+(?:[eE][+-]?\d+)?)")


def parse_formula(formula: str) -> dict[str, float]:
    """Атомные доли из строки вида 'Fe0.620C0.000953...', нормированные на 1."""
    parts = _TOKEN.findall(formula)
    if not parts or "".join(e + v for e, v in parts) != formula:
        raise ValueError(f"не удалось разобрать формулу: {formula}")
    if len({e for e, _ in parts}) != len(parts):
        raise ValueError(f"элемент повторяется: {formula}")
    amounts = {e: float(v) for e, v in parts}
    total = sum(amounts.values())
    if not 0.99 < total < 1.01:
        raise ValueError(f"сумма долей {total} далека от 1: {formula}")
    return {e: v / total for e, v in amounts.items()}


def load_elements(path: Path = RAW / "elements.csv") -> pd.DataFrame:
    return pd.read_csv(path, index_col="element")


def load_steels(path: Path = RAW / "matbench_steels.json.gz"):
    """Возвращает (доли элементов, предел текучести в МПа) в исходном порядке строк."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"контрольная сумма данных не совпадает: {digest}")
    with gzip.open(path, "rt") as f:
        raw = json.load(f)
    table = pd.DataFrame(raw["data"], columns=raw["columns"])
    rows = [parse_formula(s) for s in table["composition"]]
    elements = load_elements().sort_values("atomic_number").index
    unknown = {e for r in rows for e in r} - set(elements)
    if unknown:
        raise ValueError(f"нет свойств для элементов {unknown}")
    present = [e for e in elements if any(e in r for r in rows)]
    index = [f"mb-steels-{i + 1:03d}" for i in range(len(table))]
    fractions = pd.DataFrame(rows, index=index).reindex(columns=present).fillna(0.0)
    y = pd.Series(table["yield strength"].to_numpy(float), index=index, name=TARGET)
    if y.isna().any() or (y <= 0).any():
        raise ValueError("некорректные значения целевой величины")
    return fractions, y
