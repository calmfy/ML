"""Фиксированные наборы признаков. Каждая строка считается независимо от остальных."""

import numpy as np
import pandas as pd

BALANCE = "Fe"  # основа сплава: её доля линейно выражается через остальные
PROPERTIES = {
    "mass": "atomic_mass_u",
    "Z": "atomic_number",
    "chi": "electronegativity_pauling",
    "radius": None,  # столбец радиуса задаётся конфигурацией
}
POLY_ELEMENTS = ["C", "N", "Al", "Ti", "Cr", "Co", "Ni", "Mo"]


def descriptors(
    fractions: pd.DataFrame, elements: pd.DataFrame, radius: str
) -> pd.DataFrame:
    """Взвешенные по атомным долям среднее и стандартное отклонение свойств."""
    out = {}
    w = fractions.to_numpy()
    for name, column in PROPERTIES.items():
        p = elements.loc[fractions.columns, column or radius].to_numpy(float)
        mean = w @ p
        variance = (w * (p[None, :] - mean[:, None]) ** 2).sum(axis=1)
        out[f"mean_{name}"] = mean
        out[f"std_{name}"] = np.sqrt(variance)
    return pd.DataFrame(out, index=fractions.index)


def full_features(fractions, elements, radius) -> pd.DataFrame:
    """Доли всех элементов, кроме Fe, и 8 дескрипторов."""
    x = fractions.drop(columns=BALANCE).add_prefix("x_")
    return pd.concat([x, descriptors(fractions, elements, radius)], axis=1)


def physical_features(fractions: pd.DataFrame, sqrt: bool = True) -> pd.DataFrame:
    """Физически мотивированная постановка из HYPOTHESES.md."""
    f = fractions
    out = {}
    for e in ["C", "N", "Ti", "Al"]:
        out[f"sqrt_x_{e}" if sqrt else f"x_{e}"] = np.sqrt(f[e]) if sqrt else f[e]
    for e in ["Ni", "Co", "Mo", "Cr"]:
        out[f"x_{e}"] = f[e]
    out["x_Co*x_Mo"] = f["Co"] * f["Mo"]
    return pd.DataFrame(out, index=f.index)
