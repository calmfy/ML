"""Профили поверхности h(x) [м] с аналитическими производными."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Fn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Profile:
    h: Fn  # высота, м
    dh: Fn  # dh/dx, безразмерна
    d2h: Fn  # d2h/dx2, 1/м
    x_min: float = -np.inf
    x_max: float = np.inf


def incline(slope: float) -> Profile:
    """Прямая h = slope * x, slope = tan(alpha). slope = 0 задаёт горизонталь."""
    return Profile(
        h=lambda x: slope * np.asarray(x),
        dh=lambda x: np.full_like(x, slope, dtype=float),
        d2h=lambda x: np.zeros_like(x, dtype=float),
    )


def parabola(curvature: float) -> Profile:
    """h = curvature * x**2 / 2, curvature в 1/м."""
    return Profile(
        h=lambda x: 0.5 * curvature * np.asarray(x) ** 2,
        dh=lambda x: curvature * np.asarray(x),
        d2h=lambda x: np.full_like(x, curvature, dtype=float),
    )


def _circle(radius: float, sign: float) -> Profile:
    if radius <= 0:
        raise ValueError("radius должен быть > 0")

    def root(x):
        return np.sqrt(radius**2 - np.asarray(x) ** 2)

    limit = 0.999 * radius  # на краю окружности dh/dx неограничена
    return Profile(
        h=lambda x: sign * (radius - root(x)),
        dh=lambda x: sign * np.asarray(x) / root(x),
        d2h=lambda x: sign * radius**2 / root(x) ** 3,
        x_min=-limit,
        x_max=limit,
    )


def bowl(radius: float) -> Profile:
    """Вогнутая дуга окружности (чаша), минимум в x = 0."""
    return _circle(radius, 1.0)


def dome(radius: float) -> Profile:
    """Выпуклая дуга окружности (купол), максимум в x = 0."""
    return _circle(radius, -1.0)


def cosine(amplitude: float, wavelength: float) -> Profile:
    """h = amplitude * cos(2 pi x / wavelength), обе величины в метрах."""
    if wavelength <= 0:
        raise ValueError("wavelength должна быть > 0")
    k = 2 * np.pi / wavelength
    return Profile(
        h=lambda x: amplitude * np.cos(k * np.asarray(x)),
        dh=lambda x: -amplitude * k * np.sin(k * np.asarray(x)),
        d2h=lambda x: -amplitude * k**2 * np.cos(k * np.asarray(x)),
    )


PROFILES: dict[str, Callable[..., Profile]] = {
    "incline": incline,
    "parabola": parabola,
    "bowl": bowl,
    "dome": dome,
    "cosine": cosine,
}
