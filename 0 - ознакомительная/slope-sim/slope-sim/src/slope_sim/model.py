"""Уравнения движения.

Обозначения: u — касательная скорость со знаком (u > 0 в сторону роста x), м/с;
theta = atan(h'); kappa = h'' / (1 + h'^2)^(3/2), 1/м.

    N/m   = g cos(theta) + kappa u^2                      (реакция опоры на массу)
    du/dt = -g sin(theta) - s mu_k N/m                    (s = знак скорости)
    dx/dt = u cos(theta)
    dW/dt = mu_k N/m |u|                                  (работа трения на массу)
"""

import numpy as np

from slope_sim.profiles import Profile


def normal_acceleration(profile: Profile, x, u, g: float):
    """N/m, м/с^2. Отрицательное значение означает отрыв от поверхности."""
    slope = profile.dh(x)
    metric = np.sqrt(1.0 + slope**2)
    return g / metric + profile.d2h(x) / metric**3 * u**2


def rhs(profile: Profile, g: float, mu_k: float, direction: float):
    """Правая часть для состояния (x, u, W) при фиксированном направлении движения."""

    def f(_t, state):
        x = np.clip(state[0], profile.x_min, profile.x_max)
        u = state[1]
        slope = profile.dh(x)
        cos_t = 1.0 / np.sqrt(1.0 + slope**2)
        friction = mu_k * normal_acceleration(profile, x, u, g)
        return [
            u * cos_t,
            -g * slope * cos_t - direction * friction,
            direction * friction * u,
        ]

    return f


def specific_energy(profile: Profile, x, u, g: float):
    """Полная механическая энергия на единицу массы, Дж/кг."""
    return 0.5 * u**2 + g * profile.h(x)
