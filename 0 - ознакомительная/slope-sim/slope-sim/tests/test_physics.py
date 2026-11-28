"""Физические проверки: аналитические решения, инварианты, предельные случаи."""

import numpy as np
import pytest
from scipy.special import ellipk

from slope_sim.model import specific_energy
from slope_sim.profiles import bowl, cosine, dome, incline, parabola
from slope_sim.solver import Params, simulate

G = 9.81


def test_flat_stopping_distance_and_time():
    u0, mu = 10 / 3.6, 0.1
    r = simulate(incline(0.0), Params(x0=0, u0=u0, t_end=10, mu_k=mu, mu_s=mu))
    assert r.status == "rest"
    assert r.x[-1] == pytest.approx(u0**2 / (2 * mu * G), rel=1e-8)
    assert r.stop_times == [pytest.approx(u0 / (mu * G), rel=1e-8)]
    assert r.t[-1] == 10


@pytest.mark.parametrize("slope", [0.0, 0.1, -0.1])
def test_static_friction_holds_body_at_rest(slope):
    r = simulate(incline(slope), Params(x0=1, u0=0, t_end=3, mu_k=0.1, mu_s=0.2))
    assert r.status == "rest"
    assert np.all(r.x == 1) and np.all(r.u == 0) and np.all(r.work == 0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sliding_down_incline_from_rest(sign):
    alpha, mu, t = 0.5, 0.2, 2.0
    r = simulate(
        incline(sign * np.tan(alpha)), Params(x0=0, u0=0, t_end=t, mu_k=mu, mu_s=mu)
    )
    acc = G * (np.sin(alpha) - mu * np.cos(alpha))
    assert r.u[-1] == pytest.approx(-sign * acc * t, rel=1e-8)
    assert r.x[-1] == pytest.approx(-sign * 0.5 * acc * t**2 * np.cos(alpha), rel=1e-8)


def test_uphill_then_back_down():
    alpha, mu, u0 = 0.4, 0.15, 3.0
    r = simulate(incline(np.tan(alpha)), Params(x0=0, u0=u0, t_end=2, mu_k=mu, mu_s=mu))
    up = G * (np.sin(alpha) + mu * np.cos(alpha))
    down = G * (np.sin(alpha) - mu * np.cos(alpha))
    t_stop = u0 / up
    assert r.stop_times[0] == pytest.approx(t_stop, rel=1e-8)
    assert r.u[-1] == pytest.approx(-down * (2 - t_stop), rel=1e-8)


def bowl_period_error(rtol):
    radius, theta0 = 2.0, 1.0
    period = 4 * np.sqrt(radius / G) * ellipk(np.sin(theta0 / 2) ** 2)
    x0 = radius * np.sin(theta0)
    r = simulate(
        bowl(radius), Params(x0=x0, u0=0, t_end=period, rtol=rtol, atol=rtol, max_step=1)
    )
    return abs(r.x[-1] - x0) + abs(r.u[-1])


def test_nonlinear_pendulum_period():
    assert bowl_period_error(1e-11) < 1e-7


def test_error_decreases_with_tolerance():
    errors = [bowl_period_error(tol) for tol in (1e-4, 1e-7, 1e-10)]
    assert errors[0] > 10 * errors[1] > 100 * errors[2]


@pytest.mark.parametrize(
    "profile", [parabola(0.8), bowl(2.0), cosine(0.3, 4.0)], ids=["par", "bowl", "cos"]
)
def test_energy_conserved_without_friction(profile):
    r = simulate(profile, Params(x0=0.7, u0=1.0, t_end=10))
    e = specific_energy(profile, r.x, r.u, G)
    assert np.max(np.abs(e - e[0])) < 1e-7


@pytest.mark.parametrize(
    "profile", [parabola(0.8), bowl(2.0), cosine(0.3, 4.0)], ids=["par", "bowl", "cos"]
)
def test_energy_balance_with_friction(profile):
    r = simulate(profile, Params(x0=0.7, u0=1.5, t_end=10, mu_k=0.05, mu_s=0.07))
    e = specific_energy(profile, r.x, r.u, G)
    assert np.max(np.abs(e + r.work - e[0])) < 1e-7
    assert np.all(np.diff(r.work) >= -1e-10)


@pytest.mark.parametrize("u0", [0.1, 1.0])
def test_liftoff_angle_on_dome(u0):
    radius = 1.0
    r = simulate(dome(radius), Params(x0=0, u0=u0, t_end=20))
    assert r.status == "liftoff"
    cos_theta = np.sqrt(1 - (r.x[-1] / radius) ** 2)
    assert cos_theta == pytest.approx(2 / 3 + u0**2 / (3 * G * radius), abs=1e-7)


def test_immediate_liftoff_when_too_fast():
    r = simulate(dome(1.0), Params(x0=0, u0=4.0, t_end=1))
    assert r.status == "liftoff" and r.t[-1] == 0


def test_mirror_symmetry():
    kwargs = dict(t_end=8, mu_k=0.05, mu_s=0.07)
    a = simulate(parabola(0.8), Params(x0=1.0, u0=0.5, **kwargs))
    b = simulate(parabola(0.8), Params(x0=-1.0, u0=-0.5, **kwargs))
    np.testing.assert_allclose(a.x, -b.x, atol=1e-9)


def test_dimensional_similarity():
    """g -> k g, u0 -> sqrt(k) u0, t -> t / sqrt(k) не меняет траекторию x."""
    k = 4.0
    common = dict(x0=1.0, mu_k=0.05, mu_s=0.07)
    a = simulate(parabola(0.8), Params(u0=0.5, t_end=6, g=G, max_step=0.04, **common))
    b = simulate(parabola(0.8), Params(u0=1.0, t_end=3, g=k * G, max_step=0.02, **common))
    np.testing.assert_allclose(a.x, b.x, atol=1e-8)


@pytest.mark.parametrize(
    "profile",
    [incline(0.3), parabola(0.8), bowl(2.0), dome(2.0), cosine(0.3, 4.0)],
    ids=["inc", "par", "bowl", "dome", "cos"],
)
def test_analytic_derivatives(profile):
    x, h = np.linspace(-1.5, 1.5, 31), 1e-5
    np.testing.assert_allclose(
        profile.dh(x), (profile.h(x + h) - profile.h(x - h)) / (2 * h), atol=1e-8
    )
    np.testing.assert_allclose(
        profile.d2h(x), (profile.dh(x + h) - profile.dh(x - h)) / (2 * h), atol=1e-8
    )


def test_leaves_domain():
    r = simulate(bowl(1.0), Params(x0=0, u0=10.0, t_end=1))
    assert r.status == "left_domain"
    assert r.x[-1] == pytest.approx(0.999)
