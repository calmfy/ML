"""Интегрирование с обработкой событий: остановка, отрыв, выход из области."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from slope_sim.model import normal_acceleration, rhs
from slope_sim.profiles import Profile

MAX_SEGMENTS = 10_000


@dataclass(frozen=True)
class Params:
    x0: float  # м
    u0: float  # м/с
    t_end: float  # с
    mu_k: float = 0.0
    mu_s: float = 0.0
    g: float = 9.81  # м/с^2
    rtol: float = 1e-10
    atol: float = 1e-12
    max_step: float = 0.05  # с, чтобы не пропустить пару событий внутри шага
    n_output: int = 1001

    def __post_init__(self):
        values = [getattr(self, name) for name in self.__dataclass_fields__]
        if not all(np.isfinite(v) for v in values):
            raise ValueError("все параметры должны быть конечными числами")
        if self.g <= 0 or self.t_end <= 0:
            raise ValueError("g и t_end должны быть > 0")
        if not 0 <= self.mu_k <= self.mu_s:
            raise ValueError("нужно 0 <= mu_k <= mu_s")
        if min(self.rtol, self.atol, self.max_step) <= 0 or self.n_output < 2:
            raise ValueError("некорректные численные параметры")


@dataclass(frozen=True)
class Result:
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    work: np.ndarray  # работа трения на единицу массы, Дж/кг
    status: str  # completed | rest | liftoff | left_domain
    stop_times: list[float]  # моменты обращения скорости в ноль


def simulate(profile: Profile, p: Params) -> Result:
    if not profile.x_min <= p.x0 <= profile.x_max:
        raise ValueError("x0 вне области определения профиля")

    grid = np.linspace(0.0, p.t_end, p.n_output)
    samples = [np.array([[0.0, p.x0, p.u0, 0.0]])]
    stop_times: list[float] = []
    t, state = 0.0, np.array([p.x0, p.u0, 0.0])

    def finish(status: str) -> Result:
        data = np.vstack(samples)
        t_s, x_s, u_s, work_s = data.T
        return Result(t_s, x_s, u_s, work_s, status, stop_times)

    for _ in range(MAX_SEGMENTS):
        x, u, work = state
        if u == 0.0:
            slope = float(profile.dh(x))
            if abs(slope) <= p.mu_s:  # трение покоя удерживает тело
                times = np.append(grid[(grid > t) & (grid < p.t_end)], p.t_end)
                times = times[times > t]
                rest = np.tile([x, 0.0, work], (len(times), 1))
                samples.append(np.column_stack([times, rest]))
                return finish("rest")
            direction = -np.sign(slope)
        else:
            direction = np.sign(u)

        if normal_acceleration(profile, x, u, p.g) <= 0:
            return finish("liftoff")
        if (x >= profile.x_max and direction > 0) or (
            x <= profile.x_min and direction < 0
        ):
            return finish("left_domain")

        def stop(_t, s):
            return s[1]

        def liftoff(_t, s):
            xc = np.clip(s[0], profile.x_min, profile.x_max)
            return normal_acceleration(profile, xc, s[1], p.g)

        def upper(_t, s):
            return s[0] - profile.x_max

        def lower(_t, s):
            return s[0] - profile.x_min

        events = [stop, liftoff, upper, lower]
        for event, crossing in zip(events, (-direction, -1, 1, -1), strict=True):
            event.terminal = True  # type: ignore[attr-defined]
            event.direction = crossing  # type: ignore[attr-defined]

        sol = solve_ivp(
            rhs(profile, p.g, p.mu_k, direction),
            (t, p.t_end),
            state,
            method="DOP853",
            rtol=p.rtol,
            atol=p.atol,
            max_step=p.max_step,
            events=events,
            dense_output=True,
        )
        if sol.status < 0:
            raise RuntimeError(sol.message)

        t_new = float(sol.t[-1])
        inner = grid[(grid > t) & (grid < t_new)]
        if len(inner):
            samples.append(np.column_stack([inner, sol.sol(inner).T]))
        state = sol.y[:, -1].copy()
        if sol.t_events[0].size:
            state[1] = 0.0
            stop_times.append(t_new)
        t = t_new
        samples.append(np.array([[t, *state]]))

        if sol.t_events[1].size:
            return finish("liftoff")
        if sol.t_events[2].size or sol.t_events[3].size:
            return finish("left_domain")
        if sol.status == 0:
            return finish("completed")

    raise RuntimeError("слишком много остановок: проверьте параметры")
