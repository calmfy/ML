"""Симуляция ноги (3 DOF) на серво типа Feetech STS3215 и эксперт-MPC.

ВАЖНО: это СИНТЕТИЧЕСКИЕ данные. Параметры серв правдоподобные, но не измерены
на железе. Реальные логи кладутся в data/raw в том же формате колонок.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TICKS = 4096                       # 12-бит энкодер STS3215
RAD_PER_TICK = 2 * np.pi / TICKS
L1, L2, L3 = 0.045, 0.080, 0.120   # coxa, femur, tibia, м
M2, M3 = 0.060, 0.050              # массы звеньев вместе с сервой, кг
G = 9.81
STALL_TORQUE = 1.9                 # Н*м, порядок величины для STS3215
Q_LIM = np.deg2rad([[-45, 45], [-90, 90], [-130, 10]])
REF_IDX = [1, 2, 4, 7, 10]         # какие шаги опорной траектории видит сеть


# ---------------- привод ----------------
class Servo:
    """Позиционная серва: инерция 1-го порядка + лимит скорости (падает с нагрузкой)
    + зона нечувствительности + люфт + задержка + квантование энкодера."""

    def __init__(self, rng: np.random.Generator, dt: float):
        self.rng, self.dt = rng, dt
        self.tau = rng.uniform(0.045, 0.085)
        self.vmax = rng.uniform(4.0, 5.5)
        self.deadband = np.deg2rad(rng.uniform(0.2, 0.6))
        self.backlash = np.deg2rad(rng.uniform(0.3, 0.9))
        self.derate = rng.uniform(0.5, 0.9)
        self.delay = int(rng.integers(0, 2))
        self.q = 0.0
        self._side = 1.0
        self._buf: list[float] = []

    def step(self, u: float, tau_load: float) -> float:
        self._buf.append(u)
        u_eff = self._buf.pop(0) if len(self._buf) > self.delay else self.q
        sub = 10
        h = self.dt / sub
        for _ in range(sub):
            e = u_eff - self.q
            if abs(e) < self.deadband:
                e = 0.0
            vmax = self.vmax * (1 - self.derate * min(abs(tau_load) / STALL_TORQUE, 1.0))
            dq = float(np.clip(e / self.tau, -vmax, vmax)) * h
            if dq != 0 and np.sign(dq) != self._side:
                self._side = np.sign(dq)
                dq *= 0.4                      # съели люфт
            self.q += dq
        return self.q

    def read(self, q_true: float) -> float:
        ticks = np.round((q_true + self.rng.normal(0, 0.4 * RAD_PER_TICK)) / RAD_PER_TICK)
        return float(ticks * RAD_PER_TICK)


def gravity_torque(q: np.ndarray) -> np.ndarray:
    a2, a3 = q[1], q[1] + q[2]
    t2 = G * (M2 * 0.5 * L2 * np.cos(a2) + M3 * (L2 * np.cos(a2) + 0.5 * L3 * np.cos(a3)))
    t3 = G * M3 * 0.5 * L3 * np.cos(a3)
    return np.array([0.0, t2, t3])


# ---------------- кинематика ----------------
def fk(q: np.ndarray) -> np.ndarray:
    r = L1 + L2 * np.cos(q[1]) + L3 * np.cos(q[1] + q[2])
    z = L2 * np.sin(q[1]) + L3 * np.sin(q[1] + q[2])
    return np.array([r * np.cos(q[0]), r * np.sin(q[0]), z])


def ik(p: np.ndarray) -> np.ndarray:
    x, y, z = p
    q1 = np.arctan2(y, x)
    r = np.hypot(x, y) - L1
    c3 = np.clip((r * r + z * z - L2**2 - L3**2) / (2 * L2 * L3), -1, 1)
    q3 = -np.arccos(c3)
    q2 = np.arctan2(z, r) - np.arctan2(L3 * np.sin(q3), L2 + L3 * np.cos(q3))
    return np.clip(np.array([q1, q2, q3]), Q_LIM[:, 0], Q_LIM[:, 1])


def foot_traj(n, dt, step_len, step_h, period, center, phase0):
    t = np.arange(n) * dt
    ph = (2 * np.pi * t / period + phase0) % (2 * np.pi)
    x = center[0] + step_len * np.cos(ph) * 0.5
    y = center[1] + 0.3 * step_len * np.sin(ph) * 0.5
    z = center[2] + step_h * np.maximum(np.sin(ph), 0) ** 0.7 * (ph < np.pi)
    return np.stack([x, y, z], 1)


# ---------------- эксперт-MPC ----------------
class MPC:
    """Нелинейный MPC по одному суставу.

    Номинальная модель: q+ = q + clip(B*(u-q), +-vlim), где vlim падает с
    гравитационной нагрузкой. Кандидаты траекторий строятся вокруг линейного
    решения (масштаб x смещение), прокатываются через модель, выбирается лучший.
    Детерминирован -> метки для обучения без шума оптимизатора.
    """

    VMAX_NOM = 4.6
    TAU_NOM = 0.065
    LAM = 0.02

    def __init__(self, dt: float = 0.02, horizon: int = 10):
        self.dt, self.H = dt, horizon
        H = horizon
        self.A = 1 - dt / self.TAU_NOM
        self.B = dt / self.TAU_NOM
        self.F = np.array([self.A ** (j + 1) for j in range(H)])
        Gm = np.zeros((H, H))
        for j in range(H):
            for i in range(j + 1):
                Gm[j, i] = self.A ** (j - i) * self.B
        D = np.eye(H) - np.eye(H, k=-1)
        M = np.linalg.inv(Gm.T @ Gm + self.LAM * D.T @ D)
        self.Mx = M @ Gm.T
        self.Mu = self.LAM * M @ (D.T @ np.eye(H)[:, 0])
        self.ramp = np.linspace(0, 1, H)
        scales = np.linspace(0.6, 1.5, 7)
        offs = np.linspace(-0.12, 0.12, 9)
        self.cand = np.array([[s, o] for s in scales for o in offs])

    def __call__(self, j: int, q_all: np.ndarray, u_prev: float, ref_h: np.ndarray) -> float:
        qj = q_all[j]
        tg = abs(gravity_torque(q_all)[j])
        vlim = self.VMAX_NOM * (1 - 0.7 * min(tg / STALL_TORQUE, 1.0)) * self.dt
        U_lin = self.Mx @ (ref_h - self.F * qj) + self.Mu * u_prev
        U = self.cand[:, :1] * U_lin[None, :] + self.cand[:, 1:2] * self.ramp[None, :]
        U = np.clip(U, Q_LIM[j, 0], Q_LIM[j, 1])
        x = np.full(len(U), qj)
        up = np.full(len(U), u_prev)
        cost = np.zeros(len(U))
        for h in range(self.H):
            x = x + np.clip(self.B * (U[:, h] - x), -vlim, vlim)
            cost += (x - ref_h[h]) ** 2 + self.LAM * (U[:, h] - up) ** 2
            up = U[:, h]
        return float(U[np.argmin(cost), 0])


# ---------------- генерация таблиц ----------------
def gen_servo_id(rng, dt=0.02, n_ep=24, n=500) -> pd.DataFrame:
    rows = []
    for ep in range(n_ep):
        sv = Servo(rng, dt)
        joint = ep % 3
        lim = Q_LIM[joint]
        kind = ["step", "chirp", "multisine"][ep % 3]
        t = np.arange(n) * dt
        if kind == "step":
            u = np.repeat(rng.uniform(lim[0] * .8, lim[1] * .8, n // 50 + 1), 50)[:n]
        elif kind == "chirp":
            u = 0.5 * lim[1] * np.sin(2 * np.pi * np.cumsum(0.2 + 3.0 * t / t[-1]) * dt)
        else:
            u = sum(rng.uniform(0.1, 0.35) * lim[1] * np.sin(2 * np.pi * rng.uniform(0.3, 3) * t + rng.uniform(0, 6))
                    for _ in range(4))
        u = np.clip(u, lim[0], lim[1])
        pose = np.array([0, 0.3, -1.0])
        q_prev = 0.0
        for k in range(n):
            pose[joint] = sv.q
            tg = gravity_torque(pose)[joint]
            sv.step(u[k], tg)
            q_enc = sv.read(sv.q)
            rows.append(dict(episode=ep, t=round(t[k], 3), joint=joint, signal=kind,
                             cmd_rad=u[k], enc_rad=q_enc,
                             enc_ticks=int(round(q_enc / RAD_PER_TICK)) % TICKS,
                             vel_rad_s=(q_enc - q_prev) / dt,
                             load_pct=100 * np.clip(tg / STALL_TORQUE + rng.normal(0, .01), -1, 1)))
            q_prev = q_enc
    return pd.DataFrame(rows)


def gen_mpc(rng, dt=0.02, horizon=10, n_ep=80, n=600) -> pd.DataFrame:
    mpc = MPC(dt, horizon)
    rows = []
    for ep in range(n_ep):
        servos = [Servo(rng, dt) for _ in range(3)]
        step_len = rng.uniform(0.04, 0.12)
        step_h = rng.uniform(0.02, 0.06)
        period = rng.uniform(0.35, 1.8)
        center = np.array([0.13 + rng.uniform(-.02, .02), rng.uniform(-.02, .02), -0.09 + rng.uniform(-.02, .02)])
        traj = foot_traj(n + horizon + 1, dt, step_len, step_h, period, center, rng.uniform(0, 2 * np.pi))
        qref = np.array([ik(p) for p in traj])
        u_prev = qref[0].copy()
        for s, q0 in zip(servos, qref[0]):
            s.q = q0
        q_enc, dq_enc, load = qref[0].copy(), np.zeros(3), np.zeros(3)
        for k in range(n):
            ref_h = qref[k + 1: k + 1 + horizon]
            u = np.array([mpc(j, q_enc, u_prev[j], ref_h[:, j]) for j in range(3)])
            row = dict(episode=ep, step=k, t=round(k * dt, 3))
            for j in range(3):
                row[f"q{j+1}"], row[f"dq{j+1}"] = q_enc[j], dq_enc[j]
                row[f"u_prev{j+1}"], row[f"load{j+1}"] = u_prev[j], load[j]
            for r in REF_IDX:
                for j in range(3):
                    row[f"ref{r}_q{j+1}"] = ref_h[r - 1, j]
            for j in range(3):
                row[f"u_mpc{j+1}"] = u[j]
            q_true = np.array([s.q for s in servos])
            tg = gravity_torque(q_true)
            q_new = np.array([servos[j].step(u[j], tg[j]) for j in range(3)])
            q_enc_new = np.array([servos[j].read(q_new[j]) for j in range(3)])
            for j in range(3):
                row[f"q{j+1}_next"] = q_enc_new[j]
            row["foot_x"], row["foot_y"], row["foot_z"] = fk(q_enc_new)
            rows.append(row)
            dq_enc = (q_enc_new - q_enc) / dt
            q_enc, u_prev = q_enc_new, u
            load = 100 * np.clip(tg / STALL_TORQUE + rng.normal(0, .01, 3), -1, 1)
    return pd.DataFrame(rows)
