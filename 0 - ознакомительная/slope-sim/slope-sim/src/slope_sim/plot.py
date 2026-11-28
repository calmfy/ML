"""Графики траектории и баланса энергии."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from slope_sim.model import specific_energy  # noqa: E402
from slope_sim.profiles import Profile  # noqa: E402
from slope_sim.solver import Params, Result  # noqa: E402


def save_plot(path: Path, profile: Profile, p: Params, r: Result) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), layout="constrained")
    pad = 0.1 * max(np.ptp(r.x), 1.0)
    xs = np.linspace(
        max(r.x.min() - pad, profile.x_min), min(r.x.max() + pad, profile.x_max), 400
    )
    axes[0].plot(xs, profile.h(xs), color="0.5", label="профиль")
    axes[0].plot(r.x[0], profile.h(r.x[0]), "o", label="старт")
    axes[0].plot(r.x[-1], profile.h(r.x[-1]), "s", label="финиш")
    axes[0].set(xlabel="x, м", ylabel="h, м")
    axes[1].plot(r.t, r.x, label="x, м")
    axes[1].plot(r.t, r.u, label="u, м/с", linestyle="--")
    axes[1].set(xlabel="t, с")
    energy = specific_energy(profile, r.x, r.u, p.g)
    axes[2].plot(r.t, energy - energy[0], label="E − E₀")
    axes[2].plot(r.t, -r.work, label="−W трения", linestyle="--")
    axes[2].set(xlabel="t, с", ylabel="Дж/кг")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Статус: {r.status}")
    fig.savefig(path, dpi=130)
    plt.close(fig)
