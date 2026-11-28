"""Чтение конфигурации и сохранение результатов с метаданными воспроизведения."""

import csv
import hashlib
import json
import platform
import subprocess
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from slope_sim.model import normal_acceleration, specific_energy
from slope_sim.profiles import PROFILES, Profile
from slope_sim.solver import Params, Result


def load_config(path: Path) -> tuple[Profile, Params, dict]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(raw) != {"profile", "params"}:
        raise ValueError("в конфигурации нужны ровно секции [profile] и [params]")
    spec = dict(raw["profile"])
    kind = spec.pop("kind", None)
    if kind not in PROFILES:
        raise ValueError(f"profile.kind должен быть одним из {sorted(PROFILES)}")
    # Неизвестные или пропущенные ключи вызывают TypeError.
    return PROFILES[kind](**spec), Params(**raw["params"]), raw


def git_commit(root: Path) -> str:
    """Хеш HEAD репозитория проекта; пометка -dirty при незафиксированных правках."""
    if not (root / ".git").exists():
        return "unknown"

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_results(
    out: Path, config_path: Path, raw: dict, profile: Profile, p: Params, r: Result
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    energy = specific_energy(profile, r.x, r.u, p.g)
    residual = energy + r.work - energy[0]
    normal = normal_acceleration(profile, r.x, r.u, p.g)

    with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["t_s", "x_m", "y_m", "u_m_per_s", "N_per_m_m_per_s2",
             "energy_J_per_kg", "friction_work_J_per_kg"]
        )  # fmt: skip
        writer.writerows(
            zip(r.t, r.x, profile.h(r.x), r.u, normal, energy, r.work, strict=True)
        )

    summary = {
        "status": r.status,
        "t_final_s": float(r.t[-1]),
        "x_final_m": float(r.x[-1]),
        "u_final_m_per_s": float(r.u[-1]),
        "friction_work_J_per_kg": float(r.work[-1]),
        "max_energy_residual_J_per_kg": float(np.max(np.abs(residual))),
        "n_stops": len(r.stop_times),
        "config": raw,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "git_commit": git_commit(Path(__file__).resolve().parents[2]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {n: version(n) for n in ("numpy", "scipy", "matplotlib")},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
