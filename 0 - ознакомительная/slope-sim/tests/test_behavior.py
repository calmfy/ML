"""Поведенческие проверки: зона покоя, детерминизм, воспроизводимость метаданных."""

import hashlib
import json
from pathlib import Path

import numpy as np

from slope_sim.model import specific_energy
from slope_sim.profiles import bowl, incline
from slope_sim.run import main
from slope_sim.solver import Params, simulate

G = 9.81
CONFIGS = Path(__file__).parents[1] / "configs"


def test_bowl_stops_inside_static_friction_zone():
    profile, mu_k, mu_s = bowl(2.0), 0.05, 0.08
    r = simulate(profile, Params(x0=1.5, u0=0, t_end=60, mu_k=mu_k, mu_s=mu_s))
    assert r.status == "rest"
    assert abs(float(profile.dh(r.x[-1]))) <= mu_s
    assert len(r.stop_times) >= 2  # было несколько полуколебаний
    e = specific_energy(profile, r.x, r.u, G)
    assert np.max(np.abs(e + r.work - e[0])) < 1e-7


def test_body_on_boundary_of_static_zone_stays():
    r = simulate(incline(0.2), Params(x0=0, u0=0, t_end=2, mu_k=0.1, mu_s=0.2))
    assert r.status == "rest" and np.all(r.x == 0)


def test_body_just_outside_static_zone_slides():
    r = simulate(incline(0.2001), Params(x0=0, u0=0, t_end=2, mu_k=0.1, mu_s=0.2))
    assert r.status == "completed" and r.x[-1] < 0


def test_simulation_is_deterministic():
    params = Params(x0=1.0, u0=0.3, t_end=8, mu_k=0.05, mu_s=0.07)
    a = simulate(bowl(2.0), params)
    b = simulate(bowl(2.0), params)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.u, b.u)


def test_summary_records_reproducibility_metadata(tmp_path):
    config = CONFIGS / "bowl.toml"
    main([str(config), "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert set(summary["packages"]) == {"numpy", "scipy", "matplotlib"}
    assert summary["python"] and summary["platform"] and summary["git_commit"]
