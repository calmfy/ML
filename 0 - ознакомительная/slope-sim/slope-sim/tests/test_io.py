"""Проверка входных данных и сквозной запуск."""

import csv
import json
from pathlib import Path

import pytest

from slope_sim.data import load_config
from slope_sim.run import main
from slope_sim.solver import Params

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.toml"))


@pytest.mark.parametrize(
    "bad",
    [
        {"mu_k": -0.1},
        {"mu_k": 0.2, "mu_s": 0.1},
        {"g": 0.0},
        {"t_end": -1.0},
        {"u0": float("nan")},
        {"n_output": 1},
    ],
)
def test_invalid_parameters_rejected(bad):
    with pytest.raises(ValueError):
        Params(**{"x0": 0.0, "u0": 1.0, "t_end": 1.0, **bad})


def test_unknown_key_rejected(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(
        '[profile]\nkind="incline"\nslope=0\n[params]\nx0=0\nu0=1\nt_end=1\nmass=2\n'
    )
    with pytest.raises(TypeError):
        load_config(cfg)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_cli_end_to_end(config, tmp_path):
    main([str(config), "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] in {"completed", "rest", "liftoff"}
    assert summary["max_energy_residual_J_per_kg"] < 1e-7
    with (tmp_path / "trajectory.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert float(rows[-1]["x_m"]) == summary["x_final_m"]
    assert (tmp_path / "plot.png").stat().st_size > 0
