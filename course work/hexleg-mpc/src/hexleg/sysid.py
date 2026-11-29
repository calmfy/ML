"""Идентификация модели привода по данным энкодера.

Модель (на сустав): q+ = q + clip((u_eff - q)/tau, +-vmax*(1 - k*|load|/100))*dt,
с зоной нечувствительности. Параметры (tau, vmax, k, deadband) подгоняются
least_squares по открытому прогону на измеренных командах.
Сравнение с наивной моделью "q = cmd" показывает, что привод важен.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import least_squares

from .data import ROOT, load_config, load_servo_id


def simulate(params, cmd, load, q0, dt):
    tau, vmax, k, db = params
    q = np.empty_like(cmd)
    x = q0
    for i in range(len(cmd)):
        e = cmd[i] - x
        if abs(e) < db:
            e = 0.0
        vl = max(vmax * (1 - k * abs(load[i]) / 100), 0.05)
        x = x + np.clip(e / tau, -vl, vl) * dt
        q[i] = x
    return q


def fit_joint(df_j, dt):
    eps = [g for _, g in df_j.groupby("episode")]

    def resid(p):
        return np.concatenate([simulate(p, g.cmd_rad.values, g.load_pct.values, g.enc_rad.values[0], dt) - g.enc_rad.values
                               for g in eps])

    res = least_squares(resid, x0=[0.07, 4.5, 0.5, 0.005], bounds=([0.01, 1.0, 0.0, 0.0], [0.3, 10.0, 1.0, 0.05]))
    naive = np.concatenate([g.cmd_rad.values - g.enc_rad.values for g in eps])
    return {
        "tau": res.x[0], "vmax": res.x[1], "load_derate": res.x[2], "deadband_rad": res.x[3],
        "rmse_model_deg": float(np.rad2deg(np.sqrt(np.mean(resid(res.x) ** 2)))),
        "rmse_naive_deg": float(np.rad2deg(np.sqrt(np.mean(naive ** 2)))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    df, source = load_servo_id(cfg)
    dt = cfg["sim"]["dt"]
    out = {"source": source, "joints": {}}
    for j, g in df.groupby("joint"):
        out["joints"][int(j) + 1] = {k: round(v, 5) for k, v in fit_joint(g, dt).items()}
    path = ROOT / cfg["paths"]["processed"] / "sysid.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
