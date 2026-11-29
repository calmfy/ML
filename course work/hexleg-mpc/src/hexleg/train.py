"""Обучение: MLP и линейный бейзлайн имитируют MPC. Метрики -> data/processed/metrics.json."""
from __future__ import annotations

import argparse
import json

from . import model as M
from .data import ROOT, TARGETS, feature_columns, load_config, load_mpc, split_by_episode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)

    df, source = load_mpc(cfg)
    feats = feature_columns(df)
    parts = split_by_episode(df, cfg["split"]["train"], cfg["split"]["val"], cfg["model"]["seed"])
    X = {k: v[feats] for k, v in parts.items()}
    Y = {k: v[TARGETS] for k, v in parts.items()}

    mlp_cfg = cfg["model"]
    models = {
        "linear": M.build_linear(),
        "mlp": M.build_mlp(mlp_cfg["hidden"], mlp_cfg["activation"], mlp_cfg["max_iter"], mlp_cfg["seed"]),
    }
    metrics = {"data_source": source, "n_features": len(feats),
               "rows": {k: len(v) for k, v in parts.items()}, "rmse_deg_test": {}}
    for name, m in models.items():
        m.fit(X["train"], Y["train"])
        metrics["rmse_deg_test"][name] = [round(float(x), 3) for x in M.rmse_deg(m, X["test"], Y["test"])]

    out = ROOT / cfg["paths"]["processed"]
    M.save(models["mlp"], out / "mlp.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"data source: {source}  features: {len(feats)}  rows: {metrics['rows']}")
    print("RMSE по команде, град (coxa, femur, tibia), test:")
    for name, v in metrics["rmse_deg_test"].items():
        print(f"  {name:7s} {v}")


if __name__ == "__main__":
    main()
