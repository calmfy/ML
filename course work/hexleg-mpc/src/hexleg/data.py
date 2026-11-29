"""Данные: генерация синтетики, загрузка (реальные логи приоритетнее), сплит по эпизодам."""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from . import sim

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ["u_mpc1", "u_mpc2", "u_mpc3"]
_FEAT_PREFIX = ("q", "dq", "u_prev", "load", "ref")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.toml"
    with open(path, "rb") as f:
        return tomllib.load(f)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(_FEAT_PREFIX) and not c.endswith("_next")]


def build_synthetic(cfg: dict, out_dir: Path) -> None:
    """Сгенерировать синтетические датасеты в data/processed."""
    s = cfg["sim"]
    rng = np.random.default_rng(s["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sim.gen_servo_id(rng, s["dt"], s["n_episodes_sysid"], s["steps_sysid"]).round(6).to_csv(out_dir / "servo_id.csv", index=False)
    sim.gen_mpc(rng, s["dt"], s["horizon"], s["n_episodes_mpc"], s["steps_per_episode"]).round(6).to_csv(out_dir / "mpc_dataset.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps({"source": "synthetic", "generator": "hexleg.sim", "seed": s["seed"]}, indent=2))


def resolve(name: str, cfg: dict) -> tuple[Path, str]:
    """Реальные данные (data/raw) приоритетнее синтетики (data/processed)."""
    raw, proc = ROOT / cfg["paths"]["raw"] / name, ROOT / cfg["paths"]["processed"] / name
    if raw.exists():
        return raw, "real"
    if not proc.exists():
        build_synthetic(cfg, ROOT / cfg["paths"]["processed"])
    return proc, "synthetic"


def load_mpc(cfg: dict) -> tuple[pd.DataFrame, str]:
    path, source = resolve("mpc_dataset.csv", cfg)
    return pd.read_csv(path), source


def load_servo_id(cfg: dict) -> tuple[pd.DataFrame, str]:
    path, source = resolve("servo_id.csv", cfg)
    return pd.read_csv(path), source


def split_by_episode(df: pd.DataFrame, train: float, val: float, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Делим по эпизодам, а не по строкам: соседние шаги почти одинаковы (утечка)."""
    eps = df["episode"].unique().copy()
    np.random.default_rng(seed).shuffle(eps)
    n = len(eps)
    a, b = int(train * n), int((train + val) * n)
    parts = {"train": eps[:a], "val": eps[a:b], "test": eps[b:]}
    return {k: df[df["episode"].isin(v)] for k, v in parts.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Сгенерировать синтетические датасеты")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    build_synthetic(cfg, ROOT / cfg["paths"]["processed"])
    print("synthetic datasets written to", ROOT / cfg["paths"]["processed"])


if __name__ == "__main__":
    main()
