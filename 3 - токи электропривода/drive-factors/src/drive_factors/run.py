"""Расчёты: python -m drive_factors.run configs/main.toml [--stage all]"""

import argparse
import hashlib
import json
import platform
import tomllib
from importlib.metadata import version
from pathlib import Path

from drive_factors import (
    alt_cluster_stage,
    data,
    embed_stage,
    extra_stage,
    fa_stage,
    pca_stage,
)

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    "pca": pca_stage.run,
    "fa": fa_stage.run,
    "embed": embed_stage.run,
    "extra": extra_stage.run,
    "altcluster": alt_cluster_stage.run,
}
LIMITS = {"pca": 8000, "n_fa": 2000, "n_tsne": 1000, "n_cluster": 1200}


def load_config(path: Path) -> dict:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    if cfg["n_train"] + cfg["n_test"] > LIMITS["pca"]:
        raise ValueError("нарушено ограничение PCA: не более 8000 строк")
    for key in ("n_fa", "n_tsne", "n_cluster"):
        if cfg[key] > LIMITS[key]:
            raise ValueError(f"нарушено ограничение {key} <= {LIMITS[key]}")
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    d = data.load()
    for name in STAGES if args.stage == "all" else [args.stage]:
        print(f"Этап: {name}", flush=True)
        STAGES[name](d, cfg, args.out)
    meta = {
        "config": cfg,
        "data_sha256": data.SHA256,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            n: version(n) for n in ("numpy", "pandas", "scipy", "scikit-learn")
        },
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Готово", flush=True)


if __name__ == "__main__":
    main()
