"""Расчёты: python -m concrete_strength.run configs/main.toml [--stage all]"""

import argparse
import hashlib
import json
import platform
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

from concrete_strength import cv_stage, data, late_stage, trend_stage

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    "late": late_stage.run,
    "trend": trend_stage.trends,
    "l2": trend_stage.l2_path,
    "wide": trend_stage.wide,
    "cv": cv_stage.run,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    d = data.load()
    seconds = {}
    for name in STAGES if args.stage == "all" else [args.stage]:
        print(f"Этап: {name}", flush=True)
        start = time.monotonic()
        STAGES[name](d, cfg, args.out)
        seconds[name] = round(time.monotonic() - start)
        print(f"  {seconds[name]} с", flush=True)
    meta = {
        "config": cfg,
        "data_sha256": data.SHA256,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            n: version(n) for n in ("numpy", "pandas", "scikit-learn", "joblib", "xlrd")
        },
        "stage_seconds": seconds,
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Готово", flush=True)


if __name__ == "__main__":
    main()
