"""Точка входа: har-sensors {main,variants,interpret,plots,all} --config configs/default.toml"""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from har_sensors import experiments
from har_sensors.config import load_config
from har_sensors.data import data_checksums, load_har

STAGES = ("main", "variants", "interpret", "models", "plots", "all")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="мягкий лимит времени этапа models (потом можно продолжить повторным запуском)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    root, out = Path(cfg.data_dir), Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_har(root)

    timings: dict[str, float] = {}
    stages = (
        ("main", "variants", "interpret", "models", "plots")
        if args.stage == "all"
        else (args.stage,)
    )
    for stage in stages:
        t0 = time.time()
        if stage == "main":
            experiments.stage_main(cfg, ds, out)
        elif stage == "variants":
            experiments.stage_variants(cfg, ds, out)
        elif stage == "interpret":
            experiments.stage_interpret(cfg, ds, out)
        elif stage == "models":
            experiments.stage_models(cfg, ds, out, args.max_seconds)
        else:
            from har_sensors import plots, report

            plots.make_all(out)
            report.write_tables(out)
        timings[stage] = time.time() - t0

    for stage, name in (
        ("main", "main.json"),
        ("variants", "variants.json"),
        ("interpret", "interpret.json"),
        ("models", "models.json"),
    ):
        if stage not in timings and (out / name).exists():  # время, записанное самим этапом
            seconds = experiments.load_json(out / name).get("seconds")
            if seconds is not None:
                timings[stage] = seconds

    summary = {
        "config": asdict(cfg),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "data_sha256": data_checksums(root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {n: version(n) for n in ("numpy", "scipy", "scikit-learn", "matplotlib")},
        "stage_seconds": timings,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
