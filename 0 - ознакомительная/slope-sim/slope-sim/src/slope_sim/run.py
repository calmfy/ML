"""Точка входа: python -m slope_sim.run configs/bowl.toml"""

import argparse
from pathlib import Path

from slope_sim.data import load_config, save_results
from slope_sim.plot import save_plot
from slope_sim.solver import simulate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, help="по умолчанию results/<имя конфига>")
    args = parser.parse_args(argv)

    profile, params, raw = load_config(args.config)
    result = simulate(profile, params)
    out = args.out or Path("results") / args.config.stem
    s = save_results(out, args.config, raw, profile, params, result)
    save_plot(out / "plot.png", profile, params, result)
    print(
        f"{s['status']}: t = {s['t_final_s']:.4f} с, x = {s['x_final_m']:.6f} м, "
        f"u = {s['u_final_m_per_s']:.6f} м/с, "
        f"невязка энергии <= {s['max_energy_residual_J_per_kg']:.2e} Дж/кг"
    )
    print(f"Результаты: {out}")


if __name__ == "__main__":
    main()
