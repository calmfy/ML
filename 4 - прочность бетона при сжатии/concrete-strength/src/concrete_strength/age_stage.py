"""Post hoc: как прочность зависит от возраста.

Относительная прочность S(t)/S(28) по измерениям, три простые формулы на составах
с не менее чем пятью возрастами и то же отношение по прогнозам моделей.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from concrete_strength import models, trend_stage

MIN_AGES = 5
REFERENCE_AGE = 28.0
# Возрасты, для которых в отчёте сравниваются измерения и прогнозы.
TABLE_AGES = [1.0, 3.0, 7.0, 14.0, 28.0, 56.0, 90.0, 180.0, 365.0]


def log_law(t, a, b):
    return a + b * np.log(t)


def saturation(t, s_inf, k):
    return s_inf * t / (t + k)


def power_law(t, a, b):
    return a * t**b


# имя: (функция, начальное приближение, границы параметров)
LAWS = {
    "log": (log_law, (10.0, 10.0), ([-200, -50], [200, 50])),
    "saturation": (saturation, (50.0, 10.0), ([1, 0.01], [500, 500])),
    "power": (power_law, (10.0, 0.3), ([0.01, 0.01], [200, 2.0])),
}


def mean_by_age(d) -> pd.DataFrame:
    """Средняя прочность: строки — составы, столбцы — возраст."""
    return d.table.groupby([d.exact_mix, d.table.age]).strength.mean().unstack()


def observed_relative(d) -> pd.DataFrame:
    """Сводка S(t)/S(28) по составам, у которых измерены оба возраста."""
    means = mean_by_age(d)
    ratio = means.div(means[REFERENCE_AGE], axis=0).drop(columns=REFERENCE_AGE)
    rows = []
    for age, values in ratio.items():
        values = values.dropna()
        if len(values):
            q25, median, q75 = np.percentile(values, [25, 50, 75])
            rows.append(
                {"age": age, "n_mixes": len(values), "q25": q25, "median": median,
                 "q75": q75}
            )  # fmt: skip
    return pd.DataFrame(rows)


def fit_laws(d) -> pd.DataFrame:
    """Подгонка формул по каждому составу; RMSE по измеренным возрастам."""
    means = mean_by_age(d)
    rows = []
    for mix, values in means[means.notna().sum(axis=1) >= MIN_AGES].iterrows():
        values = values.dropna()
        t, s = values.index.to_numpy(float), values.to_numpy()
        for name, (law, start, bounds) in LAWS.items():
            try:
                popt, _ = curve_fit(law, t, s, p0=start, bounds=bounds, maxfev=20000)
                error = law(t, *popt) - s
                rmse = float(np.sqrt(np.mean(error**2)))
            except RuntimeError:
                popt, rmse = (np.nan, np.nan), np.nan
            rows.append(
                {"mix": mix, "law": name, "n_ages": len(t), "rmse": rmse,
                 "p1": popt[0], "p2": popt[1]}
            )  # fmt: skip
    return pd.DataFrame(rows)


def model_relative(d, cfg, out) -> pd.DataFrame:
    """S(t)/S(28) по прогнозам всех составов: медиана и квартили по составам,
    для MLP отдельно по каждой инициализации."""
    chosen = pd.read_csv(out / "trend_params.csv")
    y = d.table.strength.to_numpy()
    recipe = trend_stage.mixes(d)
    ages = np.unique(
        np.r_[trend_stage.age_grid(cfg["trend"]["age_grid_points"]), TABLE_AGES]
    )
    at_28 = int(np.flatnonzero(ages == REFERENCE_AGE)[0])
    rows = []
    for features, kind in (("physical", "ridge"), ("physical", "mlp"), ("raw", "mlp")):
        row = chosen[(chosen.features == features) & (chosen.model == kind)].iloc[0]
        params = {"alpha": row.alpha}
        if kind == "mlp":
            params["width"] = int(row.width)
        X = models.features(d.table, features)
        inits = range(cfg["trend"]["n_init"]) if kind == "mlp" else [0]
        for init in inits:
            model = models.fit(kind, params, X, y, init, cfg["mlp"]["max_iter"])
            pred = trend_stage.curves(model, features, recipe, ages)
            ratio = pred / pred[:, [at_28]]
            q25, median, q75 = np.percentile(ratio, [25, 50, 75], axis=0)
            rows.append(
                pd.DataFrame(
                    {
                        "features": features,
                        "model": kind,
                        "init": init,
                        "age": ages,
                        "q25": q25,
                        "median": median,
                        "q75": q75,
                    }
                )  # fmt: skip
            )
    return pd.concat(rows)


def run(d, cfg, out):
    observed_relative(d).to_csv(out / "age_observed.csv", index=False)
    fit_laws(d).to_csv(out / "age_laws.csv", index=False)
    model_relative(d, cfg, out).to_csv(out / "age_models.csv", index=False)
    print("  зависимость от возраста готова", flush=True)
