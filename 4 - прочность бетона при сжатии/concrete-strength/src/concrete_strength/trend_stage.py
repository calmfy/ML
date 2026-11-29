"""Тренды по возрасту и воде для фиксированных составов; влияние L2."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from concrete_strength import data, models

AGE_MIN, AGE_FROM, AGE_MAX = 1.0, 3.0, 365.0


def mixes(d) -> pd.DataFrame:
    """По одной строке на точный состав."""
    first = np.unique(d.exact_mix, return_index=True)[1]
    return d.table.iloc[first][data.INGREDIENTS].reset_index(drop=True)


def age_grid(points: int) -> np.ndarray:
    return np.unique(np.r_[np.geomspace(AGE_MIN, AGE_MAX, points), AGE_FROM, 28.0])


def curves(model, name: str, recipe: pd.DataFrame, ages: np.ndarray) -> np.ndarray:
    """Прогноз [состав, возраст]."""
    frame = recipe.loc[recipe.index.repeat(len(ages))].assign(
        age=np.tile(ages, len(recipe))
    )
    return model.predict(models.features(frame, name)).reshape(len(recipe), -1)


def max_drop(values: np.ndarray) -> np.ndarray:
    """Наибольшее падение ниже ранее достигнутого максимума в каждой строке."""
    return (np.maximum.accumulate(values, axis=1) - values).max(axis=1)


def max_rise(values: np.ndarray) -> np.ndarray:
    return max_drop(-values)


def observed_gain(d, start: float, end: float) -> pd.Series:
    """Измеренный прирост прочности по составам с обоими возрастами."""
    means = d.table.groupby([d.exact_mix, d.table.age]).strength.mean().unstack()
    return (means[end] - means[start]).dropna()


def age_summary(d, model, name, cfg) -> dict[str, float]:
    t = cfg["trend"]
    recipe = mixes(d)
    ages = age_grid(t["age_grid_points"])
    pred = curves(model, name, recipe, ages)
    main = pred[:, ages >= AGE_FROM]
    late = pred[:, ages >= 28.0]
    drop = max_drop(main)
    observed = d.table.groupby(d.exact_mix).age.agg(["min", "max", "nunique"])
    inside = np.array(
        [
            max_drop(pred[i : i + 1, (ages >= low) & (ages <= high)])[0]
            for i, (low, high, n) in enumerate(observed.to_numpy())
            if n > 1
        ]
    )
    bad = drop > t["tolerance"]
    negative = ages[ages >= AGE_FROM][(main < 0).any(axis=0)]
    at_28, at_end = pred[:, ages == 28.0][:, 0], pred[:, -1]
    # Прирост 28 -> 180 суток на составах, где измерены оба возраста.
    both = observed_gain(d, 28, 180).index.to_numpy()
    seen = curves(model, name, recipe.iloc[both], np.array([28.0, 180.0]))
    return {
        "share_violating": float(bad.mean()),
        "share_violating_after_28": float((max_drop(late) > t["tolerance"]).mean()),
        "share_violating_observed": float((inside > t["tolerance"]).mean()),
        "median_drop_violators": float(np.median(drop[bad])) if bad.any() else 0.0,
        "max_drop": float(drop.max()),
        "share_below_0": float((main < 0).any(axis=1).mean()),
        "share_above_100": float((main > 100).any(axis=1).mean()),
        "min_prediction": float(main.min()),
        "last_negative_age": float(negative.max()) if len(negative) else 0.0,
        "median_gain_28_365": float(np.median(at_end - at_28)),
        "median_gain_28_180_seen": float(np.median(seen[:, 1] - seen[:, 0])),
    }


def water_summary(d, model, name, cfg) -> dict[str, float]:
    t = cfg["trend"]
    recipe = mixes(d)
    low, high = d.table.water.min(), d.table.water.max()
    offsets = np.linspace(-t["water_delta"], t["water_delta"], 31)
    water = np.clip(recipe.water.to_numpy()[:, None] + offsets, low, high)
    frame = recipe.loc[recipe.index.repeat(len(offsets))].assign(
        water=water.ravel(), age=float(t["water_age"])
    )
    pred = model.predict(models.features(frame, name)).reshape(len(recipe), -1)
    width = water[:, -1] - water[:, 0]
    per_10 = 10 * (pred[:, -1] - pred[:, 0]) / width
    return {
        "share_water_rise": float((max_rise(pred) > t["tolerance"]).mean()),
        "median_change_per_10kg": float(np.median(per_10)),
    }


def trends(d, cfg, out):
    y = d.table.strength.to_numpy()
    rows = np.arange(len(y))
    max_iter = cfg["mlp"]["max_iter"]
    ages = age_grid(cfg["trend"]["age_grid_points"])
    recipe = mixes(d)
    summary, saved, chosen = [], [], []
    for name in cfg["feature_sets"]:
        X = models.features(d.table, name)
        for kind in models.KINDS:
            # 5 блоков на всех данных для выбора параметров.
            full = {**cfg, "n_inner": cfg["n_outer"]}
            params, info = models.select(d, rows, name, kind, "record", 300, full)
            chosen.append({"features": name, "model": kind, **params, **info})
            inits = range(cfg["trend"]["n_init"]) if kind == "mlp" else [0]
            for init in inits:
                model = models.fit(kind, params, X, y, init, max_iter)
                summary.append(
                    {
                        "features": name,
                        "model": kind,
                        "init": init,
                        **age_summary(d, model, name, cfg),
                        **water_summary(d, model, name, cfg),
                        "converged": models.converged(model, max_iter),
                    }
                )
                pred = curves(model, name, recipe, ages)
                saved.append(
                    pd.DataFrame(
                        {
                            "features": name,
                            "model": kind,
                            "init": init,
                            "mix": np.repeat(recipe.index, len(ages)),
                            "age": np.tile(ages, len(recipe)),
                            "pred": pred.ravel(),
                        }
                    )
                )
            print(f"  тренды: {name}, {kind}", flush=True)
    pd.DataFrame(summary).to_csv(out / "trend_summary.csv", index=False)
    pd.DataFrame(chosen).to_csv(out / "trend_params.csv", index=False)
    # Кривые всех составов велики, поэтому сохраняются только составы для графика.
    shown = example_mixes(d)
    table = pd.concat(saved)
    table[table["mix"].isin(shown)].to_csv(out / "age_curves.csv", index=False)


def example_mixes(d, count: int = 4) -> list[int]:
    """Составы с >= 5 разными возрастами, равномерно по отношению вода/вяжущее."""
    ages = d.table.groupby(d.exact_mix).age.nunique()
    candidates = ages[ages >= 5].index.to_numpy()
    ratio = models.water_binder(mixes(d)).to_numpy()[candidates]
    ordered = candidates[np.argsort(ratio, kind="stable")]
    picks = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return [int(ordered[i]) for i in picks]


def l2_point(d, cfg, width, alpha) -> dict:
    X = models.features(d.table, "physical")
    y = d.table.strength.to_numpy()
    rows = np.arange(len(y))
    max_iter = cfg["mlp"]["max_iter"]
    params = {"width": width, "alpha": alpha}
    train_rmse, valid_rmse = [], []
    for train, valid in data.folds(d, rows, "record", cfg["n_outer"], 400):
        model = models.fit("mlp", params, X[train], y[train], max_iter=max_iter)
        train_rmse.append(models.metrics(y[train], model.predict(X[train]))["rmse"])
        valid_rmse.append(models.metrics(y[valid], model.predict(X[valid]))["rmse"])
    shares, water, norms, done = [], [], [], []
    for init in range(cfg["l2"]["n_init"]):
        model = models.fit("mlp", params, X, y, init, max_iter)
        shares.append(age_summary(d, model, "physical", cfg)["share_violating"])
        water.append(water_summary(d, model, "physical", cfg)["share_water_rise"])
        weights = model.regressor_[-1].coefs_
        norms.append(float(np.sqrt(sum((w**2).sum() for w in weights))))
        done.append(models.converged(model, max_iter))
    return {
        **params,
        "train_rmse": np.mean(train_rmse),
        "valid_rmse": np.mean(valid_rmse),
        "valid_rmse_sd": np.std(valid_rmse, ddof=1),
        "share_violating": np.median(shares),
        "share_violating_min": np.min(shares),
        "share_violating_max": np.max(shares),
        "share_water_rise": np.median(water),
        "weight_norm": np.median(norms),
        "converged_share": np.mean(done),
    }


def ridge_path(d, cfg) -> pd.DataFrame:
    """Та же проверка L2 для Ridge: те же блоки и признаки physical."""
    X = models.features(d.table, "physical")
    y = d.table.strength.to_numpy()
    splits = data.folds(d, np.arange(len(y)), "record", cfg["n_outer"], 400)
    rows = []
    for params in models.grid("ridge", cfg):
        train_rmse, valid_rmse = [], []
        for train, valid in splits:
            model = models.fit("ridge", params, X[train], y[train])
            on_train = models.metrics(y[train], model.predict(X[train]))
            on_valid = models.metrics(y[valid], model.predict(X[valid]))
            train_rmse.append(on_train["rmse"])
            valid_rmse.append(on_valid["rmse"])
        rows.append(
            {
                **params,
                "train_rmse": np.mean(train_rmse),
                "valid_rmse": np.mean(valid_rmse),
            }
        )
    return pd.DataFrame(rows)


def wide(d, cfg, out):
    """Post hoc: сети шире заранее заданной сетки на тех же блоках, что и L2."""
    c = cfg["wide"]
    points = [(w, a) for w in c["widths"] for a in c["alphas"]]
    results = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(l2_point)(d, cfg, w, a) for w, a in points
    )
    pd.DataFrame(results).to_csv(out / "wide.csv", index=False)
    print("  широкие сети готовы", flush=True)


def l2_path(d, cfg, out):
    points = [(w, a) for w in cfg["mlp"]["widths"] for a in cfg["l2"]["alphas"]]
    results = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(l2_point)(d, cfg, w, a) for w, a in points
    )
    pd.DataFrame(results).to_csv(out / "l2_path.csv", index=False)
    ridge_path(d, cfg).to_csv(out / "l2_ridge.csv", index=False)
    print("  L2 готово", flush=True)
