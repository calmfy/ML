"""Post hoc: сравнение моделей на отложенной выборке.

Модель и параметры выбираются по средней ошибке проверочных блоков обучающей части;
ошибка на отложенной части считается один раз для каждой модели.
"""

import json

import numpy as np
import pandas as pd

from concrete_strength import data, models

N_HOLDOUT = 5  # доля отложенной части 1/5
DEEP = ("mlp", "mlp_deep")


def holdout(d, split: str, seed: int):
    """Обучающие и отложенные строки: один блок 5-блочного разбиения."""
    return data.folds(d, np.arange(len(d.table)), split, N_HOLDOUT, seed)[0]


def prefixed(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{name}": value for name, value in values.items()}


def architectures(candidates, results):
    """Лучший по проверке вариант α для каждой пары (слои, активация)."""
    best = {}
    for params, (rmse, _, _) in zip(candidates, results, strict=True):
        key = (tuple(params["layers"]), params["activation"])
        if key not in best or rmse < best[key][1]:
            best[key] = (params, rmse)
    return list(best.values())


def run(d, cfg, out):
    c = cfg["compare"]
    y = d.table.strength.to_numpy()
    X = models.features(d.table, c["features"])
    max_iter = cfg["mlp"]["max_iter"]
    valid_cfg = {**cfg, "n_inner": c["n_valid"]}
    scores, candidate_rows, arch_rows = [], [], []
    for split in cfg["split_types"]:
        for seed in c["holdouts"]:
            train, test = holdout(d, split, seed)
            key = {"split": split, "holdout": seed}
            base = np.full(len(test), y[train].mean())
            scores.append(
                {**key, "model": "mean", "init": 0,
                 **prefixed("test", models.metrics(y[test], base)),
                 "n_train": len(train), "n_test": len(test)}
            )  # fmt: skip
            for kind in models.COMPARE_KINDS:
                candidates, results = models.select_all(
                    d, train, c["features"], kind, split, 500 + seed, valid_cfg
                )
                params, info = models.best_of(candidates, results)
                for p, (rmse, mape, done) in zip(candidates, results, strict=True):
                    candidate_rows.append(
                        {**key, "model": kind, "params": json.dumps(p),
                         "val_rmse": rmse, "val_mape": mape, "val_converged": done}
                    )  # fmt: skip
                for init in range(c["n_init"]) if kind in DEEP else [0]:
                    model = models.fit(kind, params, X[train], y[train], init, max_iter)
                    on_train = models.metrics(y[train], model.predict(X[train]))
                    on_test = models.metrics(y[test], model.predict(X[test]))
                    scores.append(
                        {**key, "model": kind, "init": init,
                         "params": json.dumps(params),
                         "val_rmse": info["inner_rmse"],
                         "val_mape": info["inner_mape"],
                         **prefixed("train", on_train), **prefixed("test", on_test),
                         "converged": models.converged(model, max_iter),
                         "n_train": len(train), "n_test": len(test)}
                    )  # fmt: skip
                if kind == "mlp_deep":
                    # Каждая архитектура со своим лучшим по проверке α.
                    for p, rmse in architectures(candidates, results):
                        for init in range(c["n_init"]):
                            model = models.fit(
                                kind, p, X[train], y[train], init, max_iter
                            )
                            on_test = models.metrics(y[test], model.predict(X[test]))
                            arch_rows.append(
                                {**key, "layers": json.dumps(p["layers"]),
                                 "activation": p["activation"], "alpha": p["alpha"],
                                 "init": init, "val_rmse": rmse,
                                 **prefixed("test", on_test)}
                            )  # fmt: skip
                print(f"  сравнение: {split}, отложенная {seed}, {kind}", flush=True)
            pd.DataFrame(scores).to_csv(out / "compare_scores.csv", index=False)
            pd.DataFrame(candidate_rows).to_csv(
                out / "compare_candidates.csv", index=False
            )
            pd.DataFrame(arch_rows).to_csv(out / "compare_arch.csv", index=False)
