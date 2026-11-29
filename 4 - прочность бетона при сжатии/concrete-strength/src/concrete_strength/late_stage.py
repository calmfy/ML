"""Поздние возрасты, исключённые из обучения."""

import numpy as np
import pandas as pd

from concrete_strength import models


def late_split(age: np.ndarray, train_max: float):
    return np.flatnonzero(age <= train_max), np.flatnonzero(age > train_max)


def run(d, cfg, out):
    y = d.table.strength.to_numpy()
    age = d.table.age.to_numpy()
    max_iter = cfg["mlp"]["max_iter"]
    scores, predictions = [], []
    for train_max in cfg["late"]["train_max"]:
        train, test = late_split(age, train_max)
        base = np.full(len(test), y[train].mean())
        scores.append(
            {"train_max": train_max, "features": "-", "model": "mean", "init": 0,
             "variant": "model", **models.metrics(y[test], base)}
        )  # fmt: skip
        clamped = d.table.assign(age=np.minimum(age, age[train].max()))
        for name in cfg["feature_sets"]:
            X = models.features(d.table, name)
            X_clamped = models.features(clamped, name)
            for kind in models.KINDS:
                params, _ = models.select(d, train, name, kind, "record", 200, cfg)
                inits = range(cfg["late"]["n_init"]) if kind == "mlp" else [0]
                for init in inits:
                    model = models.fit(kind, params, X[train], y[train], init, max_iter)
                    for variant, inputs in (("model", X), ("clamp", X_clamped)):
                        pred = model.predict(inputs[test])
                        key = {
                            "train_max": train_max,
                            "features": name,
                            "model": kind,
                            "init": init,
                            "variant": variant,
                        }
                        scores.append(
                            {
                                **key,
                                **models.metrics(y[test], pred),
                                "alpha": params["alpha"],
                                "width": params.get("width"),
                                "converged": models.converged(model, max_iter),
                                "n_train": len(train),
                                "n_test": len(test),
                            }
                        )
                        predictions.append(
                            pd.DataFrame({**key, "row": test, "pred": pred})
                        )
            print(f"  поздние возрасты, <= {train_max}: {name}", flush=True)
    pd.DataFrame(scores).to_csv(out / "late_scores.csv", index=False)
    pd.concat(predictions).to_csv(out / "late_predictions.csv", index=False)
