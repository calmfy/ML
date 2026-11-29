"""Вложенная кросс-валидация: Ridge и MLP на четырёх наборах признаков."""

import numpy as np
import pandas as pd

from concrete_strength import data, models


def run(d, cfg, out):
    y = d.table.strength.to_numpy()
    rows = np.arange(len(y))
    max_iter = cfg["mlp"]["max_iter"]
    scores, predictions = [], []
    for split in cfg["split_types"]:
        for repeat in cfg["repeats"]:
            outer = data.folds(d, rows, split, cfg["n_outer"], repeat)
            for fold, (train, test) in enumerate(outer):
                key = {"split": split, "repeat": repeat, "fold": fold}
                base = np.full(len(test), y[train].mean())
                scores.append(
                    {**key, "features": "-", "model": "mean",
                     **models.metrics(y[test], base)}
                )  # fmt: skip
                for name in cfg["feature_sets"]:
                    X = models.features(d.table, name)
                    for kind in models.KINDS:
                        params, info = models.select(
                            d, train, name, kind, split, 100 + repeat, cfg
                        )
                        model = models.fit(
                            kind, params, X[train], y[train], max_iter=max_iter
                        )
                        pred = model.predict(X[test])
                        train_score = models.metrics(y[train], model.predict(X[train]))
                        scores.append(
                            {
                                **key,
                                "features": name,
                                "model": kind,
                                **models.metrics(y[test], pred),
                                "train_rmse": train_score["rmse"],
                                "alpha": params["alpha"],
                                "width": params.get("width"),
                                **info,
                                "converged": models.converged(model, max_iter),
                            }
                        )
                        predictions.append(
                            pd.DataFrame(
                                {**key, "features": name, "model": kind,
                                 "row": test, "pred": pred}
                            )
                        )  # fmt: skip
                print(f"  {split}, повтор {repeat}, блок {fold}", flush=True)
                pd.DataFrame(scores).to_csv(out / "cv_scores.csv", index=False)
    pd.concat(predictions).to_csv(out / "cv_predictions.csv", index=False)
