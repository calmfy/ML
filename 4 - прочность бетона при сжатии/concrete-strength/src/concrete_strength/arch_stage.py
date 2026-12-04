"""Post hoc: подбор архитектуры сети во вложенной проверке на новых составах.

Те же внешние блоки и те же внутренние разбиения, что в основной проверке (cv_stage),
схема «новые составы», физические входы. В каждом внешнем блоке сетка архитектур
(раздел [deep] конфигурации) оценивается внутренними блоками обучающей части; тест
не участвует в выборе. Для каждой пары (слои, активация) берётся её лучшее по
внутренней проверке α. Дополнительно выбор ограничен подмножествами сетки (один слой,
несколько слоёв, только tanh, только ReLU), чтобы отделить влияние глубины и
активации. Базовая линия — одно-слойный tanh MLP основной проверки (его параметры
взяты из cv_scores.csv).

Этап можно прерывать: готовые блоки не пересчитываются. Мягкий лимит времени одного
запуска (секунды) задаётся переменной окружения CONCRETE_MAX_SECONDS.
"""

import json
import os
import time

import numpy as np
import pandas as pd

from concrete_strength import data, models
from concrete_strength.compare_stage import architectures

SUBSETS = {
    "all": lambda p: True,
    "one_layer": lambda p: len(p["layers"]) == 1,
    "multi_layer": lambda p: len(p["layers"]) >= 2,
    "tanh": lambda p: p["activation"] == "tanh",
    "relu": lambda p: p["activation"] == "relu",
}
FILE = "arch_cv_scores.csv"


def subset_best(candidates, results, keep):
    """Лучший по внутренней проверке кандидат среди удовлетворяющих keep."""
    index = [i for i, p in enumerate(candidates) if keep(p)]
    best = min(index, key=lambda i: results[i][0])
    return candidates[best], results[best][0]


def run(d, cfg, out):
    start = time.monotonic()
    limit = float(os.environ.get("CONCRETE_MAX_SECONDS", "inf"))
    c = cfg["arch"]
    split, name = c["split"], c["features"]
    y = d.table.strength.to_numpy()
    X = models.features(d.table, name)
    rows = np.arange(len(y))
    max_iter = cfg["mlp"]["max_iter"]
    cv = pd.read_csv(out / "cv_scores.csv")
    cv = cv[(cv.split == split) & (cv.features == name) & (cv.model == "mlp")]
    path = out / FILE
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(zip(done.repeat, done.fold, strict=True)) if len(done) else set()
    table = [done] if len(done) else []
    last = 0.0
    for repeat in cfg["repeats"]:
        outer = data.folds(d, rows, split, cfg["n_outer"], repeat)
        for fold, (train, test) in enumerate(outer):
            if (repeat, fold) in finished:
                continue
            if time.monotonic() - start + last > limit:
                print("  лимит времени: этап можно продолжить повторным запуском")
                return
            began = time.monotonic()
            candidates, results = models.select_all(
                d, train, name, "mlp_deep", split, 100 + repeat, cfg
            )
            chosen = []  # (группа, имя, параметры, внутренняя RMSE)
            for p, rmse in architectures(candidates, results):
                label = f"{'-'.join(map(str, p['layers']))}|{p['activation']}"
                chosen.append(("architecture", label, p, rmse))
            for subset, keep in SUBSETS.items():
                p, rmse = subset_best(candidates, results, keep)
                chosen.append(("selected", subset, p, rmse))
            base = cv[(cv.repeat == repeat) & (cv.fold == fold)].iloc[0]
            chosen.append(
                (
                    "baseline",
                    "mlp_tanh_1",
                    {"kind": "mlp", "width": int(base.width), "alpha": base.alpha,
                     "layers": [int(base.width)], "activation": "tanh"},
                    float(base.inner_rmse),
                )
            )  # fmt: skip
            cache, block = {}, []
            for group, label, p, inner in chosen:
                kind = p.get("kind", "mlp_deep")
                for init in range(c["n_init"]):
                    key = (json.dumps(p, sort_keys=True), init)
                    if key not in cache:
                        model = models.fit(kind, p, X[train], y[train], init, max_iter)
                        cache[key] = (
                            models.metrics(y[test], model.predict(X[test])),
                            models.metrics(y[train], model.predict(X[train]))["rmse"],
                            models.converged(model, max_iter),
                        )
                    on_test, train_rmse, ok = cache[key]
                    block.append(
                        {"repeat": repeat, "fold": fold, "group": group, "name": label,
                         "layers": json.dumps(p["layers"]),
                         "activation": p["activation"], "alpha": p["alpha"],
                         "init": init, "inner_rmse": inner, **on_test,
                         "train_rmse": train_rmse, "converged": ok}
                    )  # fmt: skip
            table.append(pd.DataFrame(block))
            pd.concat(table).to_csv(path, index=False)
            last = time.monotonic() - began
            print(
                f"  архитектуры, повтор {repeat}, блок {fold}: {last:.0f} с", flush=True
            )
