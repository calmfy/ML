"""Сборка отчёта: python -m concrete_strength.assemble"""

import json
import re
import tomllib

import numpy as np
import pandas as pd

from concrete_strength import data, models, trend_stage
from concrete_strength.run import ROOT

RES, REPORT = ROOT / "results", ROOT / "report"
FEATURES = {
    "raw": "исходные",
    "log_age": "ln(возраст)",
    "wb": "+ В/Вяж",
    "physical": "ln(возраст) + В/Вяж",
}
MODELS = {"ridge": "Ridge", "mlp": "MLP"}
COMPARED = {
    "mean": "среднее",
    "ridge": "Ridge",
    "tree": "дерево решений",
    "forest": "случайный лес",
    "boost": "градиентный бустинг",
    "mlp": "MLP, один слой",
    "mlp_deep": "MLP, подбор архитектуры",
}
SPLITS = {"record": "стратификация по возрасту", "mix": "новые составы"}
LAYER_NAMES = {1: "один слой", 2: "два слоя", 3: "три слоя"}
INGREDIENT_NAMES = {
    "cement": "цемент", "slag": "шлак", "ash": "зола", "water": "вода",
    "sp": "СП", "coarse": "крупный", "fine": "мелкий",
}  # fmt: skip
MIN_GROUP = 10
AGE_GROUPS = ["≤ 3", "7", "14", "28", "56", "90–100", "≥ 120"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def data_facts(d) -> dict[str, str]:
    t = d.table
    means = t.groupby([d.exact_mix, t.age]).strength.mean()
    steps = means.groupby(level=0).diff().dropna()
    ages = t.groupby(d.exact_mix).age.nunique()
    return {
        "data_sha256": data.SHA256,
        "n_exact": str(d.exact_mix.max() + 1),
        "n_mix": str(d.mix.max() + 1),
        "n_record": str(d.record.max() + 1),
        "n_single": str((ages == 1).sum()),
        "n_full_dup": str(t.duplicated().sum()),
        "obs_steps": str(len(steps)),
        "obs_bad": str((steps < 0).sum()),
        "obs_bad_tol": str((steps < -0.5).sum()),
    }


def config() -> dict:
    return tomllib.loads((ROOT / "configs" / "main.toml").read_text(encoding="utf-8"))


def fold_mape(d) -> pd.Series:
    """Средняя по блокам MAPE, %: из сохранённых прогнозов основной проверки.

    Индекс — (split, features, model); прогноз средним пересчитывается по тем же
    блокам.
    """
    y = d.table.strength.to_numpy()
    p = read("cv_predictions")
    p = p.assign(ape=100 * np.abs(y[p.row] - p.pred) / y[p.row])
    keys = ["split", "repeat", "fold", "features", "model"]
    value = p.groupby(keys).ape.mean().groupby(["split", "features", "model"]).mean()
    cfg = config()
    rows = np.arange(len(y))
    base = {
        split: np.mean(
            [
                100 * np.mean(np.abs(y[test] - y[train].mean()) / y[test])
                for repeat in cfg["repeats"]
                for train, test in data.folds(d, rows, split, cfg["n_outer"], repeat)
            ]
        )
        for split in SPLITS
    }
    for split, number in base.items():
        value[(split, "-", "mean")] = number
    return value


def selection(c: pd.DataFrame) -> dict[str, str]:
    """Выбор набора входов и модели по внутренней проверке, а не по тесту."""
    out = {}
    models_only = c[c.model != "mean"]
    for split in SPLITS:
        picked, oracle, same, names = [], [], 0, []
        folds = models_only[models_only.split == split].groupby(["repeat", "fold"])
        for _, f in folds:
            pick, best = f.loc[f.inner_rmse.idxmin()], f.loc[f.rmse.idxmin()]
            picked.append(pick.rmse)
            oracle.append(best.rmse)
            same += int(pick.name == best.name)
            names.append(f"{MODELS[pick.model]}, {FEATURES[pick.features]}")
        top = pd.Series(names).value_counts()
        out[f"sel_{split}_rmse"] = f"{np.mean(picked):.2f}"
        out[f"sel_{split}_oracle"] = f"{np.mean(oracle):.2f}"
        out[f"sel_{split}_same"] = f"{same} из {len(picked)}"
        out[f"sel_{split}_top"] = f"{top.index[0]} ({top.iloc[0]} из {len(picked)})"
    return out


def cross_validation(d) -> dict[str, str]:
    c = read("cv_scores")
    mean = c.groupby(["split", "features", "model"])[["rmse", "mae", "r2"]].mean()
    mape = fold_mape(d)
    rows = []
    for key, name in FEATURES.items():
        for model, label in MODELS.items():
            a, b = mean.loc[("record", key, model)], mean.loc[("mix", key, model)]
            rows.append(
                [name, label, f"{a.rmse:.2f}", f"{a.mae:.2f}",
                 f"{mape[('record', key, model)]:.1f}", f"{a.r2:.3f}",
                 f"{b.rmse:.2f}", f"{mape[('mix', key, model)]:.1f}", f"{b.r2:.3f}"]
            )  # fmt: skip
    base = mean.loc[("record", "-", "mean")]
    other = mean.loc[("mix", "-", "mean")]
    rows.append(
        ["—", "среднее", f"{base.rmse:.2f}", f"{base.mae:.2f}",
         f"{mape[('record', '-', 'mean')]:.1f}", f"{base.r2:.3f}",
         f"{other.rmse:.2f}", f"{mape[('mix', '-', 'mean')]:.1f}", f"{other.r2:.3f}"]
    )  # fmt: skip
    folds = c.pivot_table(
        index=["split", "repeat", "fold"], columns=["features", "model"], values="rmse"
    )
    main = folds.loc["record"]
    diff = main["physical", "ridge"] - main["physical", "mlp"]
    reduction = {
        m: 100 * (1 - main["physical", m].mean() / main["raw", m].mean())
        for m in MODELS
    }
    gap = (
        mean.loc[("mix", "physical", "mlp")].rmse
        - mean.loc[("record", "physical", "mlp")].rmse
    )
    mlp = c[c.model == "mlp"]
    record, new = mlp[mlp.split == "record"], mlp[mlp.split == "mix"]
    return {
        "table_cv": table(
            ["входы", "модель", "RMSE", "MAE", "MAPE, %", "R²", "RMSE, новые составы",
             "MAPE, новые составы, %", "R², новые составы"],
            rows,
        ),  # fmt: skip
        "diff_mean": f"{diff.mean():.2f}",
        "diff_min": f"{diff.min():.2f}",
        "diff_max": f"{diff.max():.2f}",
        "gain_ridge_pct": f"{reduction['ridge']:.1f}",
        "gain_mlp_pct": f"{reduction['mlp']:.1f}",
        "new_mix_gap": f"{gap:.2f}",
        "edge_width": str((record.width == record.width.max()).sum()),
        "edge_alpha": str((new.alpha == 3.0).sum()),
        "edge_total": str(len(record)),
        **selection(c),
    }  # fmt: skip


def l2_rows(frame: pd.DataFrame, first) -> list[list[str]]:
    return [
        [
            *first(r),
            f"{r.train_rmse:.2f}",
            f"{r.valid_rmse:.2f}",
            percent(r.share_violating),
            percent(r.share_water_rise),
            percent(r.converged_share),
        ]
        for r in frame.itertuples()
    ]


def regularisation() -> dict[str, str]:
    path, wide, ridge = read("l2_path"), read("wide"), read("l2_ridge")
    head = ["RMSE обуч.", "RMSE проверка", "спад по возрасту", "рост с водой",
            "сошлось"]  # fmt: skip
    best = ridge.loc[ridge.valid_rmse.idxmin()]
    return {
        "table_l2": table(
            ["α", *head],
            l2_rows(path[path.width == 32], lambda r: [f"{r.alpha:g}"]),
        ),
        "table_wide": table(
            ["нейронов", "α", *head],
            l2_rows(wide, lambda r: [r.width, f"{r.alpha:g}"]),
        ),
        "ridge_best": f"{best.valid_rmse:.3f}",
        "ridge_alpha": f"{best.alpha:.2g}",
        "ridge_weak": f"{ridge.valid_rmse.iloc[0]:.3f}",
    }


def included_rmse(d, features: str, model: str, cut: float) -> float:
    """RMSE на строках старше cut, когда эти возрасты участвовали в обучении."""
    p = read("cv_predictions")
    p = p[(p.split == "record") & (p.features == features) & (p.model == model)]
    p = p[d.table.age.to_numpy()[p.row] > cut]
    y = d.table.strength.to_numpy()
    return float(
        np.mean(
            [
                models.metrics(y[g.row], g.pred.to_numpy())["rmse"]
                for _, g in p.groupby("repeat")
            ]
        )
    )


def late_values(features: str, model: str, cut: int) -> tuple[pd.Series, float]:
    s = read("late_scores")
    s = s[(s.train_max == cut) & (s.features == features) & (s.model == model)]
    return s[s.variant == "model"].rmse, float(s[s.variant == "clamp"].rmse.median())


def late(d) -> dict[str, str]:
    rows = []
    for key, name in FEATURES.items():
        for model, label in MODELS.items():
            excluded, clamp = late_values(key, model, 100)
            text = f"{excluded.median():.2f}"
            if model == "mlp":
                text += f" ({excluded.min():.1f}–{excluded.max():.1f})"
            rows.append(
                [name, label, f"{included_rmse(d, key, model, 100):.2f}", text,
                 f"{clamp:.2f}"]
            )  # fmt: skip
    cuts = []
    for cut in (100, 56, 28):
        for model, label in MODELS.items():
            excluded, clamp = late_values("physical", model, cut)
            cuts.append(
                [f"> {cut}", int((d.table.age > cut).sum()), label,
                 f"{included_rmse(d, 'physical', model, cut):.2f}",
                 f"{excluded.median():.2f}", f"{clamp:.2f}"]
            )  # fmt: skip
    mlp = late_values("physical", "mlp", 100)[0]
    return {
        "late_rows": str((d.table.age > 100).sum()),
        "table_late": table(
            [
                "входы",
                "модель",
                "возрасты в обучении",
                "возрасты исключены",
                "возраст ограничен",
            ],
            rows,
        ),  # fmt: skip
        "table_late_cuts": table(
            [
                "проверка, сут",
                "строк",
                "модель",
                "в обучении",
                "исключены",
                "возраст ограничен",
            ],
            cuts,
        ),  # fmt: skip
        "late_ratio": f"{mlp.mean() / included_rmse(d, 'physical', 'mlp', 100):.2f}",
    }


def trends(d) -> dict[str, str]:
    t = read("trend_summary")
    rows = []
    for key, name in FEATURES.items():
        for model, label in MODELS.items():
            g = t[(t.features == key) & (t.model == model)]

            def cell(column, g=g, model=model):
                text = percent(g[column].median())
                if model == "mlp":
                    low, high = g[column].min(), g[column].max()
                    text += f" ({100 * low:.0f}–{100 * high:.0f})"
                return text

            rows.append(
                [name, label, cell("share_violating"),
                 cell("share_violating_observed"), cell("share_water_rise"),
                 cell("share_below_0")]
            )  # fmt: skip
    med = t.groupby(["features", "model"]).median(numeric_only=True)
    phys = t[(t.features == "physical") & (t.model == "mlp")]
    water = med.xs("mlp", level="model").share_water_rise
    gain = trend_stage.observed_gain(d, 28, 180)
    mlp, ridge = med.loc[("physical", "mlp")], med.loc[("physical", "ridge")]
    return {
        "table_trend": table(
            [
                "входы",
                "модель",
                "спад по возрасту",
                "спад внутри измеренных возрастов",
                "рост с водой",
                "прогноз < 0",
            ],
            rows,
        ),  # fmt: skip
        "phys_share": f"{100 * mlp.share_violating:.1f} %",
        "phys_max_drop": f"{phys.max_drop.max():.1f}",
        "phys_observed": f"{100 * mlp.share_violating_observed:.1f} %",
        "neg_mlp": percent(mlp.share_below_0),
        "neg_ridge": percent(ridge.share_below_0),
        "neg_age": f"{t[t.features == 'physical'].last_negative_age.max():.1f}",
        "neg_min": f"{-t[t.features == 'physical'].min_prediction.min():.0f}",
        "gain_mixes": str(len(gain)),
        "gain_observed": f"{gain.median():.1f}",
        "gain_mlp": f"{mlp.median_gain_28_180_seen:.1f}",
        "gain_ridge": f"{ridge.median_gain_28_180_seen:.1f}",
        "water_best": percent(water.min()),
        "water_worst": percent(water.max()),
        "water_slope": f"{mlp.median_change_per_10kg:+.1f}",
    }


def residuals(d) -> dict[str, str]:
    p = read("cv_predictions")
    p = p[(p.split == "record") & (p.features == "physical")]
    y, age = d.table.strength.to_numpy(), d.table.age.to_numpy()
    p = p.assign(error=y[p.row] - p.pred, group=data.age_bins(age[p.row]))
    rows = []
    for number, name in enumerate(AGE_GROUPS):
        cells = [name, int((data.age_bins(age) == number).sum())]
        for model in MODELS:
            error = p[(p.model == model) & (p.group == number)].error
            cells += [f"{error.mean():+.2f}", f"{np.sqrt(np.mean(error**2)):.2f}"]
        rows.append(cells)
    return {
        "table_residuals": table(
            [
                "возраст, сут",
                "строк",
                "Ridge: средний остаток",
                "Ridge: RMSE",
                "MLP: средний остаток",
                "MLP: RMSE",
            ],
            rows,
        )  # fmt: skip
    }


def shape_name(layers: list[int]) -> str:
    if len(layers) == 1:
        return "—"
    if len(set(layers)) == 1:
        return "ровная"
    return "сужающаяся" if layers[0] > layers[-1] else "расширяющаяся"


def per_holdout(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Медиана по инициализациям внутри каждой отложенной части."""
    return frame.groupby(["split", "holdout", "model"])[columns].median()


def compare() -> dict[str, str]:
    s = read("compare_scores")
    columns = [
        "val_rmse",
        "train_rmse",
        "test_rmse",
        "test_mae",
        "test_mape",
        "test_r2",
    ]
    per = per_holdout(s, columns)
    out = {}
    for split in SPLITS:
        mean = per.loc[split].groupby("model").mean()
        rows = []
        for model, label in COMPARED.items():
            r = mean.loc[model]
            if model == "mean":
                rows.append([label, "—", "—", f"{r.test_rmse:.2f}", f"{r.test_mae:.2f}",
                             f"{r.test_mape:.1f}", f"{r.test_r2:.3f}"])  # fmt: skip
            else:
                rows.append([label, f"{r.val_rmse:.2f}", f"{r.train_rmse:.2f}",
                             f"{r.test_rmse:.2f}", f"{r.test_mae:.2f}",
                             f"{r.test_mape:.1f}", f"{r.test_r2:.3f}"])  # fmt: skip
        for model in ("ridge", "forest", "boost", "mlp", "mlp_deep"):
            out[f"{model}_rmse_{split}"] = f"{mean.loc[model].test_rmse:.2f}"
            out[f"{model}_mape_{split}"] = f"{mean.loc[model].test_mape:.1f}"
        out[f"table_compare_{split}"] = table(
            ["модель", "RMSE проверка", "RMSE обучение", "RMSE тест", "MAE тест",
             "MAPE тест, %", "R² тест"],
            rows,
        )  # fmt: skip
    # выбор по проверке и лучшая по тесту в каждой отложенной части
    rows, same, picked, best = [], 0, [], []
    fitted = per[per.index.get_level_values("model") != "mean"]
    for (split, holdout), g in fitted.groupby(level=["split", "holdout"]):
        by_valid, by_test = g.val_rmse.idxmin()[2], g.test_rmse.idxmin()[2]
        a, b = g.loc[(split, holdout, by_valid)], g.loc[(split, holdout, by_test)]
        same += int(by_valid == by_test)
        picked.append(a.test_rmse)
        best.append(b.test_rmse)
        rows.append(
            [SPLITS[split], holdout, COMPARED[by_valid], f"{a.val_rmse:.2f}",
             f"{a.test_rmse:.2f}", COMPARED[by_test], f"{b.test_rmse:.2f}"]
        )  # fmt: skip
    out["table_pick"] = table(
        ["проверка", "отложенная часть", "выбрана по проверке", "RMSE проверка",
         "RMSE тест", "лучшая по тесту", "RMSE тест"],
        rows,
    )  # fmt: skip
    gap = (fitted.val_rmse - fitted.test_rmse).abs().xs("boost", level="model")
    out["boost_gap_max"] = f"{gap.max():.1f}"
    out["pick_same"] = f"{same} из {len(rows)}"
    out["pick_rmse"] = f"{np.mean(picked):.2f}"
    out["pick_oracle"] = f"{np.mean(best):.2f}"
    out["n_holdout"] = str(len(read("compare_scores").holdout.unique()))
    out["n_test_rows"] = str(int(s.n_test.iloc[0]))
    # доля сошедшихся запусков MLP при выбранных параметрах
    done = s[s.model.isin(["mlp", "mlp_deep"])].converged.astype(bool).mean()
    out["compare_converged"] = percent(done)
    return out


def architectures() -> dict[str, str]:
    a = read("compare_arch")
    a = a.assign(depth=a.layers.map(lambda text: len(json.loads(text))))
    valid = a.groupby(["split", "holdout", "layers", "activation"]).val_rmse.first()
    test = a.groupby(["split", "holdout", "layers", "activation"]).test_rmse.median()
    valid = valid.groupby(["split", "layers", "activation"]).mean()
    test = test.groupby(["split", "layers", "activation"]).mean()
    cols = {}
    for split in SPLITS:
        cols[split] = pd.DataFrame({"val": valid.loc[split], "test": test.loc[split]})
    both = cols["record"].add_suffix("_record").join(cols["mix"].add_suffix("_mix"))
    both = both.sort_values("val_mix")
    rows = []
    for (layers, activation), r in both.iterrows():
        sizes = json.loads(layers)
        rows.append(
            ["-".join(map(str, sizes)), LAYER_NAMES[len(sizes)], shape_name(sizes),
             activation, f"{r.val_record:.2f}", f"{r.test_record:.2f}",
             f"{r.val_mix:.2f}", f"{r.test_mix:.2f}"]
        )  # fmt: skip
    flat = both.reset_index()
    flat["depth"] = flat.layers.map(lambda text: len(json.loads(text)))
    out = {
        "table_arch": table(
            [
                "слои",
                "число слоёв",
                "форма",
                "активация",
                "проверка, стратиф.",
                "тест, стратиф.",
                "проверка, новые составы",
                "тест, новые составы",
            ],
            rows,
        )  # fmt: skip
    }
    for split in SPLITS:
        column = f"test_{split}"
        by = flat.groupby("activation")[column].mean()
        out[f"arch_tanh_{split}"] = f"{by['tanh']:.2f}"
        out[f"arch_relu_{split}"] = f"{by['relu']:.2f}"
        wins = flat.pivot(index="layers", columns="activation", values=column)
        out[f"arch_relu_wins_{split}"] = (
            f"{int((wins.relu < wins.tanh).sum())} из {len(wins)}"
        )
        depth = flat.groupby("depth")[column].mean()
        for number in (1, 2, 3):
            out[f"arch_depth{number}_{split}"] = f"{depth[number]:.2f}"
        out[f"arch_best_{split}"] = f"{flat[column].min():.2f}"
        out[f"arch_worst_{split}"] = f"{flat[column].max():.2f}"
    return out


SELECTED = {
    "all": "вся сетка (36 вариантов)",
    "one_layer": "только один слой",
    "multi_layer": "только два и три слоя",
    "tanh": "только tanh",
    "relu": "только ReLU",
}


def nested_architectures() -> dict[str, str]:
    """Подбор архитектуры во вложенной проверке на новых составах (post hoc)."""
    a = read("arch_cv_scores")
    blocks = a.groupby(["group", "name", "repeat", "fold"], as_index=False).agg(
        rmse=("rmse", "mean"),
        mape=("mape", "mean"),
        inner=("inner_rmse", "first"),
    )
    n_blocks = blocks[["repeat", "fold"]].drop_duplicates().shape[0]
    cv = read("cv_scores")
    cv = cv[(cv.split == "mix") & (cv.features == "physical")]
    ridge = cv[cv.model == "ridge"].set_index(["repeat", "fold"])
    index = ["repeat", "fold"]
    base = blocks[blocks.name == "mlp_tanh_1"].set_index(index)
    rows = [
        ["Ridge", f"{ridge.rmse.mean():.2f}", ridge_mape(), "—", "—"],
        ["MLP, один слой, tanh (основная проверка, 3 инициализации)",
         f"{base.rmse.mean():.2f}", f"{base.mape.mean():.1f}", "—", "—"],
    ]  # fmt: skip
    out = {}
    for key, label in SELECTED.items():
        sel = blocks[(blocks.group == "selected") & (blocks.name == key)].set_index(
            index
        )
        diff = sel.rmse - base.rmse
        rows.append(
            [f"подбор: {label}", f"{sel.rmse.mean():.2f}", f"{sel.mape.mean():.1f}",
             f"{diff.mean():+.2f} (σ {diff.std():.2f})",
             f"{int((diff < 0).sum())} из {n_blocks}"]
        )  # fmt: skip
        out[f"nest_{key}"] = f"{sel.rmse.mean():.2f}"
        out[f"nest_diff_{key}"] = f"{diff.mean():+.2f}"
        out[f"nest_wins_{key}"] = f"{int((diff < 0).sum())} из {n_blocks}"
        out[f"nest_sd_{key}"] = f"{diff.std():.2f}"
    out["table_nested_selected"] = table(
        [
            "вариант",
            "RMSE, МПа",
            "MAPE, %",
            "разность с базовой MLP: среднее (σ между блоками)",
            "блоков лучше базовой",
        ],
        rows,
    )  # fmt: skip
    out["nest_ridge"] = f"{ridge.rmse.mean():.2f}"
    out["nest_base"] = f"{base.rmse.mean():.2f}"
    out["nest_base_sd"] = f"{base.rmse.std():.2f}"
    out["nest_blocks"] = str(n_blocks)
    ridge_all = blocks[(blocks.group == "selected") & (blocks.name == "all")]
    ridge_all = ridge_all.set_index(index).rmse
    out["nest_ridge_wins"] = f"{int((ridge_all < ridge.rmse).sum())} из {n_blocks}"
    arch = blocks[blocks.group == "architecture"]
    summary = arch.groupby("name").agg(
        inner=("inner", "mean"), test=("rmse", "mean"), sd=("rmse", "std")
    )
    chosen = (
        a[(a.group == "selected") & (a.name == "all") & (a.init == 0)]
        .assign(
            label=lambda f: (
                f.layers.map(lambda t: "-".join(map(str, json.loads(t))))
                + "|"
                + f.activation
            )
        )
        .label.value_counts()
    )
    rows = []
    for name, r in summary.sort_values("inner").iterrows():
        layers, activation = name.split("|")
        sizes = [int(x) for x in layers.split("-")]
        rows.append(
            [
                "-".join(map(str, sizes)),
                LAYER_NAMES[len(sizes)],
                shape_name(sizes),
                activation,
                f"{r.inner:.2f}",
                f"{r.test:.2f}",
                f"{r.sd:.2f}",
                int(chosen.get(name, 0)),
            ]
        )  # fmt: skip
    out["table_nested_arch"] = table(
        ["слои", "число слоёв", "форма", "активация", "проверка, МПа",
         "тест, МПа", "σ теста между блоками", "выбрана в блоках"],
        rows,
    )  # fmt: skip
    names = summary.index.to_series()
    activation = names.str.split("|").str[1]
    depth = names.str.split("|").str[0].str.count("-") + 1
    out["nest_relu_mean"] = f"{summary.test[activation == 'relu'].mean():.2f}"
    out["nest_tanh_mean"] = f"{summary.test[activation == 'tanh'].mean():.2f}"
    pair = (
        summary.test.groupby([names.str.split("|").str[0], activation])
        .first()
        .unstack()
    )
    out["nest_relu_wins"] = f"{int((pair.relu < pair.tanh).sum())} из {len(pair)}"
    for act in ("relu", "tanh"):
        for number in (1, 2, 3):
            mask = (activation == act) & (depth == number)
            out[f"nest_{act}_d{number}"] = f"{summary.test[mask].mean():.2f}"
    out["nest_best"] = f"{summary.test.min():.2f}"
    out["nest_best_n"] = str(int((summary.test < summary.test.min() + 0.05).sum()))
    out["nest_worst"] = f"{summary.test.max():.2f} ({summary.test.idxmax()})"
    for act, number in (("relu", 2), ("relu", 3)):
        part = summary.test[(activation == act) & (depth == number)]
        out[f"nest_range_{act}_d{number}"] = f"{part.max() - part.min():.2f}"
    out["nest_sd_range"] = f"{summary.sd.min():.2f}–{summary.sd.max():.2f}"
    rho = summary.inner.rank().corr(summary.test.rank())
    out["nest_rho"] = f"{rho:.2f}"
    best_inner = summary.inner.idxmin()
    out["nest_best_inner"] = best_inner.replace("|", ", ")
    out["nest_best_inner_test"] = f"{summary.test[best_inner]:.2f}"
    out["nest_n_chosen"] = str(len(chosen))
    sel_all = a[(a.group == "selected") & (a.name == "all") & (a.init == 0)]
    top = read_alpha_max()
    out["nest_alpha_edge"] = f"{int((sel_all.alpha == top).sum())} из {n_blocks}"
    out["nest_alpha_edge_value"] = f"{top:g}"
    out["nest_converged"] = percent(a.converged.mean())
    return out


def read_alpha_max() -> float:
    return max(config()["deep"]["alphas"])


def ridge_mape() -> str:
    """MAPE Ridge во вложенной проверке на новых составах (из cv_predictions)."""
    pred = read("cv_predictions")
    pred = pred[(pred.split == "mix") & (pred.features == "physical")]
    pred = pred[pred.model == "ridge"]
    y = data.load().table.strength.to_numpy()[pred.row.to_numpy()]
    error = np.abs(pred.pred.to_numpy() - y) / y
    frame = pred.assign(e=error).groupby(["repeat", "fold"]).e.mean()
    return f"{100 * frame.mean():.1f}"


def clusters(d) -> dict[str, str]:
    c = pd.read_csv(RES / "clusters.csv", index_col="mix")
    scan = read("cluster_scan")
    agree = read("cluster_agreement").set_index(["a", "b"]).ari
    chosen = scan[scan.chosen].set_index("method")
    noise = c.dbscan == -1
    y = d.table.strength.to_numpy()
    p = read("cv_predictions")
    p = p[(p.split == "mix") & (p.features == "physical")]
    mix_of = d.exact_mix[p.row.to_numpy()]
    p = p.assign(
        error=y[p.row] - p.pred,
        group=c.group.fillna("").reindex(mix_of).to_numpy(),
        noise=noise.reindex(mix_of).to_numpy(),
    )

    def rmse(frame, model):
        error = frame[frame.model == model].error
        return f"{np.sqrt(np.mean(error**2)):.2f}"

    ingredients = list(INGREDIENT_NAMES)
    groups = c[c.group != ""].groupby("group")
    sizes = groups.size().sort_values(ascending=False)
    big = sizes[sizes >= MIN_GROUP].index
    rows = []
    for name in big:
        g = c[c.group == name]
        part = p[p.group == name]
        rows.append(
            [name, len(g), *[f"{g[i].mean():.0f}" for i in ingredients[:4]],
             f"{g.sp.mean():.1f}", f"{g.mean_strength.mean():.1f}",
             rmse(part, "ridge"), rmse(part, "mlp")]
        )  # fmt: skip
    rest = c[(c.group != "") & ~c.group.isin(big)]
    part = p[(p.group != "") & ~p.group.isin(big)]
    rows.append(
        ["малые группы", len(rest), *[f"{rest[i].mean():.0f}" for i in ingredients[:4]],
         f"{rest.sp.mean():.1f}", f"{rest.mean_strength.mean():.1f}",
         rmse(part, "ridge"), rmse(part, "mlp")]
    )  # fmt: skip
    shown = c[noise]
    part = p[p.noise]
    rows.append(
        ["шум DBSCAN", len(shown), *[f"{shown[i].mean():.0f}" for i in ingredients[:4]],
         f"{shown.sp.mean():.1f}", f"{shown.mean_strength.mean():.1f}",
         rmse(part, "ridge"), rmse(part, "mlp")]
    )  # fmt: skip
    compare_rows = []
    others = c[~noise]
    z = (shown[ingredients].mean() - others[ingredients].mean()) / c[ingredients].std()
    for i in ingredients:
        compare_rows.append(
            [INGREDIENT_NAMES[i], f"{shown[i].mean():.1f}", f"{others[i].mean():.1f}",
             f"{z[i]:+.2f}"]
        )  # fmt: skip
    top = z.abs().sort_values(ascending=False).index[:2]
    in_big = c.group.isin(big).sum()
    return {
        "table_clusters": table(
            [
                "группа (KMeans-Ward-DBSCAN)",
                "составов",
                "цемент",
                "шлак",
                "зола",
                "вода",
                "СП",
                "прочность, МПа",
                "RMSE Ridge",
                "RMSE MLP",
            ],
            rows,
        ),  # fmt: skip
        "table_noise": table(
            ["ингредиент, кг/м³", "шум", "остальные", "разность в σ"], compare_rows
        ),
        "cluster_n": str(len(c)),
        "cluster_k": str(int(chosen.loc["kmeans", "n_clusters"])),
        "cluster_eps": f"{chosen.loc['dbscan', 'param']:.1f}",
        "cluster_db_n": str(int(chosen.loc["dbscan", "n_clusters"])),
        "cluster_sil_km": f"{chosen.loc['kmeans', 'silhouette']:.2f}",
        "cluster_sil_ward": f"{chosen.loc['ward', 'silhouette']:.2f}",
        "cluster_sil_db": f"{chosen.loc['dbscan', 'silhouette']:.2f}",
        "noise_n": str(int(noise.sum())),
        "noise_share": percent(noise.mean()),
        "noise_top": ", ".join(INGREDIENT_NAMES[i] for i in top),
        "noise_rmse_mlp": rmse(p[p.noise], "mlp"),
        "noise_rmse_ridge": rmse(p[p.noise], "ridge"),
        "group_rmse_max_mlp": f"{max(float(r[-1]) for r in rows[:-2]):.1f}",
        "group_rmse_min_mlp": f"{min(float(r[-1]) for r in rows[:-2]):.1f}",
        "ari_km_ward": f"{agree[('kmeans', 'ward')]:.2f}",
        "ari_km_db": f"{agree[('kmeans', 'dbscan')]:.2f}",
        "ari_ward_db": f"{agree[('ward', 'dbscan')]:.2f}",
        "group_n": str(len(big)),
        "group_share": percent(in_big / len(c)),
        "group_largest": str(int(sizes.iloc[0])),
        "group_small": str(int((sizes < MIN_GROUP).sum())),
    }


def age_law(d) -> dict[str, str]:
    observed = read("age_observed").set_index("age")
    models_ = read("age_models")
    laws = read("age_laws")
    ages = [1.0, 3.0, 7.0, 14.0, 28.0, 56.0, 90.0, 180.0, 365.0]

    def implied(features, model, age):
        g = models_[(models_.features == features) & (models_.model == model)]
        return g[np.isclose(g.age, age)].groupby("init")["median"].first().median()

    rows = []
    for age in ages:
        if age == 28.0:
            seen = "1 (опорный)"
        elif age in observed.index:
            r = observed.loc[age]
            spread = f"{r.q25:.2f}–{r.q75:.2f}"
            seen = f"{r['median']:.2f} ({spread}), составов {int(r.n_mixes)}"
        else:
            seen = "—"
        rows.append(
            [f"{age:g}", seen, *[f"{implied(f, m, age):.2f}" for f, m in
             (("physical", "ridge"), ("physical", "mlp"), ("raw", "mlp"))]]
        )  # fmt: skip
    best = laws.loc[laws.groupby("mix").rmse.idxmin()].law.value_counts()
    summary = laws.groupby("law").rmse.agg(["median", "mean"])
    law_names = {"log": "S = a + b·ln t", "saturation": "S = S∞·t/(t + k)",
                 "power": "S = a·tᵇ"}  # fmt: skip
    law_rows = [
        [law_names[name], f"{summary.loc[name, 'median']:.2f}",
         f"{summary.loc[name, 'mean']:.2f}", int(best.get(name, 0))]
        for name in law_names
    ]  # fmt: skip
    means = d.table.groupby([d.exact_mix, d.table.age]).strength.mean().unstack()
    sat = laws[laws.law == "saturation"].set_index("mix")
    has_28 = sat.index.intersection(means.index[means[28].notna()])
    plateau = (sat.loc[has_28, "p1"] / means.loc[has_28, 28]).median()
    half = sat.loc[has_28, "p2"].median()
    t_obs = observed.loc[365.0, "median"] if 365.0 in observed.index else float("nan")
    return {
        "table_age": table(
            [
                "возраст, сут",
                "измерено: S(t)/S(28), медиана (квартили)",
                "Ridge, физические",
                "MLP, физические",
                "MLP, исходные",
            ],
            rows,
        ),  # fmt: skip
        "table_laws": table(
            [
                "формула",
                "медиана RMSE по составам, МПа",
                "среднее RMSE, МПа",
                "составов, где лучше всех",
            ],
            law_rows,
        ),  # fmt: skip
        "law_mixes": str(laws.mix.nunique()),
        "law_ages": str(int(laws.n_ages.min())),
        "law_plateau": f"{plateau:.2f}",
        "law_half": f"{half:.0f}",
        "age_obs_365": f"{t_obs:.2f}",
        "age_mlp_365": f"{implied('physical', 'mlp', 365.0):.2f}",
        "age_ridge_365": f"{implied('physical', 'ridge', 365.0):.2f}",
        "age_obs_7": f"{observed.loc[7.0, 'median']:.2f}",
        "age_mlp_7": f"{implied('physical', 'mlp', 7.0):.2f}",
    }


def values() -> dict[str, str]:
    d = data.load()
    return {
        **data_facts(d),
        **cross_validation(d),
        **regularisation(),
        **late(d),
        **trends(d),
        **residuals(d),
        **compare(),
        **architectures(),
        **nested_architectures(),
        **clusters(d),
        **age_law(d),
    }


def render(template: str, filled: dict[str, str]) -> str:
    missing = set(re.findall(r"\{\{(\w+)\}\}", template)) - set(filled)
    if missing:
        raise KeyError(f"нет значений для: {sorted(missing)}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: filled[m.group(1)], template)


def main() -> None:
    template = (REPORT / "template.md").read_text(encoding="utf-8")
    text = render(template, values())
    (REPORT / "REPORT.md").write_text(text, encoding="utf-8")
    print(f"Готово: {REPORT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
