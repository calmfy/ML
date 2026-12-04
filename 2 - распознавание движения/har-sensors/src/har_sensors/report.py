"""Таблицы для отчёта (results/tables.md) — все числа берутся из JSON результатов."""

from pathlib import Path
from typing import Any

import numpy as np

from har_sensors.experiments import load_json
from har_sensors.models import ALL_MODELS, MODELS, VARIANTS
from har_sensors.plots import COARSE_LABEL, MODEL_LABEL, VARIANT_LABEL


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}"


def _ms(values: list[float], d: int = 1) -> str:
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return f"{_pct(float(np.mean(values)), d)} ± {_pct(std, d)}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main_table(main: dict[str, Any]) -> str:
    rows = []
    for model in MODELS:
        win = main["window_repeats"]
        sub = main["subject_repeats"]
        off = main["official"][model]
        rows.append(
            [
                MODEL_LABEL[model],
                "случайные окна",
                _ms([r[model]["test_accuracy"] for r in win]),
                _ms([r[model]["test_macro_f1"] for r in win]),
                _ms([r[model]["cv_accuracy"] for r in win]),
            ]
        )
        rows.append(
            [
                MODEL_LABEL[model],
                "по испытуемым (случайные 21/9)",
                _ms([r[model]["test_accuracy"] for r in sub]),
                _ms([r[model]["test_macro_f1"] for r in sub]),
                _ms([r[model]["cv_accuracy"] for r in sub]),
            ]
        )
        rows.append(
            [
                MODEL_LABEL[model],
                "по испытуемым (готовое 21/9)",
                _pct(off["test_accuracy"]),
                _pct(off["test_macro_f1"]),
                _pct(off["cv_accuracy"]),
            ]
        )
    base = _pct(main["official"]["baseline_majority_accuracy"])
    gap = []
    for model in MODELS:
        w = np.mean([r[model]["test_accuracy"] for r in main["window_repeats"]])
        s = np.mean([r[model]["test_accuracy"] for r in main["subject_repeats"]])
        werr, serr = 1 - w, 1 - s
        gap.append(
            f"- {MODEL_LABEL[model]}: разрыв {(w - s) * 100:.1f} п.п.; доля ошибок "
            f"при переходе к новым людям выросла в {serr / werr:.1f} раза "
            f"({werr * 100:.1f} % → {serr * 100:.1f} %)."
        )
    table = _table(
        [
            "Модель",
            "Разбиение",
            "Accuracy test, %",
            "Macro-F1 test, %",
            "Accuracy CV (при подборе), %",
        ],
        rows,
    )
    chosen = []
    for model in MODELS:
        key = "C" if model == "logreg" else "n_neighbors"
        for name, runs in (
            ("окна", main["window_repeats"]),
            ("испытуемые", main["subject_repeats"]),
        ):
            vals = sorted(r[model]["best_params"][key] for r in runs)
            chosen.append(f"- {MODEL_LABEL[model]}, {name}: {key} по повторам = {vals}")
        chosen.append(
            f"- {MODEL_LABEL[model]}, готовое разбиение: "
            f"{key} = {main['official'][model]['best_params'][key]}"
        )
    return (
        f"Базовый уровень (всегда самый частый класс): {base} %.\n\n{table}\n\n"
        + "\n".join(gap)
        + "\n\nВыбранные гиперпараметры:\n"
        + "\n".join(chosen)
    )


def class_tables(interp: dict[str, Any]) -> str:
    out = []
    for model in MODELS:
        rows = [
            [c["class"], _pct(c["precision"]), _pct(c["recall"]), _pct(c["f1"])]
            for c in interp["per_class"][model]
        ]
        out.append(
            f"**{MODEL_LABEL[model]}**\n\n"
            + _table(["Класс", "Precision, %", "Recall, %", "F1, %"], rows)
        )
        conf = "; ".join(
            f"{c['true']}→{c['pred']}: {_pct(c['rate'])} %" for c in interp["top_confusions"][model]
        )
        out.append(f"Крупнейшие ошибки (доля окон истинного класса): {conf}.")
    return "\n\n".join(out)


def subject_table(main: dict[str, Any]) -> str:
    acc = main["official"]["per_subject_accuracy"]
    rows = [
        [s, _pct(acc["logreg"][s]), _pct(acc["knn"][s])] for s in sorted(acc["logreg"], key=int)
    ]
    return _table(["Испытуемый", "Логрегрессия, %", "kNN, %"], rows)


def variants_table(variants: dict[str, Any]) -> str:
    rows = []
    for model in MODELS:
        for v in VARIANTS:
            vals = [r[v][model]["test_accuracy"] for r in variants["repeats"]]
            off = variants["official"][v][model]
            rows.append(
                [
                    MODEL_LABEL[model],
                    VARIANT_LABEL[v].replace("\n", " "),
                    str(off["n_features_used"]),
                    _pct(off["test_accuracy"]),
                    _ms(vals),
                    str(off["best_params"]),
                ]
            )
    return _table(
        [
            "Модель",
            "Признаки",
            "Размерность",
            "Готовое разбиение, %",
            f"Случайные по испытуемым (n={len(variants['repeats'])}), %",
            "Гиперпараметры (готовое)",
        ],
        rows,
    )


def correlation_text(interp: dict[str, Any]) -> str:
    c = interp["correlation"]
    f = c["frac_pairs_abs_r_over"]
    comp = c["n_components_for_variance"]
    return "\n".join(
        [
            f"- признаков: {c['n_features']}, пар: {c['n_pairs']}",
            *[f"- доля пар с |r| > {t}: {_pct(v, 2)} %" for t, v in f.items()],
            f"- пар с |r| > 0.999 (почти дубликаты): {c['n_pairs_abs_r_over_0.999']}",
            f"- числовой ранг стандартизованной матрицы: "
            f"{c['numerical_rank']} из {c['n_features']}",
            f"- главных компонент для 90 / 95 / 99 % дисперсии: "
            f"{comp['0.9']} / {comp['0.95']} / {comp['0.99']}",
            f"- кластеров связности при |r| >= 0.95: {c['n_clusters_abs_r_0.95']}; "
            f"крупнейший содержит {c['largest_cluster']} признаков",
        ]
    )


def importance_tables(interp: dict[str, Any]) -> str:
    sizes = interp["group_sizes"]
    out = []
    rows = []
    for g in COARSE_LABEL:
        row = [COARSE_LABEL[g].replace("\n", " "), str(sizes["coarse"][g])]
        for model in MODELS:
            p = interp["permutation"][model]["coarse"][g]
            row += [
                f"{p['drop_mean'] * 100:.1f} ± {p['drop_std'] * 100:.1f}",
                _pct(interp["single_group"][model]["coarse"][g]),
                _pct(interp["leave_group_out"][model][g]),
            ]
        rows.append(row)
    header = ["Группа", "Признаков"]
    for model in MODELS:
        label = MODEL_LABEL[model]
        header += [
            f"{label}: падение при перемешивании, п.п.",
            f"{label}: только группа, %",
            f"{label}: без группы, %",
        ]
    out.append(_table(header, rows))
    fam = interp["permutation"]["logreg"]["family"]
    rows = [
        [
            g,
            str(sizes["family"][g]),
            f"{fam[g]['drop_mean'] * 100:.1f}",
            _pct(interp["single_group"]["logreg"]["family"][g]),
        ]
        for g in sorted(fam, key=lambda x: -fam[x]["drop_mean"])
    ]
    out.append(
        "Семейства сигналов (логрегрессия):\n\n"
        + _table(
            [
                "Семейство",
                "Признаков",
                "Падение при перемешивании, п.п.",
                "Только семейство, %",
            ],
            rows,
        )
    )
    return "\n\n".join(out)


def sit_stand_table(interp: dict[str, Any]) -> str:
    s = interp["sit_vs_stand"]
    rows = [
        [f["name"], f["family"], f"{f['auc_train']:.3f}", f"{f['auc_test']:.3f}"]
        for f in s["top_features"]
    ]
    groups = [
        [
            COARSE_LABEL[g].replace("\n", " "),
            _pct(s["logreg_single_coarse"][g]),
            _pct(s["logreg_leave_out_coarse"][g]),
        ]
        for g in COARSE_LABEL
    ]
    return (
        f"Бинарная логрегрессия «сидение vs стояние» на всех признаках: "
        f"{_pct(s['logreg_full'])} % (окон в test: {s['n_windows_test']}).\n\n"
        + _table(["Признак", "Семейство", "AUC train", "AUC test"], rows)
        + "\n\n"
        + _table(["Группа", "Только группа, %", "Без группы, %"], groups)
    )


def stability_table(interp: dict[str, Any]) -> str:
    rows = [
        [
            k.split("|")[0],
            k.split("|")[1],
            str(v["n_features"]),
            f"{v['coef_corr']:.3f}",
            f"{v['sign_agreement']:.3f}",
            f"{_pct(v['test_accuracy_mean'])} ± {_pct(v['test_accuracy_std'])}",
        ]
        for k, v in interp["coef_stability"].items()
    ]
    return _table(
        [
            "Набор признаков",
            "C",
            "Признаков",
            "Корреляция коэффициентов",
            "Совпадение знаков",
            "Accuracy test, %",
        ],
        rows,
    )


def _gap(win: list[dict[str, Any]], sub: list[dict[str, Any]]) -> float:
    """Разрыв «случайные окна − новые люди» в п.п. по средним accuracy."""
    w = np.mean([r["test_accuracy"] for r in win])
    s = np.mean([r["test_accuracy"] for r in sub])
    return float((w - s) * 100)


def models_tables(main: dict[str, Any], interp: dict[str, Any], models: dict[str, Any]) -> str:
    n = min(len(models["window_repeats"]), len(main["window_repeats"]))

    def run(model: str, kind: str) -> list[dict[str, Any]]:
        src = main if model in MODELS else models
        return [r[model] for r in src[kind][:n]]

    rows = []
    for model in ALL_MODELS:
        off = (main if model in MODELS else models)["official"][model]
        win, sub = run(model, "window_repeats"), run(model, "subject_repeats")
        rows.append(
            [
                MODEL_LABEL[model],
                _pct(off["test_accuracy"]),
                _pct(off["test_macro_f1"]),
                _pct(off["cv_accuracy"]),
                _ms([r["test_accuracy"] for r in sub]),
                _ms([r["test_accuracy"] for r in win]),
                f"{_gap(win, sub):.1f}",
            ]
        )
    head = [
        "Модель",
        "Готовое 21/9: accuracy, %",
        "Готовое 21/9: macro-F1, %",
        "Готовое 21/9: CV при подборе, %",
        f"Случайные люди (n={n}), %",
        f"Случайные окна (n={n}), %",
        "Разрыв окна − люди, п.п.",
    ]
    out = [_table(head, rows)]
    key = {
        "logreg": ("C",),
        "knn": ("n_neighbors",),
        "tree": ("max_depth", "min_samples_leaf"),
        "rf": ("max_features", "min_samples_leaf"),
        "hgb": ("learning_rate", "max_depth"),
    }
    hp = []
    for model in ALL_MODELS:
        src = main if model in MODELS else models
        row = [MODEL_LABEL[model], str(src["official"][model]["best_params"])]
        for kind in ("subject_repeats", "window_repeats"):
            row.append(
                "; ".join(
                    "(" + ", ".join(str(r[model]["best_params"][k]) for k in key[model]) + ")"
                    for r in src[kind][:n]
                )
            )
        hp.append(row)
    out.append(
        "Выбранные гиперпараметры (порядок: "
        + "; ".join(f"{MODEL_LABEL[m]}: {', '.join(key[m])}" for m in ALL_MODELS)
        + "):\n\n"
        + _table(
            ["Модель", "Готовое 21/9", "Случайные люди по повторам", "Случайные окна по повторам"],
            hp,
        )
    )
    recall = []
    for model in ALL_MODELS:
        base = interp if model in MODELS else models["official_analysis"]
        recall.append([MODEL_LABEL[model]] + [_pct(c["recall"]) for c in base["per_class"][model]])
    names = [c["class"] for c in interp["per_class"]["logreg"]]
    out.append("Recall по классам, готовое разбиение, %:\n\n" + _table(["Модель", *names], recall))
    acc_main = main["official"]["per_subject_accuracy"]
    acc_new = models["official_analysis"]["per_subject_accuracy"]
    subs = sorted(acc_main["logreg"], key=int)
    rows = [
        [s] + [_pct((acc_main if m in MODELS else acc_new)[m][s]) for m in ALL_MODELS] for s in subs
    ]
    out.append(
        "Accuracy по отложенным испытуемым, %:\n\n"
        + _table(["Испытуемый", *[MODEL_LABEL[m] for m in ALL_MODELS]], rows)
    )
    return "\n\n".join(out)


def write_tables(out: Path) -> None:
    main = load_json(out / "main.json")
    interp = load_json(out / "interpret.json")
    variants = load_json(out / "variants.json")
    sections = [
        ("1. Сравнение схем разбиения", main_table(main)),
        (
            "2. Качество по классам (готовое разбиение, отложенные испытуемые)",
            class_tables(interp),
        ),
        ("3. Точность по отдельным испытуемым", subject_table(main)),
        ("4. Корреляция признаков (train)", correlation_text(interp)),
        ("5. Варианты признаков (схема по испытуемым)", variants_table(variants)),
        ("6. Устойчивость коэффициентов логрегрессии", stability_table(interp)),
        ("7. Вклад групп признаков", importance_tables(interp)),
        ("8. Сидение vs стояние", sit_stand_table(interp)),
    ]
    models_path = out / "models.json"
    if models_path.exists():
        models = load_json(models_path)
        if models.get("complete"):
            sections.append(
                (
                    "9. Сравнение с деревом, случайным лесом и бустингом",
                    models_tables(main, interp, models),
                )
            )
    text = "\n\n".join(f"## {title}\n\n{body}" for title, body in sections) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
