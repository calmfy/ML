"""Сборка report/REPORT.md из шаблона и results/: python -m steel_yield.assemble

Таблицы берутся из результатов. Текст выводов в report/template.md написан вручную:
после изменения расчётов его нужно перепроверить.
"""

import numpy as np
import pandas as pd

from steel_yield import data
from steel_yield.report import md_table, paired_differences
from steel_yield.run import ROOT

RES = ROOT / "results"
LABELS = {
    "mean": "Среднее (база)",
    "ols_full": "МНК, все признаки",
    "physical": "Физическая линейная",
    "physical_nosqrt": "Физическая без корней",
    "poly": "Полиномиальная (МНК)",
    "poly_ridge": "Полиномиальная + Ridge",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "enet": "ElasticNet",
}
FULL = ["ols_full", "ridge", "lasso", "enet"]
HOLDOUT = ["mean", "ols_full", "physical", "poly_ridge", "ridge", "lasso", "enet"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def table(rows: list[dict]) -> str:
    return md_table(pd.DataFrame(rows))


def data_tables() -> dict:
    f, y = data.load_steels()
    elements = pd.DataFrame(
        {
            "Элемент": f.columns,
            "сплавов с элементом": (f > 0).sum().to_numpy(),
            "среднее, ат.%": (100 * f.mean()).round(3).to_numpy(),
            "максимум, ат.%": (100 * f.max()).round(2).to_numpy(),
        }
    )
    stats = (
        f"Медиана {y.median():.0f}, среднее {y.mean():.0f}, "
        f"стандартное отклонение {y.std():.0f} МПа"
    )
    return {"data_table": md_table(elements), "stats": stats}


def metrics(stem: str) -> str:
    d = read(stem)
    rows = []
    for m, label in LABELS.items():
        s = d[d.model == m]
        row = {"Модель": label}
        for part, name in (("train", "обучение"), ("cv", "валидация"), ("test", "тест")):
            mae, rmse, mape, r2 = (
                s[f"{part}_{k}"].mean() for k in ("mae", "rmse", "mape", "r2")
            )
            row[f"{name}: MAE / RMSE / MAPE, % / R²"] = (
                f"{mae:.0f} / {rmse:.0f} / {mape:.1f} / {r2:.2f}"
            )
        if stem == "nested_cv_folds":
            row["тест: медиана RMSE"] = f"{s.test_rmse.median():.0f}"
        rows.append(row)
    return table(rows)


def selection_table(stem: str) -> str:
    """Модели по возрастанию ошибки валидации; тест смотрится только у выбранной."""
    d = read(stem)
    rank = d.groupby("model").cv_rmse.mean().sort_values()
    rows = []
    for place, (m, cv_rmse) in enumerate(rank.items(), 1):
        s = d[d.model == m]
        rows.append(
            {
                "Место": place,
                "Модель": LABELS[m] + (" **(выбрана)**" if place == 1 else ""),
                "валидация: RMSE": f"{cv_rmse:.0f}",
                "валидация: MAE": f"{s.cv_mae.mean():.0f}",
                "валидация: MAPE, %": f"{s.cv_mape.mean():.1f}",
            }
        )
    best = d[d.model == rank.index[0]]
    rows.append({"Место": "", "Модель": "", "валидация: RMSE": "", "валидация: MAE": "",
                 "валидация: MAPE, %": ""})  # fmt: skip
    text = md_table(pd.DataFrame(rows[:-1]))
    cols = ("test_mae", "test_rmse", "test_mape", "test_r2")
    worst = best.test_rmse.idxmax()
    final = [
        {"Статистика по разбиениям": "среднее", **{
            k: f"{best[k].mean():.2f}" if k == "test_r2" else f"{best[k].mean():.1f}"
            for k in cols}},
        {"Статистика по разбиениям": "медиана", **{
            k: f"{best[k].median():.2f}" if k == "test_r2" else f"{best[k].median():.1f}"
            for k in cols}},
        {"Статистика по разбиениям": "среднее без одного худшего разбиения",
         **{k: f"{best.drop(worst)[k].mean():.1f}" for k in cols[:3]} | {"test_r2": "—"}},
    ]  # fmt: skip
    final = pd.DataFrame(final).rename(
        columns={"test_mae": "MAE", "test_rmse": "RMSE", "test_mape": "MAPE, %",
                 "test_r2": "R²"}
    )  # fmt: skip
    return text + "\nТест выбранной модели:\n\n" + md_table(final)


def coefficient_cell(coef: pd.DataFrame, model: str, feature: str) -> str:
    r = coef[(coef.model == model) & (coef.feature == feature)].iloc[0]
    share = max(r.share_positive, r.share_negative)
    sign = "+" if r.share_positive >= r.share_negative else "−"
    digits = 1 if 0.944 < share < 0.956 else 0  # у порога 95 % нужен десятичный знак
    text = (
        f"{r['median']:+.0f} [{r['q2.5']:+.0f}; {r['q97.5']:+.0f}], "
        f"{sign}{share:.{digits}%}"
    )
    return f"**{text}**" if share >= 0.95 else text


def coefficient_tables() -> dict:
    coef = read("coefficients_bootstrap")
    features = ["x_C", "x_Ti", "x_Co", "x_V", "x_Al", "x_N", "x_Ni", "x_Cr", "x_Mo"]
    features += ["x_Si", "std_radius", "std_Z", "std_mass"]
    full = [
        {"Признак": ft} | {LABELS[m]: coefficient_cell(coef, m, ft) for m in FULL}
        for ft in features
    ]
    physical = [
        {
            "Признак": ft,
            "МПа на 1 std: медиана [95 %], доля знака": coefficient_cell(
                coef, "physical", ft
            ),
        }
        for ft in coef[coef.model == "physical"].feature
    ]
    summary = []
    for m in FULL:
        s = coef[coef.model == m]
        stable = np.maximum(s.share_positive, s.share_negative) >= 0.95
        summary.append(
            {
                "Модель": LABELS[m],
                "знак устойчив (из 21)": int(stable.sum()),
                "медиана std коэф., МПа": f"{s['std'].median():.0f}",
                "максимум std, МПа": f"{s['std'].max():.0f}",
            }
        )
    return {"coef": table(full), "phys": table(physical), "stab": table(summary)}


def hypothesis_table() -> str:
    rows = []
    for r in read("hypotheses").itertuples():
        share = r.share_positive if r.expected_sign > 0 else r.share_negative
        label = LABELS.get(r.model, r.model) + (" (основная)" if r.primary else "")
        rows.append(
            {
                "Гипотеза": r.hypothesis,
                "Модель": label,
                "Признак": r.feature,
                "Знак": "+" if r.expected_sign > 0 else "−",
                "доля повторов с этим знаком": f"{share:.0%}",
                "Вердикт": r.verdict,
            }
        )
    return table(rows)


def path_table() -> str:
    path, curve = read("stability_path"), read("curve_ridge")
    rows = []
    for q in path[path.model == "ridge"].itertuples():
        # Несколько характерных точек пути; полный путь есть на графике и в CSV.
        if not any(np.isclose(np.log10(q.alpha), v, atol=0.2)
                   for v in (-5, -1, 1, 1.67, 3)):  # fmt: skip
            continue
        i = (np.log10(curve.model__alpha) - np.log10(q.alpha)).abs().idxmin()
        rows.append(
            {
                "alpha": f"{q.alpha:.3g}",
                "RMSE проверки": f"{curve.val_rmse[i]:.0f}",
                "медиана std коэф.": f"{q.median_coef_std:.0f}",
                "знак устойчив (из 21)": q.n_sign_stable,
            }
        )
    return table(rows)


def reference_table() -> str:
    r = read("reference_sensitivity").pivot(
        index="element", columns="features", values="MPa_per_at_percent"
    )
    columns = ["только этот элемент", "доли, основа Fe", "доли, основа Ni"]
    columns += ["доли + дескрипторы, МНК", "доли + дескрипторы, Ridge"]
    rows = []
    for e in ["C", "Ti", "Al", "Co", "Ni", "Cr", "Mo", "V"]:
        values = {
            c: "—" if pd.isna(r.loc[e, c]) else f"{r.loc[e, c]:+.0f}" for c in columns
        }
        rows.append({"Элемент": e} | values)
    return table(rows)


def holdout_tables() -> dict:
    summary = read("holdout_summary").set_index(["regime", "model"])
    info = read("holdout_regimes").set_index("regime")
    primary = []
    for m in HOLDOUT:
        s = summary.loc[("high_Ti", m)]
        primary.append(
            {
                "Модель": LABELS[m],
                "отложенный: MAE / RMSE / R²": (
                    f"{s.test_mae:.0f} / {s.test_rmse:.0f} / {s.test_r2:.2f}"
                ),
                "смещение": f"{s.bias:+.0f}",
                "случайный (медиана): MAE / RMSE / R²": (
                    f"{s.random_mae_median:.0f} / {s.random_rmse_median:.0f} / "
                    f"{s.random_r2_median:.2f}"
                ),
                "отношение RMSE": f"{s.ratio:.1f}",
            }
        )
    names = {
        "high_Cr": "много Cr",
        "high_Co": "много Co",
        "high_strength": "самые прочные",
    }
    secondary = []
    for regime in info.index[1:]:
        q = info.loc[regime]
        cluster = "кластер: " + ", ".join(
            f"{e} {q[f'{e}_at%_test']:.1f}" for e in ["C", "Ti", "Cr", "Co", "Ni", "Mo"]
        )
        row = {"Режим": names.get(regime, cluster), "n": int(q.n_test)}
        for m in HOLDOUT:
            s = summary.loc[(regime, m)]
            row[LABELS[m]] = f"{s.test_rmse:.0f} ({s.ratio:.1f})"
        secondary.append(row)
    return {"prim": table(primary), "sec": table(secondary)}


def diagnostics_section() -> str:
    text = (ROOT / "report/tables.md").read_text(encoding="utf-8")
    return text.split("(медиана предсказаний вне обучения)\n")[1]


def main():
    parts = {
        **data_tables(),
        "nested": metrics("nested_cv_folds"),
        "official": metrics("matbench_folds"),
        "select_nested": selection_table("nested_cv_folds"),
        "select_official": selection_table("matbench_folds"),
        "pairs": md_table(paired_differences(RES, LABELS)),
        "diag": diagnostics_section(),
        "hyp": hypothesis_table(),
        **coefficient_tables(),
        "path": path_table(),
        "ref": reference_table(),
        **holdout_tables(),
    }
    text = (ROOT / "report/template.md").read_text(encoding="utf-8")
    for key, value in parts.items():
        placeholder = "{{" + key + "}}"
        if placeholder not in text:
            raise ValueError(f"в шаблоне нет {placeholder}")
        text = text.replace(placeholder, value.strip())
    if "{{" in text:
        raise ValueError("в шаблоне остались незаполненные поля")
    (ROOT / "report/REPORT.md").write_text(text, encoding="utf-8")
    print("Готово: report/REPORT.md")


if __name__ == "__main__":
    main()
