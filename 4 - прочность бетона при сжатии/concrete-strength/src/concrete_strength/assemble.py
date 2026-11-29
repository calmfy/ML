"""Сборка отчёта: python -m concrete_strength.assemble"""

import re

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


def cross_validation() -> dict[str, str]:
    c = read("cv_scores")
    mean = c.groupby(["split", "features", "model"])[["rmse", "mae", "r2"]].mean()
    rows = []
    for key, name in FEATURES.items():
        for model, label in MODELS.items():
            a, b = mean.loc[("record", key, model)], mean.loc[("mix", key, model)]
            rows.append(
                [name, label, f"{a.rmse:.2f}", f"{a.mae:.2f}", f"{a.r2:.3f}",
                 f"{b.rmse:.2f}", f"{b.r2:.3f}"]
            )  # fmt: skip
    base = mean.loc[("record", "-", "mean")]
    other = mean.loc[("mix", "-", "mean")]
    rows.append(
        ["—", "среднее", f"{base.rmse:.2f}", f"{base.mae:.2f}", f"{base.r2:.3f}",
         f"{other.rmse:.2f}", f"{other.r2:.3f}"]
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
            ["входы", "модель", "RMSE", "MAE", "R²", "RMSE, новые составы",
             "R², новые составы"],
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


def values() -> dict[str, str]:
    d = data.load()
    return {
        **data_facts(d),
        **cross_validation(),
        **regularisation(),
        **late(d),
        **trends(d),
        **residuals(d),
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
