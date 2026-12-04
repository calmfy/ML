"""Таблицы и графики по сохранённым результатам: python -m steel_yield.report"""

import argparse
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FormatStrFormatter,
    LogLocator,
    NullFormatter,
)
from scipy.stats import spearmanr  # noqa: E402

from steel_yield.models import build_models  # noqa: E402
from steel_yield.run import ROOT, load_all  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "savefig.dpi": 150,
        "legend.frameon": False,
    }
)
SHOWN = ["ols_full", "physical", "poly", "ridge"]


def save(fig, out: Path, name: str):
    fig.savefig(out / name)
    plt.close(fig)


def readable_log(axis):
    """Подписи 1-2-3-5 обычными числами вместо наезжающих степеней."""
    axis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=12))
    axis.set_major_formatter(FormatStrFormatter("%g"))
    axis.set_minor_formatter(NullFormatter())


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.to_numpy())
    return head + body


def metric_tables(res: Path, labels) -> str:
    text = []
    for stem, title in (
        ("nested_cv_folds", "Повторная вложенная CV (10 x 5 внешних разбиений)"),
        ("matbench_folds", "Официальные 5 разбиений Matbench"),
    ):
        d = pd.read_csv(res / f"{stem}.csv")
        rows = []
        for m in labels:
            s = d[d.model == m]
            row = {"Модель": labels[m]}
            for part, name in (("train", "обуч."), ("cv", "CV"), ("test", "тест")):
                for k, short in (
                    ("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE, %"), ("r2", "R²")
                ):  # fmt: skip
                    v = s[f"{part}_{k}"].mean()
                    row[f"{short} {name}"] = (
                        f"{v:.2f}" if k == "r2" else f"{v:.1f}" if k == "mape" else f"{v:.0f}"
                    )
            if m == "poly_ridge" and stem == "nested_cv_folds":
                row["RMSE тест"] += "*"
                row["R² тест"] += "*"
            rows.append(row)
        text.append(f"### {title}\n\n" + md_table(pd.DataFrame(rows)))
        spread = [
            {
                "Модель": labels[m],
                "RMSE тест: среднее ± std": f"{s.mean():.0f} ± {s.std():.0f}",
                "медиана": f"{s.median():.0f}",
                "максимум": f"{s.max():.0f}",
            }
            for m in labels
            for s in [d[d.model == m].test_rmse]
        ]
        text.append("Разброс по разбиениям:\n\n" + md_table(pd.DataFrame(spread)))
    return "\n".join(text)


def paired_differences(res: Path, labels) -> pd.DataFrame:
    d = pd.read_csv(res / "nested_cv_folds.csv")
    wide = d.pivot(index="split", columns="model", values="test_rmse")
    rows = []
    for m in labels:
        if m == "ridge":
            continue
        diff = wide[m] - wide["ridge"]
        rows.append(
            {
                "Модель": labels[m],
                "медиана RMSE − RMSE(Ridge)": f"{diff.median():+.1f}",
                "доля разбиений лучше Ridge": f"{(diff < 0).mean():.0%}",
            }
        )
    return pd.DataFrame(rows)


def oof_median(res: Path, y: pd.Series) -> pd.DataFrame:
    p = pd.read_csv(res / "oof_predictions.csv")
    wide = p.groupby(["id", "model"]).pred.median().unstack()
    return wide.loc[y.index]


def figure_data(out, fractions, y):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    axes[0].hist(y, bins=25, color=BLUE, edgecolor="white")
    axes[0].set(xlabel="предел текучести, МПа", ylabel="число сплавов")
    for ax, e in zip(axes[1:], ["Ti", "Cr"], strict=True):
        ax.scatter(100 * fractions[e], y, s=12, color=BLUE, alpha=0.6, linewidth=0)
        ax.set(xlabel=f"{e}, ат.%", ylabel="предел текучести, МПа")
    save(fig, out, "01_data.png")


def figure_parity_residuals(out, pred, y, labels):
    lim = (min(y.min(), pred[SHOWN].min().min()) - 50, y.max() + 100)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), layout="constrained")
    for j, m in enumerate(SHOWN):
        ax = axes[0, j]
        ax.scatter(pred[m], y, s=10, color=BLUE, alpha=0.6, linewidth=0)
        ax.plot(lim, lim, color=GREY, linewidth=1)
        ax.set(
            title=labels[m], xlim=lim, ylim=lim, xlabel="предсказано, МПа",
            ylabel="измерено, МПа",
        )  # fmt: skip
        ax = axes[1, j]
        residual = y - pred[m]
        ax.scatter(pred[m], residual, s=10, color=BLUE, alpha=0.6, linewidth=0)
        ax.axhline(0, color=GREY, linewidth=1)
        bins = pd.qcut(pred[m], 8)
        trend = residual.groupby(bins, observed=True).mean()
        centre = pred[m].groupby(bins, observed=True).mean()
        ax.plot(centre, trend, color=ORANGE, marker="o", label="среднее по 8 группам")
        ax.set(xlabel="предсказано, МПа", ylabel="измерено − предсказано, МПа")
        ax.set_ylim(-900, 900)
        ax.legend(loc="lower right")
    save(fig, out, "02_parity_residuals.png")


def figure_residuals_composition(out, pred, y, fractions, labels):
    elements = ["Ti", "Ni", "C", "Co", "Cr"]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), layout="constrained")
    for i, m in enumerate(["physical", "ridge"]):
        residual = y - pred[m]
        for j, e in enumerate(elements):
            ax = axes[i, j]
            x = 100 * fractions[e]
            ax.scatter(x, residual, s=9, color=BLUE, alpha=0.55, linewidth=0)
            ax.axhline(0, color=GREY, linewidth=1)
            bins = pd.qcut(x, 6, duplicates="drop")
            ax.plot(
                x.groupby(bins, observed=True).mean(),
                residual.groupby(bins, observed=True).mean(),
                color=ORANGE, marker="o",
            )  # fmt: skip
            ax.set(xlabel=f"{e}, ат.%", ylim=(-900, 900))
        axes[i, 0].set_ylabel(f"{labels[m]}\nостаток, МПа")
    fig.suptitle("Остатки против состава; оранжевым показано среднее по группам")
    save(fig, out, "03_residuals_composition.png")


def residual_diagnostics(pred, y, fractions, labels) -> pd.DataFrame:
    rows = []
    for m in labels:
        if m == "mean":
            continue
        residual = (y - pred[m]).to_numpy()
        slope = np.polyfit(pred[m], residual, 1)[0]
        row = {"Модель": labels[m], "наклон остаток/прогноз": f"{slope:+.2f}"}
        for e in ["Ti", "Ni", "C", "Co", "Cr"]:
            row[f"ρ({e})"] = f"{spearmanr(fractions[e], residual).statistic:+.2f}"
        top = (y > y.quantile(0.8)).to_numpy()
        row["смещение, 20% прочнейших, МПа"] = f"{residual[top].mean():+.0f}"
        rows.append(row)
    return pd.DataFrame(rows)


def figure_curves(out, res):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
    panels = [
        ("curve_ridge", "model__alpha", "Ridge"),
        ("curve_lasso", "model__alpha", "Lasso"),
        ("curve_enet", "model__alpha", "ElasticNet, l1_ratio = 0.5"),
    ]
    for ax, (stem, x, title) in zip(axes[0], panels, strict=True):
        d = pd.read_csv(res / f"{stem}.csv")
        ax.plot(d[x], d.train_rmse, color=BLUE, label="обучение")
        ax.plot(d[x], d.val_rmse, color=ORANGE, label="проверка (среднее)")
        ax.set(
            xscale="log", title=title, xlabel="alpha", ylabel="RMSE, МПа",
            ylim=(180, 300),
        )  # fmt: skip
        ax.legend()
    for ax, stem, x, title in (
        (axes[1, 0], "curve_poly_degree", "poly__degree", "Полином, МНК"),
        (axes[1, 1], "curve_poly_ridge", "model__alpha", "Полином 3-й степени, Ridge"),
    ):
        d = pd.read_csv(res / f"{stem}.csv")
        train = d.train_rmse.clip(lower=1)
        ax.plot(d[x], train, color=BLUE, marker="o", label="обучение")
        ax.plot(d[x], d.val_rmse, color=ORANGE, marker="o", label="проверка, среднее")
        ax.plot(
            d[x], d.val_rmse_median, color=ORANGE, marker="s", linestyle="--",
            label="проверка, медиана",
        )  # fmt: skip
        ax.set(yscale="log", title=title, ylabel="RMSE, МПа (лог. шкала)")
        ax.legend()
    axes[1, 0].set(xlabel="степень (обуч. RMSE < 1 показано как 1)")
    axes[1, 0].set_xticks([1, 2, 3, 4])
    axes[1, 1].set(xscale="log", xlabel="alpha")
    axes[1, 2].axis("off")
    save(fig, out, "04_complexity.png")


def figure_coefficients(out, res, labels):
    d = pd.read_csv(res / "coefficients_bootstrap.csv")
    models = ["ols_full", "ridge", "lasso", "enet"]
    names = list(d[d.model == "ridge"].feature)
    pos = np.arange(len(names))
    fig, axes = plt.subplots(
        1, 4, figsize=(12, 6), sharey=True, sharex=True, layout="constrained"
    )
    for ax, m in zip(axes, models, strict=True):
        s = d[d.model == m].set_index("feature").loc[names]
        stable = np.maximum(s.share_positive, s.share_negative) >= 0.95
        for flag, color, label in (
            (stable, BLUE, "знак устойчив (≥95 %)"),
            (~stable, ORANGE, "знак неустойчив"),
        ):
            ax.hlines(pos[flag], s["q2.5"][flag], s["q97.5"][flag], color=color)
            ax.plot(
                s["median"][flag], pos[flag], "o" if color == BLUE else "s",
                color=color, markersize=4, label=label,
            )  # fmt: skip
        ax.axvline(0, color=GREY, linewidth=1)
        ax.set_xscale("symlog", linthresh=100)
        ax.set(title=labels[m], xlabel="МПа на 1 std признака")
    axes[0].set_yticks(pos, names)
    axes[0].invert_yaxis()
    handles, legend = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncols=2)
    fig.suptitle("Бутстрэп: медиана и 95 % интервал (шкала symlog)")
    save(fig, out, "05_coefficients.png")

    s = d[d.model == "physical"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    pos = np.arange(len(s))
    stable = np.maximum(s.share_positive, s.share_negative) >= 0.95
    for flag, color, marker in ((stable, BLUE, "o"), (~stable, ORANGE, "s")):
        ax.hlines(pos[flag], s["q2.5"][flag], s["q97.5"][flag], color=color)
        ax.plot(s["median"][flag], pos[flag], marker, color=color)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_yticks(pos, s.feature)
    ax.invert_yaxis()
    ax.set(
        xlabel="МПа на 1 std признака",
        title="Физическая модель (синие круги: знак устойчив)",
    )
    save(fig, out, "06_coefficients_physical.png")


def figure_path(out, res):
    path = pd.read_csv(res / "stability_path.csv")
    fig, axes = plt.subplots(3, 2, figsize=(9, 7), sharex="col", layout="constrained")
    for j, (m, title) in enumerate((("ridge", "Ridge"), ("lasso", "Lasso"))):
        curve = pd.read_csv(res / f"curve_{m}.csv")
        p = path[path.model == m]
        axes[0, j].plot(curve.model__alpha, curve.val_rmse, color=ORANGE)
        axes[0, j].set(title=title, ylim=(215, 290))
        axes[1, j].plot(p.alpha, p.median_coef_std, color=BLUE, marker="o")
        axes[1, j].set(yscale="log")
        readable_log(axes[1, j].yaxis)
        axes[2, j].plot(p.alpha, p.n_sign_stable, color=BLUE, marker="o")
        axes[2, j].set(xscale="log", xlabel="alpha", ylim=(0, 22))
    axes[0, 0].set_ylabel("RMSE проверки, МПа")
    axes[1, 0].set_ylabel("медиана std\nкоэффициентов, МПа")
    axes[2, 0].set_ylabel("признаков из 21\nс устойчивым знаком")
    save(fig, out, "07_stability_path.png")


def holdout_summary(res) -> pd.DataFrame:
    d = pd.read_csv(res / "holdout.csv")
    keys = ["regime", "model"]
    ex = d[d.kind == "extrapolation"].set_index(keys)
    rnd = d[d.kind == "random"].groupby(keys)
    out = ex[["n_test", "test_mae", "test_rmse", "test_r2", "bias"]].copy()
    out["random_rmse_median"] = rnd.test_rmse.median()
    out["random_rmse_min"] = rnd.test_rmse.min()
    out["random_rmse_max"] = rnd.test_rmse.max()
    out["random_mae_median"] = rnd.test_mae.median()
    out["random_r2_median"] = rnd.test_r2.median()
    out["ratio"] = out.test_rmse / out.random_rmse_median
    return out.reset_index()


def figure_holdout(out, summary, labels):
    regimes = list(dict.fromkeys(summary.regime))
    models = [m for m in labels if m in set(summary.model)]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharey=True, layout="constrained")
    pos = np.arange(len(models))
    for ax, regime in zip(axes.flat, regimes, strict=False):
        s = summary[summary.regime == regime].set_index("model").loc[models]
        ax.hlines(
            pos, s.random_rmse_min, s.random_rmse_max, color=AQUA, alpha=0.5,
            linewidth=4, label="случайный тест: мин–макс",
        )  # fmt: skip
        ax.plot(s.random_rmse_median, pos, "s", color=AQUA, label="случайный: медиана")
        ax.plot(s.test_rmse, pos, "o", color=ORANGE, label="отложенный режим")
        ax.set(xscale="log", title=f"{regime} (n = {s.n_test.iloc[0]})")
        ax.set_xlabel("RMSE, МПа (лог. шкала)")
        readable_log(ax.xaxis)
        ax.tick_params(axis="x", labelrotation=45)
    axes[0, 0].set_yticks(pos, [labels[m] for m in models])
    axes[0, 0].invert_yaxis()
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncols=3)
    save(fig, out, "08_holdout.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "report")
    args = parser.parse_args(argv)
    res, figs = args.results, args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads((ROOT / "configs/main.toml").read_text(encoding="utf-8"))
    fractions, y, _, _ = load_all(cfg)
    labels = {k: v.label for k, v in build_models(cfg["grids"]).items()}
    pred = oof_median(res, y)

    figure_data(figs, fractions, y)
    figure_parity_residuals(figs, pred, y, labels)
    figure_residuals_composition(figs, pred, y, fractions, labels)
    figure_curves(figs, res)
    figure_coefficients(figs, res, labels)
    figure_path(figs, res)
    holdout = holdout_summary(res)
    holdout.to_csv(res / "holdout_summary.csv", index=False)
    figure_holdout(figs, holdout, labels)

    tables = [
        metric_tables(res, labels),
        "### Парное сравнение с Ridge (те же 50 разбиений)\n",
        md_table(paired_differences(res, labels)),
        "### Диагностика остатков (медиана предсказаний вне обучения)\n",
        md_table(residual_diagnostics(pred, y, fractions, labels)),
    ]
    (args.out / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    print(f"Готово: {args.out}")


if __name__ == "__main__":
    main()
