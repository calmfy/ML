"""Графики отчёта. Читают JSON из results/ и сохраняют PNG."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from har_sensors.data import CLASS_NAMES  # noqa: E402
from har_sensors.experiments import load_json  # noqa: E402

MODEL_LABEL = {
    "logreg": "Логистическая регрессия",
    "knn": "kNN",
    "tree": "Решающее дерево",
    "rf": "Случайный лес",
    "hgb": "Градиентный бустинг",
}
COARSE_LABEL = {
    "gravity": "Гравитация",
    "angle": "Углы к g",
    "acc_t": "Ускорение\nтела (время)",
    "acc_f": "Ускорение\nтела (частота)",
    "gyro_t": "Гироскоп\n(время)",
    "gyro_f": "Гироскоп\n(частота)",
}
VARIANT_LABEL = {
    "full": "все 561\nпризнак",
    "filter": "фильтр\n|r|<0.95",
    "pca": "PCA 95 %",
    "pca_whiten": "PCA 95 %\n+whitening",
}
COLORS = {
    "logreg": "#b02a22",
    "knn": "#3a6ea5",
    "tree": "#8a6d3b",
    "rf": "#3a8a5a",
    "hgb": "#6a4c93",
}


def _spread(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def confusion_figure(out: Path, interp: dict[str, Any], main: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for ax, model in zip(axes, ("logreg", "knn"), strict=True):
        cm = np.array(interp["confusion_normalized"][model])
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j] * 100:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if cm[i, j] > 0.5 else "black",
                )
        ax.set_xticks(range(6), CLASS_NAMES, rotation=35, ha="right")
        ax.set_yticks(range(6), CLASS_NAMES)
        ax.set_xlabel("предсказанный класс")
        ax.set_ylabel("истинный класс")
        acc = main["official"][model]["test_accuracy"]
        ax.set_title(f"{MODEL_LABEL[model]}, accuracy = {acc * 100:.1f} %")
    fig.colorbar(im, ax=axes, shrink=0.8, label="доля окон класса")
    fig.suptitle(
        "Нормированная матрица ошибок на отложенных испытуемых "
        "(9 человек; значения в %, строки суммируются в 100)"
    )
    fig.savefig(out / "fig1_confusion.png", dpi=140)
    plt.close(fig)


def split_comparison_figure(out: Path, main: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    width = 0.36
    for m, model in enumerate(("logreg", "knn")):
        series = {
            "window": [r[model]["test_accuracy"] for r in main["window_repeats"]],
            "subject": [r[model]["test_accuracy"] for r in main["subject_repeats"]],
        }
        for offset, key, color, label in (
            (-width / 2, "window", "#e0a030", "случайное разбиение окон"),
            (width / 2, "subject", "#3a8a5a", "разбиение по испытуемым"),
        ):
            mean, std = float(np.mean(series[key])), _spread(series[key])
            ax.bar(
                m + offset,
                mean,
                width,
                yerr=std,
                capsize=4,
                color=color,
                label=label if m == 0 else None,
            )
            ax.text(
                m + offset,
                mean + std + 0.004,
                f"{mean * 100:.1f} %",
                ha="center",
                fontweight="bold",
            )
        ax.plot(
            m + width / 2,
            main["official"][model]["test_accuracy"],
            "D",
            color="black",
            markersize=7,
            label="готовое разбиение 21/9 (один запуск)" if m == 0 else None,
        )
    ax.set_xticks([0, 1], [MODEL_LABEL["logreg"], MODEL_LABEL["knn"]])
    ax.set_ylabel("accuracy на отложенных данных")
    ax.set_ylim(0.8, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    n = len(main["window_repeats"])
    ax.set_title(
        f"Качество при двух схемах разбиения (среднее ± std по {n} повторам)\n"
        "ось Y обрезана снизу: 0.8"
    )
    fig.savefig(out / "fig2_split_comparison.png", dpi=140)
    plt.close(fig)


def importance_figure(out: Path, interp: dict[str, Any], main: dict[str, Any]) -> None:
    groups = list(COARSE_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    x = np.arange(len(groups))
    for k, model in enumerate(("logreg", "knn")):
        perm = interp["permutation"][model]["coarse"]
        single = interp["single_group"][model]["coarse"]
        off = (k - 0.5) * 0.38
        axes[0].bar(
            x + off,
            [perm[g]["drop_mean"] * 100 for g in groups],
            0.38,
            yerr=[perm[g]["drop_std"] * 100 for g in groups],
            capsize=3,
            color=COLORS[model],
            label=MODEL_LABEL[model],
        )
        axes[1].bar(
            x + off,
            [single[g] * 100 for g in groups],
            0.38,
            color=COLORS[model],
            label=MODEL_LABEL[model],
        )
    for ax in axes:
        ax.set_xticks(x, [COARSE_LABEL[g] for g in groups], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    axes[1].set_ylim(0, 115)
    axes[1].legend(loc="upper center", ncol=2)
    axes[0].set_ylabel("падение accuracy, п.п.")
    axes[0].set_title(
        "Перемешивание группы признаков в test\n(чем больше падение, тем важнее группа)"
    )
    axes[1].set_ylabel("accuracy, %")
    axes[1].set_title("Модель обучена только на одной группе")
    for model in ("logreg", "knn"):
        axes[1].axhline(
            main["official"][model]["test_accuracy"] * 100,
            color=COLORS[model],
            ls="--",
            lw=1,
        )
    fig.suptitle(
        "Вклад групп признаков (отложенные испытуемые); пунктир — модель на всех признаках"
    )
    fig.savefig(out / "fig3_group_importance.png", dpi=140)
    plt.close(fig)


def family_figure(out: Path, interp: dict[str, Any]) -> None:
    perm = interp["permutation"]["logreg"]["family"]
    single = interp["single_group"]["logreg"]["family"]
    names = sorted(perm, key=lambda g: perm[g]["drop_mean"])
    sizes = interp["group_sizes"]["family"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained", sharey=True)
    y = np.arange(len(names))
    labels = [f"{g} ({sizes[g]})" for g in names]
    axes[0].barh(
        y,
        [perm[g]["drop_mean"] * 100 for g in names],
        xerr=[perm[g]["drop_std"] * 100 for g in names],
        color=COLORS["logreg"],
    )
    axes[1].barh(y, [single[g] * 100 for g in names], color="#7a7a7a")
    axes[0].set_yticks(y, labels)
    axes[0].set_xlabel("падение accuracy, п.п.")
    axes[1].set_xlabel("accuracy при обучении только на группе, %")
    axes[0].set_title("Перемешивание группы (логрегрессия)")
    axes[1].set_title("Одна группа (логрегрессия)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Семейства сигналов (в скобках — число признаков)")
    fig.savefig(out / "fig4_family_importance.png", dpi=140)
    plt.close(fig)


def correlation_figure(out: Path, interp: dict[str, Any]) -> None:
    c = interp["correlation"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    hist = np.array(c["abs_r_hist"])
    edges = np.linspace(0, 1, len(hist) + 1)
    axes[0].bar(edges[:-1], hist, width=edges[1] - edges[0], align="edge", color="#3a6ea5")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("|r| между парой признаков")
    axes[0].set_ylabel("число пар (лог. шкала)")
    axes[0].set_title(f"Распределение |r| ({c['n_pairs']:,} пар, train)".replace(",", " "))
    cum = np.array(c["cum_variance_first_250"])
    axes[1].plot(np.arange(1, len(cum) + 1), cum * 100, color="#b02a22")
    for q, n in c["n_components_for_variance"].items():
        axes[1].plot(n, float(q) * 100, "o", color="black")
        axes[1].annotate(
            f"{n} комп. → {float(q) * 100:.0f} %",
            (n, float(q) * 100),
            textcoords="offset points",
            xytext=(8, -14),
            fontsize=9,
        )
    axes[1].set_xlabel("число главных компонент")
    axes[1].set_ylabel("доля объяснённой дисперсии, %")
    axes[1].set_title(f"PCA стандартизованных признаков (из {c['n_features']})")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(out / "fig5_correlation.png", dpi=140)
    plt.close(fig)


def variants_figure(out: Path, variants: dict[str, Any]) -> None:
    from har_sensors.models import VARIANTS

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    width = 0.38
    for k, model in enumerate(("logreg", "knn")):
        means, stds = [], []
        for v in VARIANTS:
            vals = [r[v][model]["test_accuracy"] for r in variants["repeats"]]
            means.append(np.mean(vals) * 100)
            stds.append(_spread(vals) * 100)
        x = np.arange(len(VARIANTS)) + (k - 0.5) * width
        ax.bar(
            x,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=COLORS[model],
            label=f"{MODEL_LABEL[model]}",
        )
        for xi, mean, std in zip(x, means, stds, strict=True):
            ax.text(xi, mean + std + 0.8, f"{mean:.1f}", ha="center", fontsize=8)
        ax.plot(
            x,
            [variants["official"][v][model]["test_accuracy"] * 100 for v in VARIANTS],
            "D",
            color="black",
            markersize=5,
            label="готовое разбиение" if k == 0 else None,
        )
    ax.set_xticks(range(len(VARIANTS)), [VARIANT_LABEL[v] for v in VARIANTS])
    ax.set_ylabel("accuracy на новых испытуемых, %")
    ax.set_ylim(50, 100)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    n = len(variants["repeats"])
    ax.set_title(
        f"Влияние избыточности признаков (среднее ± std по {n} случайным разбиениям "
        "по испытуемым)\nось Y обрезана снизу: 50"
    )
    fig.savefig(out / "fig6_correlation_variants.png", dpi=140)
    plt.close(fig)


def subject_figure(out: Path, main: dict[str, Any]) -> None:
    acc = main["official"]["per_subject_accuracy"]
    subjects = sorted(acc["logreg"], key=int)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    x = np.arange(len(subjects))
    for k, model in enumerate(("logreg", "knn")):
        ax.bar(
            x + (k - 0.5) * 0.38,
            [acc[model][s] * 100 for s in subjects],
            0.38,
            color=COLORS[model],
            label=MODEL_LABEL[model],
        )
    ax.set_xticks(x, [f"№{s}" for s in subjects])
    ax.set_ylim(70, 100)
    ax.set_ylabel("accuracy, %")
    ax.set_title("Точность по отдельным отложенным испытуемым (ось Y обрезана снизу: 70)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.savefig(out / "fig7_per_subject.png", dpi=140)
    plt.close(fig)


def _common(main: dict[str, Any], models: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Число общих повторов и результаты всех пяти моделей по схемам (одни и те же seed)."""
    from har_sensors.models import ALL_MODELS

    n = min(len(models["window_repeats"]), len(main["window_repeats"]))
    series: dict[str, Any] = {}
    for model in ALL_MODELS:
        src = main if model in ("logreg", "knn") else models
        series[model] = {
            "window": [r[model]["test_accuracy"] for r in src["window_repeats"][:n]],
            "subject": [r[model]["test_accuracy"] for r in src["subject_repeats"][:n]],
            "official": (main["official"] if model in ("logreg", "knn") else models["official"])[
                model
            ]["test_accuracy"],
        }
    return n, series


def confusion_all_figure(
    out: Path, interp: dict[str, Any], main: dict[str, Any], models: dict[str, Any]
) -> None:
    from har_sensors.models import ALL_MODELS

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6), layout="constrained")
    for ax, model in zip(axes.flat, ALL_MODELS, strict=False):
        base = interp if model in ("logreg", "knn") else models["official_analysis"]
        cm = np.array(base["confusion_normalized"][model])
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j] * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if cm[i, j] > 0.5 else "black",
                )
        ax.set_xticks(range(6), CLASS_NAMES, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(6), CLASS_NAMES, fontsize=8)
        ax.set_xlabel("предсказанный класс")
        ax.set_ylabel("истинный класс")
        src = main if model in ("logreg", "knn") else models
        acc = src["official"][model]["test_accuracy"]
        ax.set_title(f"{MODEL_LABEL[model]}, accuracy = {acc * 100:.1f} %")
    axes.flat[5].axis("off")
    fig.colorbar(im, ax=axes.flat[5], shrink=0.7, label="доля окон класса")
    fig.suptitle(
        "Нормированные матрицы ошибок на отложенных испытуемых, 5 моделей "
        "(9 человек; значения в %, строки суммируются в 100)"
    )
    fig.savefig(out / "fig8_confusion_all_models.png", dpi=130)
    plt.close(fig)


def split_comparison_all_figure(out: Path, main: dict[str, Any], models: dict[str, Any]) -> None:
    from har_sensors.models import ALL_MODELS

    n, series = _common(main, models)
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    width = 0.36
    for m, model in enumerate(ALL_MODELS):
        for offset, key, color, label in (
            (-width / 2, "window", "#e0a030", "случайное разбиение окон"),
            (width / 2, "subject", "#3a8a5a", "разбиение по испытуемым"),
        ):
            mean, std = float(np.mean(series[model][key])), _spread(series[model][key])
            ax.bar(
                m + offset,
                mean,
                width,
                yerr=std,
                capsize=4,
                color=color,
                label=label if m == 0 else None,
            )
            ax.text(m + offset, mean + std + 0.004, f"{mean * 100:.1f}", ha="center", fontsize=9)
        ax.plot(
            m + width / 2,
            series[model]["official"],
            "D",
            color="black",
            markersize=7,
            label="готовое разбиение 21/9 (один запуск)" if m == 0 else None,
        )
    ax.set_xticks(range(len(ALL_MODELS)), [MODEL_LABEL[m] for m in ALL_MODELS], fontsize=9)
    ax.set_ylabel("accuracy на отложенных данных")
    ax.set_ylim(0.8, 1.01)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="outside lower center", ncol=3, fontsize=9)
    ax.set_title(
        f"Пять моделей при двух схемах разбиения (среднее ± std по {n} повторам, "
        "одни и те же seed)\nось Y обрезана снизу: 0.8"
    )
    fig.savefig(out / "fig9_models_split_comparison.png", dpi=140)
    plt.close(fig)


def make_all(out: Path) -> None:
    main = load_json(out / "main.json")
    interp = load_json(out / "interpret.json")
    variants = load_json(out / "variants.json")
    confusion_figure(out, interp, main)
    split_comparison_figure(out, main)
    importance_figure(out, interp, main)
    family_figure(out, interp)
    correlation_figure(out, interp)
    variants_figure(out, variants)
    subject_figure(out, main)
    models_path = out / "models.json"
    if models_path.exists() and load_json(models_path).get("complete"):
        models = load_json(models_path)
        confusion_all_figure(out, interp, main, models)
        split_comparison_all_figure(out, main, models)
