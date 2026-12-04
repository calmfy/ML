"""Графики по сохранённым результатам: python -m concrete_strength.report"""

import matplotlib

matplotlib.use("Agg")

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from concrete_strength import cluster_stage, data, models, trend_stage  # noqa: E402
from concrete_strength.run import ROOT  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "report" / "figures"
# Цвет закреплён за моделью во всех графиках.
COLOR = {"mlp": "#257de0", "ridge": "#f47230"}
MARKER = {"mlp": "o", "ridge": "s"}
NAME = {"mlp": "MLP", "ridge": "Ridge"}
# Модели сравнения на отложенной выборке.
COMPARE_COLOR = {
    "ridge": "#f47230", "tree": "#8a5fb0", "forest": "#3f9b5b", "boost": "#c9a227",
    "mlp": "#257de0", "mlp_deep": "#0d366b",
}  # fmt: skip
COMPARE_NAME = {
    "ridge": "Ridge", "tree": "дерево", "forest": "лес", "boost": "бустинг",
    "mlp": "MLP, 1 слой", "mlp_deep": "MLP, подбор",
}  # fmt: skip
GREY, INK = "#8a8a8a", "#191919"
WIDTH_RAMP = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"]
FEATURES = {
    "raw": "исходные",
    "log_age": "ln(возраст)",
    "wb": "+ В/Вяж",
    "physical": "ln(возраст)\n+ В/Вяж",
}
AGE_TICKS = [1, 3, 7, 28, 90, 365]

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "savefig.dpi": 140,
        "legend.frameon": False,
    }
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def save(fig, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)


def age_axis(ax) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(AGE_TICKS))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_minor_locator(NullLocator())


def model_handles(**extra):
    return [
        Line2D([], [], color=COLOR[m], marker=MARKER[m], label=NAME[m], **extra)
        for m in ("ridge", "mlp")
    ]


def overview(d):
    t = d.table
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    jitter = np.exp(np.random.default_rng(0).uniform(-0.05, 0.05, len(t)))
    axes[0].scatter(t.age * jitter, t.strength, s=8, alpha=0.35, color=GREY)
    age_axis(axes[0])
    axes[0].set(xlabel="возраст, сутки (лог. шкала)", ylabel="прочность, МПа")
    ratios = {
        "вода / цемент": t.water / t.cement,
        "вода / вяжущее": models.water_binder(t),
    }
    for ax, (label, x) in zip(axes[1:], ratios.items(), strict=True):
        for mask, color, marker, text in (
            (t.age == 28, "#257de0", "o", "28 суток"),
            (t.age != 28, GREY, ".", "другие возрасты"),
        ):
            ax.scatter(
                x[mask], t.strength[mask], s=10, alpha=0.5, color=color,
                marker=marker, label=text,
            )  # fmt: skip
        ax.set(xlabel=label, ylabel="прочность, МПа")
    axes[1].legend()
    save(fig, "01_data.png")


def cross_validation():
    c = read("cv_scores")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    titles = {"record": "Стратификация по возрасту", "mix": "Новые составы"}
    for ax, (split, title) in zip(axes, titles.items(), strict=True):
        for offset, model in ((-0.17, "ridge"), (0.17, "mlp")):
            for i, name in enumerate(FEATURES):
                values = c[
                    (c.split == split) & (c.features == name) & (c.model == model)
                ].rmse
                x = i + offset + np.linspace(-0.07, 0.07, len(values))
                ax.scatter(
                    x, values, s=12, color=COLOR[model], alpha=0.45,
                    marker=MARKER[model],
                )  # fmt: skip
                mean = values.mean()
                ax.hlines(mean, i + offset - 0.13, i + offset + 0.13, color=INK)
                ax.text(i + offset, values.max() + 0.2, f"{mean:.1f}", ha="center")
        base = c[(c.split == split) & (c.model == "mean")].rmse.mean()
        ax.set_title(f"{title} (прогноз средним: {base:.1f} МПа)")
        ax.set_xticks(range(len(FEATURES)), FEATURES.values())
        ax.set_ylim(0, 12.5)
    axes[0].set_ylabel("RMSE на проверочном блоке, МПа")
    axes[0].legend(handles=model_handles(linestyle="none"), loc="lower left")
    save(fig, "02_cv.png")


def oof(model: str, features: str = "physical", split: str = "record", repeat=0):
    p = read("cv_predictions")
    keep = (p.split == split) & (p.repeat == repeat)
    keep &= (p.model == model) & (p.features == features)
    return p[keep].sort_values("row")


def parity(d):
    y = d.table.strength.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, model in zip(axes, ("ridge", "mlp"), strict=True):
        p = oof(model)
        ax.scatter(y[p.row], p.pred, s=8, alpha=0.4, color=COLOR[model])
        ax.plot([-10, 90], [-10, 90], color=INK, linewidth=0.8)
        rmse = models.metrics(y[p.row], p.pred.to_numpy())["rmse"]
        ax.set(
            title=f"{NAME[model]}: RMSE {rmse:.2f} МПа (повтор 1)", xlim=(-10, 90),
            ylim=(-10, 90), xlabel="измерено, МПа", ylabel="прогноз вне блока, МПа",
            aspect="equal",
        )  # fmt: skip
    save(fig, "03_parity.png")


def age_curves(d):
    curves = read("age_curves")
    shown = trend_stage.example_mixes(d)
    recipe = trend_stage.mixes(d)
    ratio = models.water_binder(recipe)
    fig, axes = plt.subplots(
        2, len(shown), figsize=(13, 6.6), layout="constrained", sharex=True,
        sharey=True,
    )  # fmt: skip
    rows = {"physical": "входы: ln(возраст) + В/Вяж", "raw": "входы: исходные"}
    for line, (features, label) in zip(axes, rows.items(), strict=True):
        for ax, mix in zip(line, shown, strict=True):
            part = curves[(curves.features == features) & (curves["mix"] == mix)]
            for _, g in part[part.model == "mlp"].groupby("init"):
                ax.plot(g.age, g.pred, color=COLOR["mlp"], alpha=0.5, linewidth=0.9)
            g = part[part.model == "ridge"]
            ax.plot(g.age, g.pred, color=COLOR["ridge"], linewidth=2)
            observed = d.table[d.exact_mix == mix]
            ax.scatter(observed.age, observed.strength, color=INK, s=22, zorder=5)
            last = observed.age.max()
            ax.axvspan(last, 365, color=GREY, alpha=0.12, linewidth=0)
            ax.set_title(
                f"состав {shown.index(mix) + 1}: В/Вяж {ratio[mix]:.2f}\n"
                f"измерения до {last:g} сут",
                fontsize=9,
            )
            age_axis(ax)
            ax.set_xlim(1, 365)
        line[0].set_ylabel(f"прочность, МПа\n{label}")
    for ax in axes[1]:
        ax.set_xlabel("возраст, сутки (лог. шкала)")
    handles = [
        Line2D([], [], color=INK, marker="o", linestyle="none", label="измерения"),
        Line2D([], [], color=COLOR["ridge"], linewidth=2, label="Ridge"),
        Line2D([], [], color=COLOR["mlp"], label="MLP, 10 инициализаций"),
        plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.25, label="после измерений"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    save(fig, "04_age_curves.png")


def residuals(d):
    t = d.table
    y = t.strength.to_numpy()
    wc = (t.water / t.cement).to_numpy()
    age = t.age.to_numpy()
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 6.4), layout="constrained", sharey=True, sharex="col"
    )
    jitter = np.exp(np.random.default_rng(1).uniform(-0.05, 0.05, len(t)))
    for line, model in zip(axes, ("ridge", "mlp"), strict=True):
        error = y - oof(model).pred.to_numpy()
        line[0].scatter(
            age * jitter, error, s=7, alpha=0.3, color=COLOR[model],
        )  # fmt: skip
        by_age = pd.Series(error).groupby(data.age_bins(age))
        centres = pd.Series(age).groupby(data.age_bins(age)).median()
        line[0].plot(centres, by_age.median(), color=INK, marker="o", linewidth=1.5)
        age_axis(line[0])
        line[1].scatter(wc, error, s=7, alpha=0.3, color=COLOR[model])
        bins = pd.qcut(wc, 10, labels=False)
        line[1].plot(
            pd.Series(wc).groupby(bins).median(),
            pd.Series(error).groupby(bins).median(),
            color=INK, marker="o", linewidth=1.5,
        )  # fmt: skip
        for ax in line:
            ax.axhline(0, color=INK, linewidth=0.7)
        line[0].set_ylabel(f"{NAME[model]}\nизмерено − прогноз, МПа")
    axes[1, 0].set_xlabel("возраст, сутки (лог. шкала)")
    axes[1, 1].set_xlabel("водоцементное отношение (вода / цемент)")
    axes[0, 0].set_title("Остатки по возрасту (чёрная линия: медиана по группам)")
    axes[0, 1].set_title("Остатки по В/Ц (медиана по децилям)")
    save(fig, "05_residuals.png")


def regularisation():
    path, ridge = read("l2_path"), read("l2_ridge")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout="constrained")
    panels = [
        ("valid_rmse", "RMSE на проверочных блоках, МПа"),
        ("train_rmse", "RMSE на обучающих блоках, МПа"),
        ("share_violating", "Доля составов со спадом по возрасту"),
        ("share_water_rise", "Доля составов с ростом по воде"),
    ]
    for ax, (column, title) in zip(axes.flat, panels, strict=True):
        for color, (width, g) in zip(WIDTH_RAMP, path.groupby("width"), strict=True):
            ax.plot(
                g.alpha, g[column], color=color, marker="o", markersize=4,
                linewidth=2, label=f"MLP, нейронов: {width}",
            )  # fmt: skip
        if column == "share_violating":
            for color, (_, g) in zip(WIDTH_RAMP, path.groupby("width"), strict=True):
                ax.fill_between(
                    g.alpha, g.share_violating_min, g.share_violating_max,
                    color=color, alpha=0.15, linewidth=0,
                )  # fmt: skip
        ax.set(title=title, xscale="log", xlabel="L2 alpha (MLP)")
    best = ridge.valid_rmse.min()
    axes[0, 0].axhline(
        best, color=COLOR["ridge"], linestyle="--", label="Ridge, лучшее alpha"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5
    )
    save(fig, "06_l2.png")


def late_ages(d):
    scores, inside = read("late_scores"), read("cv_predictions")
    y, age = d.table.strength.to_numpy(), d.table.age.to_numpy()
    cuts = [100, 56, 28]
    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4.6), layout="constrained", sharex=True, sharey=True
    )
    labels = []
    for ax, cut in zip(axes, cuts, strict=True):
        position = 0
        labels = []
        for name in FEATURES:
            for model in ("ridge", "mlp"):
                p = inside[
                    (inside.split == "record")
                    & (inside.features == name)
                    & (inside.model == model)
                ]
                p = p[age[p.row] > cut]
                included = np.mean(
                    [
                        models.metrics(y[g.row], g.pred.to_numpy())["rmse"]
                        for _, g in p.groupby("repeat")
                    ]
                )
                keep = (scores.train_max == cut) & (scores.features == name)
                part = scores[keep & (scores.model == model)]
                excluded = part[part.variant == "model"].rmse
                clamp = part[part.variant == "clamp"].rmse.median()
                ax.plot(
                    [included, excluded.median()], [position] * 2, color=GREY,
                    linewidth=0.8,
                )  # fmt: skip
                ax.scatter(
                    included, position, facecolor="white", edgecolor=COLOR[model],
                    marker=MARKER[model], s=32, zorder=3,
                )  # fmt: skip
                ax.scatter(
                    excluded, [position] * len(excluded), color=COLOR[model],
                    alpha=0.35, s=10, zorder=3,
                )  # fmt: skip
                ax.scatter(
                    excluded.median(), position, color=COLOR[model],
                    marker=MARKER[model], s=40, zorder=4,
                )  # fmt: skip
                ax.scatter(clamp, position, color=INK, marker="|", s=110, zorder=5)
                short = FEATURES[name].replace("\n", " ")
                labels.append(f"{NAME[model]}, {short}")
                position += 1
        count = int((age > cut).sum())
        ax.set(title=f"Проверка: возраст > {cut} сут (строк: {count})", xscale="log")
        ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("RMSE, МПа (лог. шкала)")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    handles = [
        Line2D([], [], color=GREY, marker="o", markerfacecolor="white",
               linestyle="none", label="возрасты были в обучении"),
        Line2D([], [], color=GREY, marker="o", linestyle="none",
               label="исключены (медиана и инициализации)"),
        Line2D([], [], color=INK, marker="|", markersize=10, linestyle="none",
               label="возраст ограничен максимумом обучения"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside upper center", ncols=3)
    save(fig, "07_late_ages.png")


def trend_checks(d):
    t = read("trend_summary")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    panels = [
        ("share_violating", "Спад по возрасту: доля составов"),
        ("share_water_rise", "Рост с водой: доля составов"),
        ("median_gain_28_180_seen", "Прирост 28 → 180 сут, МПа"),
    ]
    for ax, (column, title) in zip(axes, panels, strict=True):
        for offset, model in ((-0.15, "ridge"), (0.15, "mlp")):
            for i, name in enumerate(FEATURES):
                values = t[(t.features == name) & (t.model == model)][column]
                x = i + offset + np.linspace(-0.08, 0.08, len(values))
                ax.scatter(
                    x if len(values) > 1 else [i + offset], values, s=16,
                    color=COLOR[model], marker=MARKER[model], alpha=0.65,
                )  # fmt: skip
                if len(values) > 1:
                    ax.hlines(
                        values.median(), i + offset - 0.12, i + offset + 0.12,
                        color=INK,
                    )  # fmt: skip
        ax.set_title(title)
        ax.set_xticks(range(len(FEATURES)), FEATURES.values(), fontsize=8)
        ax.set_ylim(bottom=-0.03 if column.startswith("share") else 0)
    gain = trend_stage.observed_gain(d, 28, 180)
    axes[2].axhline(gain.median(), color=INK, linestyle="--")
    axes[2].text(
        1.5, gain.median() - 1.3, f"измеренная медиана ({len(gain)} состава)",
        ha="center",
    )  # fmt: skip
    axes[0].legend(handles=model_handles(linestyle="none"))
    save(fig, "08_trends.png")


def compare_models():
    """Ошибка на проверочных блоках и на отложенной части для каждой модели."""
    s = read("compare_scores")
    per = s.groupby(["split", "holdout", "model"])[["val_rmse", "test_rmse"]].median()
    titles = {"record": "Стратификация по возрасту", "mix": "Новые составы"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, (split, title) in zip(axes, titles.items(), strict=True):
        base = per.loc[(split, slice(None), "mean"), "test_rmse"].mean()
        for position, model in enumerate(COMPARE_COLOR):
            for holdout, row in per.loc[split].xs(model, level="model").iterrows():
                x = position + 0.12 * (holdout - 0.5)
                ax.plot(
                    [x, x], [row.val_rmse, row.test_rmse], color=GREY, linewidth=0.8
                )
                ax.scatter(
                    x, row.val_rmse, facecolor="white", edgecolor=COMPARE_COLOR[model],
                    s=34, zorder=3,
                )  # fmt: skip
                ax.scatter(x, row.test_rmse, color=COMPARE_COLOR[model], s=34, zorder=4)
        ax.set_title(f"{title} (прогноз средним: {base:.1f} МПа)")
        ax.set_xticks(range(len(COMPARE_NAME)), COMPARE_NAME.values(), fontsize=8)
    fitted = per[per.index.get_level_values("model") != "mean"]
    axes[0].set_ylim(0, 1.1 * fitted.max().max())
    axes[0].set_ylabel("RMSE, МПа")
    handles = [
        Line2D([], [], color=GREY, marker="o", markerfacecolor="white",
               linestyle="none", label="проверочные блоки (выбор)"),
        Line2D([], [], color=GREY, marker="o", linestyle="none",
               label="отложенная часть (оценка)"),
    ]  # fmt: skip
    axes[0].legend(handles=handles, loc="upper right")
    save(fig, "09_compare.png")


def architectures():
    a = read("compare_arch")
    valid = a.groupby(["split", "holdout", "layers", "activation"]).val_rmse.first()
    test = a.groupby(["split", "holdout", "layers", "activation"]).test_rmse.median()
    frame = (
        pd.DataFrame({"val": valid, "test": test})
        .groupby(["split", "layers", "activation"])
        .mean()
    )
    order = (
        frame.loc["mix"].val.groupby("layers").min().sort_values(ascending=False).index
    )
    labels = ["-".join(map(str, json.loads(text))) for text in order]
    colors = {"tanh": "#257de0", "relu": "#c04a8c"}
    markers = {"tanh": "o", "relu": "s"}
    titles = {"record": "Стратификация по возрасту", "mix": "Новые составы"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for ax, (split, title) in zip(axes, titles.items(), strict=True):
        for position, layers in enumerate(order):
            for activation in colors:
                row = frame.loc[(split, layers, activation)]
                ax.plot(
                    [row.val, row.test], [position] * 2, color=GREY, linewidth=0.7,
                    zorder=1,
                )  # fmt: skip
                ax.scatter(
                    row.val, position, facecolor="white", edgecolor=colors[activation],
                    marker=markers[activation], s=30, zorder=3,
                )  # fmt: skip
                ax.scatter(
                    row.test, position, color=colors[activation],
                    marker=markers[activation], s=34, zorder=4,
                )  # fmt: skip
        ax.set(title=title, xlabel="RMSE, МПа")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylabel("слои (нейроны); сверху лучшие по проверке на новых составах")
    handles = [
        Line2D([], [], color=colors[k], marker=markers[k], linestyle="none", label=k)
        for k in colors
    ] + [
        Line2D([], [], color=GREY, marker="o", markerfacecolor="white",
               linestyle="none", label="проверка"),
        Line2D([], [], color=GREY, marker="o", linestyle="none", label="тест"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    save(fig, "10_architectures.png")


def nested_architectures():
    """Подбор архитектуры во вложенной проверке на новых составах (10 блоков)."""
    a = read("arch_cv_scores")
    block = a.groupby(["group", "name", "repeat", "fold"], as_index=False).agg(
        rmse=("rmse", "mean"), inner=("inner_rmse", "first")
    )
    ridge = read("cv_scores")
    ridge = ridge[(ridge.split == "mix") & (ridge.features == "physical")]
    ridge = ridge[ridge.model == "ridge"].rmse.to_numpy()
    groups = [
        ("Ridge", ridge, COMPARE_COLOR["ridge"]),
        ("MLP, 1 слой, tanh\n(основная проверка)", None, COMPARE_COLOR["mlp"]),
        ("подбор: вся сетка", "all", COMPARE_COLOR["mlp_deep"]),
        ("подбор: 1 слой", "one_layer", COMPARE_COLOR["mlp_deep"]),
        ("подбор: 2–3 слоя", "multi_layer", COMPARE_COLOR["mlp_deep"]),
        ("подбор: только tanh", "tanh", "#257de0"),
        ("подбор: только ReLU", "relu", "#c04a8c"),
    ]
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    rng = np.random.default_rng(0)
    for position, (_, source, color) in enumerate(groups):
        if source is None:
            values = block[block.name == "mlp_tanh_1"].rmse.to_numpy()
        elif isinstance(source, str):
            values = block[
                (block.group == "selected") & (block.name == source)
            ].rmse.to_numpy()
        else:
            values = source
        left.scatter(
            position + rng.uniform(-0.12, 0.12, len(values)), values, color=color,
            alpha=0.55, s=22, zorder=3,
        )  # fmt: skip
        left.hlines(
            values.mean(), position - 0.3, position + 0.3, color=INK, linewidth=2
        )
    left.set_xticks(range(len(groups)), [g[0] for g in groups], rotation=30, ha="right")
    left.set(
        ylabel="RMSE на внешнем блоке, МПа", title="Новые составы: 10 внешних блоков"
    )
    arch = (
        block[block.group == "architecture"]
        .groupby("name")
        .agg(inner=("inner", "mean"), test=("rmse", "mean"))
    )
    colors = {"tanh": "#257de0", "relu": "#c04a8c"}
    marks = {1: "o", 2: "s", 3: "^"}
    for name, row in arch.iterrows():
        layers, activation = name.split("|")
        right.scatter(
            row.inner, row.test, color=colors[activation],
            marker=marks[len(layers.split("-"))], s=46, zorder=3,
        )  # fmt: skip
    low, high = arch.to_numpy().min() - 0.1, arch.to_numpy().max() + 0.1
    right.plot([low, high], [low, high], color=GREY, linewidth=0.8, zorder=1)
    handles = [
        Line2D([], [], color=colors[k], marker="o", linestyle="none", label=k)
        for k in colors
    ] + [
        Line2D([], [], color=GREY, marker=marks[n], linestyle="none", label=f"{n} сл.")
        for n in marks
    ]  # fmt: skip
    right.legend(handles=handles, ncols=2, loc="upper left")
    right.set(
        xlabel="RMSE внутренней проверки (среднее по 10 блокам), МПа",
        ylabel="RMSE на внешнем блоке (среднее по 10 блокам), МПа",
        title="18 архитектур: проверка и тест",
    )
    save(fig, "13_arch_cv.png")


def clusters(d):
    c = pd.read_csv(RES / "clusters.csv", index_col="mix")
    recipe, Z = cluster_stage.standardized(d)
    plane = PCA(2, random_state=0).fit(Z)
    xy = plane.transform(Z)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    palette = plt.get_cmap("tab10")
    panels = {"kmeans": "KMeans", "ward": "Ward", "dbscan": "DBSCAN"}
    for ax, (column, title) in zip(axes.flat, panels.items(), strict=False):
        labels = c[column].to_numpy()
        for label in np.unique(labels):
            keep = labels == label
            noise = label == -1
            ax.scatter(
                xy[keep, 0], xy[keep, 1], s=14, alpha=0.8,
                color=GREY if noise else palette(label % 10),
                marker="x" if noise else "o",
            )  # fmt: skip
        ax.set_title(title + (" (× — шум)" if column == "dbscan" else ""))
        ax.set_xlabel(f"PC1 ({100 * plane.explained_variance_ratio_[0]:.0f} %)")
        ax.set_ylabel(f"PC2 ({100 * plane.explained_variance_ratio_[1]:.0f} %)")
    k = c.ward.nunique()
    tree = linkage(Z, method="ward")
    dendrogram(
        tree, truncate_mode="lastp", p=k, ax=axes[1, 1], color_threshold=0,
        above_threshold_color=INK, show_leaf_counts=True,
    )  # fmt: skip
    axes[1, 1].set(title=f"Дендрограмма Ward ({k} верхних ветвей)", ylabel="расстояние")
    axes[1, 1].set_xlabel("ветвь (число составов)")
    save(fig, "11_clusters.png")


def age_laws():
    observed = read("age_observed")
    curves = read("age_models")
    laws = read("age_laws")
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [2, 1]},
    )
    ax = axes[0]
    rows = {
        ("physical", "ridge"): (COLOR["ridge"], "Ridge, физические"),
        ("physical", "mlp"): (COLOR["mlp"], "MLP, физические"),
        ("raw", "mlp"): ("#7aa6d8", "MLP, исходные"),
    }
    for (features, model), (color, label) in rows.items():
        part = curves[(curves.features == features) & (curves.model == model)]
        by_age = part.groupby("age")["median"]
        ax.plot(by_age.median().index, by_age.median(), color=color, label=label)
        if model == "mlp":
            ax.fill_between(
                by_age.min().index, by_age.min(), by_age.max(), color=color, alpha=0.15,
                linewidth=0,
            )  # fmt: skip
    keep = observed.n_mixes >= 10
    ax.errorbar(
        observed.age[keep], observed["median"][keep],
        yerr=[
            (observed["median"] - observed.q25)[keep],
            (observed.q75 - observed["median"])[keep],
        ],
        fmt="o", color=INK, capsize=3, label="измерено: медиана и квартили",
    )  # fmt: skip
    ax.axhline(1, color=GREY, linewidth=0.7)
    age_axis(ax)
    ax.set(
        xlabel="возраст, сутки (лог. шкала)",
        ylabel="прочность / прочность на 28 сутках",
    )
    ax.legend(loc="upper left")
    law_names = {"log": "a + b·ln t", "saturation": "S∞·t/(t+k)", "power": "a·tᵇ"}
    values = [laws[laws.law == name].rmse.dropna() for name in law_names]
    axes[1].boxplot(values, tick_labels=list(law_names.values()), showfliers=False)
    axes[1].set(
        title="Подгонка по составам", ylabel="RMSE по измеренным возрастам, МПа"
    )
    save(fig, "12_age_law.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = data.load()
    overview(d)
    cross_validation()
    parity(d)
    age_curves(d)
    residuals(d)
    regularisation()
    late_ages(d)
    trend_checks(d)
    compare_models()
    architectures()
    nested_architectures()
    clusters(d)
    age_laws()
    print(f"Готово: {FIG}")


if __name__ == "__main__":
    main()
