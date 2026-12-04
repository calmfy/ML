"""Графики по сохранённым результатам: python -m drive_factors.report"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from drive_factors import core, data  # noqa: E402
from drive_factors.run import ROOT, load_config  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "report" / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#8a8a8a"
HUES = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# 11 состояний: восемь цветов и круги, затем три цвета повторно с треугольниками.
# Для различения без цвета есть отдельные панели по состояниям.
STYLE = {i + 1: (HUES[i % 8], "o" if i < 8 else "^") for i in range(11)}
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#f0f0f0", "#ec4647"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#cfe2f8", "#0b3a73"])
PROBE_NAMES = {"knn": "5 соседей", "lda": "LDA", "forest": "случайный лес"}
SCALER_NAMES = {
    "standard": "z-масштаб",
    "robust": "медиана/IQR",
    "asinh": "asinh",
    "quantile": "квантильное",
}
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


def read(name):
    return pd.read_csv(RES / f"{name}.csv")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def correlation():
    C = np.load(RES / "correlation.npy")
    fig, ax = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
    ax.grid(False)
    im = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1)
    ticks = np.arange(0, 48, 6)
    ax.set_xticks(ticks, ticks + 1)
    ax.set_yticks(ticks, ticks + 1)
    for edge in (11.5, 23.5, 35.5):
        ax.axhline(edge, color="black", linewidth=0.6)
        ax.axvline(edge, color="black", linewidth=0.6)
    ax.set(xlabel="номер признака", ylabel="номер признака",
           title="Корреляции признаков (обучающая часть, z-масштаб)")  # fmt: skip
    fig.colorbar(im, ax=ax, label="r", shrink=0.8)
    save(fig, "01_correlation.png")


def variance_and_error():
    c = read("pca_curves")
    mean = c.groupby(["scaler", "k"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for name, color, style in zip(
        SCALER_NAMES, [BLUE, ORANGE, AQUA, YELLOW], ["-", "-", "--", ":"],
        strict=True,
    ):  # fmt: skip
        s = mean.loc[name]
        axes[0].plot(
            s.index, s.cumulative_variance_train, color=color,
            linestyle=style, linewidth=2, label=SCALER_NAMES[name],
        )  # fmt: skip
    for level in (0.90, 0.95, 0.99):
        axes[0].axhline(level, color=GREY, linewidth=0.7)
    axes[0].axvline(11, color=GREY, linestyle="--", linewidth=1)
    axes[0].text(11.5, 0.05, "k = 11", color=GREY)
    axes[0].set(
        xlabel="число компонент k", ylabel="суммарная доля дисперсии",
        title="Обучающая часть (линии: 90, 95, 99 %)", ylim=(0, 1.02),
    )  # fmt: skip
    axes[0].legend(loc="lower right")
    s = mean.loc["standard"].loc[:47]
    for ax, column, title in (
        (axes[1], "rel_error", "Относительная ошибка (чувствительна к выбросам)"),
        (axes[2], "median_row_error", "Медианная по строкам ошибка"),
    ):
        ax.plot(s.index, s[f"{column}_train"], color=BLUE, linewidth=2,
                label="обучение")  # fmt: skip
        ax.plot(s.index, s[f"{column}_test"], color=ORANGE, linewidth=2,
                linestyle="--", label="отложенная часть")  # fmt: skip
        ax.set(yscale="log", xlabel="число компонент k", title=title)
        ax.legend()
    axes[1].set_ylabel("Σ остатков² / Σ отклонений²")
    axes[2].set_ylabel("средний квадрат остатка")
    fig.suptitle("PCA: дисперсия и ошибка восстановления (среднее по 10 выборкам; "
                 "справа z-масштаб)")  # fmt: skip
    save(fig, "02_variance_reconstruction.png")


def eta_and_loadings():
    e = read("pca_eta").iloc[:15]
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    x = e.component.to_numpy()
    ax.bar(x - 0.2, e.eta2_state, 0.36, color=BLUE, label="состоянием (11)")
    ax.bar(x + 0.2, e.eta2_block, 0.36, color=ORANGE, label="номером блока (12)")
    ax.set_xticks(x)
    ax.set(xlabel="главная компонента", ylabel="доля дисперсии (η²)",
           title="Какую долю дисперсии компоненты объясняют группы строк")  # fmt: skip
    ax.legend()
    save(fig, "03_eta.png")

    L = pd.read_csv(RES / "pca_loadings.csv", index_col=0).iloc[:, :6]
    heatmap(L.T.to_numpy(), L.columns, "Нагрузки первых шести компонент PCA",
            "04_pca_loadings.png", list(range(1, 49)))  # fmt: skip


def heatmap(M, rows, title, name, features):
    limit = np.abs(M).max()
    fig, ax = plt.subplots(figsize=(12, 0.32 * len(rows) + 1.3), layout="constrained")
    ax.grid(False)
    im = ax.imshow(M, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(features)), features, rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows)), rows)
    ax.set(xlabel="номер признака", title=title)
    fig.colorbar(im, ax=ax, label="нагрузка")
    save(fig, name)


def limits(v):
    lo, hi = np.percentile(v, [0.5, 99.5])
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def scatter_states(ax, x, y, state, xlim=None, ylim=None):
    for k, (color, marker) in STYLE.items():
        m = state == k
        ax.scatter(x[m], y[m], s=13, color=color, marker=marker, alpha=0.75,
                   linewidth=0)  # fmt: skip
    if xlim:
        ax.set(xlim=xlim, ylim=ylim)


def state_legend(fig):
    handles = [
        Line2D([], [], color=c, marker=m, linestyle="", label=str(k))
        for k, (c, m) in STYLE.items()
    ]
    fig.legend(handles=handles, title="состояние", loc="outside right center")


def planes(main):
    e = read("embeddings")
    y = e.state.to_numpy()
    tx, ty = e[f"p{main}_pca0_x"], e[f"p{main}_pca0_y"]
    outside = int(
        (~(e.pc1.between(*limits(e.pc1)) & e.pc2.between(*limits(e.pc2)))).sum()
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    scatter_states(axes[0], e.pc1.to_numpy(), e.pc2.to_numpy(), y,
                   limits(e.pc1), limits(e.pc2))  # fmt: skip
    axes[0].set(xlabel="PC1", ylabel="PC2",
                title=f"PCA (точек за пределами осей: {outside})")  # fmt: skip
    scatter_states(axes[1], tx.to_numpy(), ty.to_numpy(), y)
    axes[1].set(xlabel="t-SNE 1", ylabel="t-SNE 2",
                title=f"t-SNE после PCA, perplexity = {main}")  # fmt: skip
    state_legend(fig)
    fig.suptitle(
        f"{len(e)} отложенных строк; цвет и форма маркера обозначают состояние"
    )
    save(fig, "05_planes_state.png")

    for name, x, v, title, lim in (
        ("06_pca_by_state.png", e.pc1, e.pc2, "Плоскость PCA", True),
        ("07_tsne_by_state.png", tx, ty, "Плоскость t-SNE", False),
    ):
        fig, axes = plt.subplots(3, 4, figsize=(11, 8), sharex=True, sharey=True,
                                 layout="constrained")  # fmt: skip
        for k, ax in zip(range(1, 12), axes.flat, strict=False):
            ax.scatter(x, v, s=5, color="#d0d0d0", linewidth=0)
            ax.scatter(x[y == k], v[y == k], s=8, color=BLUE, linewidth=0)
            ax.set_title(f"состояние {k}")
        axes.flat[-1].axis("off")
        if lim:
            axes[0, 0].set(xlim=limits(x), ylim=limits(v))
        fig.suptitle(f"{title}: одно состояние в каждой панели")
        save(fig, name)


def tsne_checks(perplexities):
    e = read("embeddings")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), layout="constrained")
    for j, p in enumerate(perplexities):
        x, v = e[f"p{p}_pca0_x"].to_numpy(), e[f"p{p}_pca0_y"].to_numpy()
        scatter_states(axes[0, j], x, v, e.state.to_numpy())
        axes[0, j].set_title(f"perplexity = {p}: состояния")
        im = axes[1, j].scatter(x, v, c=e.block, cmap=SEQUENTIAL, s=9, linewidth=0)
        axes[1, j].set_title(f"perplexity = {p}: номер блока")
    fig.colorbar(im, ax=axes[1, :], label="номер блока", shrink=0.8)
    save(fig, "08_tsne_perplexity_block.png")


def information():
    i = read("information")
    sup = read("supervised").groupby("probe").accuracy.mean()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True,
                             layout="constrained")  # fmt: skip
    for ax, name in zip(axes, core.PROBES, strict=True):
        s = i[(i.probe == name) & (i.space == "pca")].groupby("k").accuracy
        mean, std = s.mean(), s.std()
        ax.fill_between(mean.index, mean - std, mean + std, color=BLUE, alpha=0.2)
        ax.plot(mean.index, mean, color=BLUE, marker="o", markersize=4,
                label="первые k компонент PCA")  # fmt: skip
        full = i[(i.probe == name) & (i.space == "features")].accuracy.mean()
        ax.axhline(full, color=ORANGE, linestyle="--",
                   label="48 исходных признаков")  # fmt: skip
        ax.plot([10], [sup[name]], "D", color=AQUA, markersize=8,
                label="LDA-проекция, 10 (с метками)")  # fmt: skip
        ax.axhline(1 / 11, color=GREY, linewidth=0.8)
        ax.set(title=PROBE_NAMES[name], xlabel="размерность", ylim=(0, 1.03))
    axes[0].set_ylabel("точность на отложенной части")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 0.1))
    save(fig, "09_information.png")


def unseen():
    u = read("unseen_block")
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), sharex=True, sharey=True,
                             layout="constrained")  # fmt: skip
    for row, (space, label) in enumerate(
        (("features", "48 признаков"), ("pca95", "PCA, 95 %"))
    ):
        for ax, name in zip(axes[row], core.PROBES, strict=True):
            s = u[(u.space == space) & (u.probe == name)]
            w = s.pivot(index="held", columns="kind", values="accuracy")
            ax.vlines(w.index, w.block, w.random, color="#d0d0d0")
            ax.plot(w.index, w.random, "s", color=BLUE, label="случайное разбиение")
            ax.plot(w.index, w.block, "o", color=ORANGE, label="новый блок")
            ax.set(title=f"{PROBE_NAMES[name]}, {label}", ylim=(0.3, 1.03))
            ax.set_xticks(range(1, 13))
        axes[row, 0].set_ylabel("точность")
    for ax in axes[1]:
        ax.set_xlabel("отложенный блок")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save(fig, "10_unseen_block.png")


def confusion():
    p = read("state_pairs")
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#0b3a73"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, (space, title) in zip(
        axes,
        (("pc2", "PC1–PC2"), ("pca95", "PCA, 95 % дисперсии"),
         ("features", "48 признаков")),
        strict=True,
    ):  # fmt: skip
        m = p[p.space == space].groupby(["true", "pred"]).share.mean().unstack()
        ax.grid(False)
        ax.imshow(100 * m, cmap=cmap, vmin=0, vmax=100)
        for i in range(11):
            for j in range(11):
                v = 100 * m.iloc[i, j]
                if v >= 5:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 50 else "black")  # fmt: skip
        ax.set_xticks(range(11), range(1, 12))
        ax.set_yticks(range(11), range(1, 12))
        ax.set(title=title, xlabel="предсказано", ylabel="истинное состояние")
    fig.suptitle("5 ближайших соседей: доли предсказаний, % (клетки ≥ 5 %)")
    save(fig, "11_confusion.png")


def factor_analysis():
    s = read("fa_selection")
    d = read("fa_dedup")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    q = s[s.scaler == "quantile"]
    axes[0].plot(q.n_factors, q.loglik_test_median, color=BLUE, marker="o",
                 markersize=3, label="FA")  # fmt: skip
    axes[0].plot(q.n_factors, q.ppca_test_median, color=ORANGE, marker="s",
                 markersize=3, label="вероятностный PCA")  # fmt: skip
    axes[0].set(title="48 признаков, квантильное преобразование",
                ylabel="медиана log L на отложенной части")  # fmt: skip
    axes[0].legend()
    for name, color in (("standard", BLUE), ("quantile", ORANGE)):
        t = s[s.scaler == name]
        label = f"48 признаков, {SCALER_NAMES[name]}"
        axes[1].plot(t.n_factors, t.n_heywood, color=color, marker="o",
                     markersize=3, label=label)  # fmt: skip
    axes[1].plot(d.n_factors, d.n_heywood, color=AQUA, marker="s", markersize=4,
                 label="31 признак без дублей")  # fmt: skip
    axes[1].set(title="Вырожденные уникальности (< 0.005)", ylabel="число признаков")
    axes[1].legend()
    axes[2].plot(d.n_factors, d.loglik_test_median, color=AQUA, marker="s",
                 markersize=4)  # fmt: skip
    axes[2].set(title="31 признак без дублей", ylabel="медиана log L")
    for ax in axes:
        ax.set_xlabel("число факторов")
    save(fig, "12_fa_selection.png")

    for file, title, name in (
        ("fa_dedup_loadings", "FA без почти совпадающих признаков (varimax)",
         "13_fa_loadings_dedup.png"),
        ("fa_loadings_quantile",
         "FA на 48 признаках по заранее заданному правилу (вырожденное решение)",
         "14_fa_loadings_48.png"),
    ):  # fmt: skip
        L = read(file)
        cols = [c for c in L.columns if c.startswith("F")]
        heatmap(L[cols].T.to_numpy(), cols, title, name,
                [int(f[1:]) for f in L.feature])  # fmt: skip


def clustering():
    k = read("kmeans")
    r = read("kmeans_repeats")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    sil = r.groupby("k").silhouette
    axes[0].fill_between(sil.min().index, sil.min(), sil.max(), color=BLUE,
                         alpha=0.2, label="мин–макс, 10 выборок")  # fmt: skip
    axes[0].plot(sil.median().index, sil.median(), color=BLUE, label="медиана")
    axes[0].plot(k.k, k.silhouette, color=ORANGE, marker="o", markersize=3,
                 label="основная выборка")  # fmt: skip
    axes[0].set(title="Силуэт (без меток; ось обрезана)", ylim=(0.1, 0.25))
    axes[0].legend()
    axes[1].plot(k.k, k.stability_ari_median, color=BLUE, label="медиана")
    axes[1].plot(k.k, k.stability_ari_q10, color=ORANGE, linestyle="--",
                 label="10-й перцентиль")  # fmt: skip
    axes[1].set(title="Устойчивость (ARI на 80 % строк)", ylim=(0, 1.02))
    axes[1].legend()
    axes[2].plot(k.k, k.ari_state, color=BLUE, marker="o", markersize=3,
                 label="с состояниями")  # fmt: skip
    axes[2].plot(k.k, k.ari_block, color=ORANGE, marker="s", markersize=3,
                 label="с номерами блоков")  # fmt: skip
    axes[2].set(title="Внешнее сравнение (ARI)", ylim=(-0.02, 1))
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("число кластеров K")
        ax.axvline(11, color=GREY, linestyle=":", linewidth=1)
    save(fig, "15_kmeans.png")


def alt_clustering():
    """DBSCAN, иерархическая кластеризация и согласие моделей (post hoc)."""
    scan = read("dbscan_scan")
    kd = read("dbscan_kdist")
    pts = read("dbscan_points")
    chosen = read("dbscan_chosen").iloc[0]
    m = int(chosen.min_samples)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    axes[0].plot(kd.frac, kd[f"m{m}"], color=BLUE, linewidth=1.2)
    axes[0].axhline(chosen.eps, color=ORANGE, linestyle="--", linewidth=1,
                    label=f"выбранный eps = {chosen.eps:.2f}")
    axes[0].set(xlabel="доля точек", ylabel=f"{m}-е расстояние до соседа",
                title="Кривая k-distance (min_samples = 10/20/40)")
    axes[0].legend(loc="upper left")
    for ms, color in zip((10, 20, 40), [BLUE, ORANGE, AQUA], strict=True):
        s = scan[scan.min_samples == ms]
        axes[1].plot(s.eps, s.noise_share, color=color, linewidth=1.2,
                     label=f"шум, m = {ms}")
    axes[1].plot(s.eps, s.n_clusters / 25, color=GREY, linestyle=":",
                 linewidth=1.2, label="число кластеров / 25, m = 10")
    axes[1].axvline(chosen.eps, color=ORANGE, linestyle="--", linewidth=1)
    axes[1].set(xlabel="eps", ylabel="доля шума", title="Сканирование eps")
    axes[1].legend(loc="center right")
    s = scan[(scan.min_samples == m) & scan.silhouette.notna()]
    axes[2].plot(s.eps, s.silhouette, color=BLUE, marker="o", markersize=3,
                 label="силуэт (не-шум)")
    axes[2].plot(s.eps, s.ari_state, color=ORANGE, marker="s", markersize=3,
                 label="ARI: состояния")
    axes[2].plot(s.eps, s.ari_block, color=AQUA, marker="^", markersize=3,
                 label="ARI: блоки")
    axes[2].axvline(chosen.eps, color=ORANGE, linestyle="--", linewidth=1)
    axes[2].set(xlabel="eps", title=f"min_samples = {m}", ylim=(-0.02, 0.4))
    axes[2].legend(loc="upper right")
    fig.suptitle("DBSCAN после PCA 95 %: шум растёт быстрее, чем число кластеров")
    save(fig, "16_dbscan.png")

    # Шум на плоскости PC1–PC2 и его состав.
    noise = pts.dbscan == -1
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    axes[0].scatter(pts.pc1[~noise], pts.pc2[~noise], s=10, color="#c9c9c9",
                    linewidth=0, label="кластеры")
    axes[0].scatter(pts.pc1[noise], pts.pc2[noise], s=14, color="#ec4647",
                    marker="x", linewidth=0.8, label="шум")
    axes[0].set(xlabel="PC1", ylabel="PC2",
                title=f"Шум DBSCAN: {noise.sum()} из {len(pts)} точек")
    axes[0].legend(loc="upper right")
    share = pts.assign(n=noise).groupby("state").n.mean()
    axes[1].bar(share.index, 100 * share, color=BLUE)
    axes[1].set(xlabel="состояние", ylabel="доля шума, %",
                title="Доля шума по состояниям")
    fig.suptitle("Что оказалось шумом: редкие условия и хорошо отделяемые состояния")
    save(fig, "17_dbscan_noise.png")

    hier = read("hierarchical")
    km = read("kmeans").set_index("k")
    lk = read("hierarchical_linkages")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    axes[0].plot(hier.k, hier.silhouette, color=BLUE, marker="o", markersize=3,
                 label="Ward")
    axes[0].plot(km.index, km.silhouette, color=ORANGE, linestyle="--",
                 linewidth=1, label="KMeans (для сравнения)")
    axes[0].set(title="Силуэт", ylim=(0.1, 0.25))
    axes[0].legend()
    axes[1].plot(hier.k, hier.ari_state, color=BLUE, marker="o", markersize=3,
                 label="состояния")
    axes[1].plot(hier.k, hier.ari_block, color=ORANGE, marker="s", markersize=3,
                 label="блоки")
    axes[1].set(title="ARI разметки Ward", ylim=(-0.02, 0.6))
    axes[1].legend()
    x = np.arange(len(lk))
    axes[2].bar(x - 0.2, lk.silhouette, 0.36, color=BLUE, label="силуэт")
    axes[2].bar(x + 0.2, lk.ari_state, 0.36, color=ORANGE, label="ARI: состояния")
    axes[2].set_xticks(x, lk.linkage)
    axes[2].set_xlabel("связка (k = 11)")
    for i, r in enumerate(lk.itertuples()):
        axes[2].text(i + 0.2, r.ari_state + 0.004, f"коф. {r.cophenetic:.2f}",
                     ha="center", fontsize=7)
    axes[2].set(title="Связки; подписи — кофенетическая корреляция", ylim=(0, 0.28))
    axes[2].legend()
    for ax in axes[:2]:
        ax.set_xlabel("число кластеров k")
        ax.axvline(11, color=GREY, linestyle=":", linewidth=1)
    save(fig, "18_hierarchical.png")

    labels = read("consensus_labels")
    states_agr = read("consensus_states")
    groups = read("consensus_groups")
    pairwise = read("consensus_pairwise")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    big = groups[groups["size"] >= 10].sort_values("size", ascending=False)
    cmap = LinearSegmentedColormap.from_list(
        "grp", ["#d0d0d0"] + HUES[: max(2, len(big))]
    )
    color_of = dict(zip(big["group"], range(1, len(big) + 1), strict=True))
    color_id = labels.consensus_group.map(color_of).fillna(0)
    axes[0].scatter(labels.pc1, labels.pc2, s=10, c=color_id, cmap=cmap,
                    vmin=0, vmax=len(big), linewidth=0)
    axes[0].set(xlabel="PC1", ylabel="PC2",
                title=f"Группы согласия ({len(big)} крупных; «+» — чистые)")
    pure = big[big.share_top_state == 1.0]
    for r in pure.itertuples():
        part = labels[labels.consensus_group == r.group]
        axes[0].scatter(part.pc1.mean(), part.pc2.mean(), marker="+", s=90,
                        color="black", linewidth=1.2)
    axes[1].bar(states_agr.state, 100 * states_agr.share_united_all3, color=BLUE)
    axes[1].axhline(100 * states_agr.share_united_all3.mean(), color=GREY,
                    linestyle="--", linewidth=1)
    axes[1].set(xlabel="состояние", ylabel="%",
                title="Доля пар состояния, объединённых всеми тремя моделями")
    names = ["kmeans", "dbscan", "ward"]
    M = np.eye(3)
    for r in pairwise.itertuples():
        i, j = names.index(r.first), names.index(r.second)
        M[i, j] = M[j, i] = r.ari
    axes[2].grid(False)
    im = axes[2].imshow(M, cmap=SEQUENTIAL, vmin=0, vmax=1)
    axes[2].set_xticks(range(3), names)
    axes[2].set_yticks(range(3), names)
    for i in range(3):
        for j in range(3):
            axes[2].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                         color="white" if M[i, j] > 0.5 else "black")
    axes[2].set_title("ARI между разметками (не-шум)")
    fig.colorbar(im, ax=axes[2], shrink=0.8, label="ARI")
    fig.suptitle("Согласие KMeans (k = 11), DBSCAN и Ward (k = 11)")
    save(fig, "19_consensus.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "main.toml")
    assert data.N_CLASSES == len(STYLE)
    correlation()
    variance_and_error()
    eta_and_loadings()
    planes(cfg["tsne"]["main_perplexity"])
    tsne_checks(cfg["tsne"]["perplexities"])
    information()
    unseen()
    confusion()
    factor_analysis()
    clustering()
    alt_clustering()
    print(f"Готово: {FIG}")


if __name__ == "__main__":
    main()
