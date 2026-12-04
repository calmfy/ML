"""Сборка отчёта из шаблона и таблиц результатов: python -m drive_factors.assemble"""

import re

import numpy as np
import pandas as pd

from drive_factors import data
from drive_factors.run import ROOT

RES, REPORT = ROOT / "results", ROOT / "report"
PROBES = ["knn", "lda", "forest"]
PROBE_HEAD = ["kNN", "LDA", "лес"]
SCALERS = {
    "standard": "z-масштаб",
    "robust": "медиана/IQR",
    "asinh": "asinh",
    "quantile": "квантильное",
}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def reconstruction() -> str:
    c = read("pca_curves")
    m = c[c.scaler == "standard"].groupby("k").mean(numeric_only=True)
    rows = [
        [
            k,
            f"{r.cumulative_variance_train:.3f}",
            f"{r.rel_error_train:.4f}",
            f"{r.rel_error_test:.3f}",
            f"{r.median_row_error_train:.4f}",
            f"{r.median_row_error_test:.4f}",
        ]
        for k in (2, 5, 11, 15, 20, 25, 30)
        for r in [m.loc[k]]
    ]
    return table(
        [
            "k",
            "доля дисперсии (обуч.)",
            "отн. ошибка, обуч.",
            "отн. ошибка, отлож.",
            "медианная, обуч.",
            "медианная, отлож.",
        ],
        rows,
    )


def components() -> str:
    c = read("pca_components")
    rows = []
    for key, name in SCALERS.items():
        t = c[c.scaler == key]
        cells = [
            f"{t[col].median():g} ({t[col].min()}–{t[col].max()})"
            for col in ("k_90", "k_95", "k_99", "k_parallel")
        ]
        rows.append([name, *cells])
    return table(
        ["масштабирование", "90 %", "95 %", "99 %", "параллельный анализ"], rows
    )


def eta() -> str:
    e = read("pca_eta").head(5)
    rows = [
        [
            f"PC{int(r.component)}",
            f"{r.variance_ratio:.3f}",
            f"{r.eta2_state:.3f}",
            f"{r.eta2_block:.3f}",
        ]
        for r in e.itertuples()
    ]
    return table(["компонента", "доля дисперсии", "η² состояния", "η² блока"], rows)


def accuracy() -> str:
    i = read("information")
    full = i[i.space == "features"].groupby("probe").accuracy.mean()
    pca = i[i.space == "pca"].groupby(["k", "probe"]).accuracy.mean()
    rows = [
        [f"PCA, k = {k}", *[f"{pca[k, p]:.3f}" for p in PROBES]]
        for k in (2, 5, 11, 20, 25, 40, 48)
    ]
    rows.append(["48 признаков", *[f"{full[p]:.3f}" for p in PROBES]])
    fa = read("fa_information")
    for key in ("standard", "quantile"):
        t = fa[fa.scaler == key].set_index("probe")
        rows.append(
            [
                f"оценки FA, {t.k.iloc[0]} фактора, {SCALERS[key]} (одна выборка)",
                *[f"{t.accuracy[p]:.3f}" for p in PROBES],
            ]
        )
    return table(["представление", *PROBE_HEAD], rows)


def scalers() -> str:
    i = read("information")
    rows = []
    for key, name in SCALERS.items():
        suffix = "" if key == "standard" else f":{key}"
        full = i[i.space == f"features{suffix}"].groupby("probe").accuracy.mean()
        rows.append([name, "48 признаков", *[f"{full[p]:.3f}" for p in PROBES]])
        if key == "standard":
            continue
        t = i[i.space == f"pca95{suffix}"]
        pca = t.groupby("probe").accuracy.mean()
        low, high = t.k.min(), t.k.max()
        span = f"{low}" if low == high else f"{low}–{high}"
        label = f"PCA 95 % (k = {span})"
        rows.append([name, label, *[f"{pca[p]:.3f}" for p in PROBES]])
    return table(["масштабирование", "представление", *PROBE_HEAD], rows)


def supervised() -> str:
    s = read("supervised").groupby("probe").accuracy.mean()
    i = read("information")
    pca = i[(i.space == "pca") & (i.k == 10)].groupby("probe").accuracy.mean()
    rows = [
        ["LDA-проекция, 10 (с метками)", *[f"{s[p]:.3f}" for p in PROBES]],
        ["PCA, 10", *[f"{pca[p]:.3f}" for p in PROBES]],
    ]
    return table(["представление", *PROBE_HEAD], rows)


def blocks() -> str:
    u = read("unseen_block")
    m = u.groupby(["space", "probe", "kind"]).accuracy.mean()
    low = u.groupby(["space", "probe", "kind"]).accuracy.min()
    high = u.groupby(["space", "probe", "kind"]).accuracy.max()
    rows = []
    for space, label in (("features", "48 признаков"), ("pca95", "PCA 95 %")):
        for probe, head in zip(PROBES, PROBE_HEAD, strict=True):
            key = (space, probe, "block")
            random = m[space, probe, "random"]
            rows.append(
                [
                    label,
                    head,
                    f"{random:.3f}",
                    f"{m[key]:.3f} ({low[key]:.3f}–{high[key]:.3f})",
                    f"{100 * (m[key] - random):+.1f}",
                ]
            )
    return table(
        [
            "представление",
            "метод",
            "случайное",
            "новый блок (мин–макс)",
            "разница, п. п.",
        ],
        rows,
    )


def block_errors() -> dict[str, str]:
    u = read("unseen_block")
    t = u[(u.space == "features") & (u.probe == "knn")]
    t = t.set_index(["held", "kind"]).median_row_error_k95
    return {
        "block1_error": f"{t[1, 'block']:.3f}",
        "block1_random": f"{t[1, 'random']:.3f}",
        "block12_error": f"{t[12, 'block']:.3f}",
        "block12_random": f"{t[12, 'random']:.3f}",
    }


def embeddings() -> str:
    m = read("embedding_metrics")
    rows = []
    for r in m[m.embedding != "tsne"].itertuples():
        name = "PCA, 2 компоненты" if r.embedding == "pca2" else "после PCA (вход)"
        rows.append(
            [
                name,
                f"{r.purity_state:.3f}",
                f"{r.purity_block:.3f}",
                f"{r.trustworthiness:.3f}",
            ]
        )
    t = m[m.embedding == "tsne"].groupby("perplexity")
    for perplexity, g in t:
        cells = [
            f"{g[c].mean():.3f}"
            for c in ("purity_state", "purity_block", "trustworthiness")
        ]
        rows.append([f"t-SNE, perplexity {perplexity:g} (4 запуска)", *cells])
    return table(
        [
            "пространство",
            "чистота: состояние",
            "чистота: блок",
            "trustworthiness",
        ],
        rows,
    )


def overlap() -> str:
    t = read("tsne_overlap").groupby("perplexity").neighbour_overlap.mean()
    return ", ".join(f"perplexity {p} — {v:.2f}" for p, v in t.items())


def pair_shares(space: str) -> dict[tuple[int, int], float]:
    s = read("state_pairs")
    m = s[s.space == space].groupby(["true", "pred"]).share.mean()
    return {
        (i, j): 50 * (m[i, j] + m[j, i])
        for i in range(1, data.N_CLASSES + 1)
        for j in range(i + 1, data.N_CLASSES + 1)
    }


def pairs() -> str:
    columns = []
    for space in ("pc2", "pca95", "features"):
        values = pair_shares(space)
        top = sorted(values, key=values.get, reverse=True)[:6]
        columns.append([f"{i}–{j}: {values[i, j]:.1f}" for i, j in top])
    rows = [[n + 1, *cells] for n, cells in enumerate(zip(*columns, strict=True))]
    return table(["место", "PC1–PC2", "PCA 95 %", "48 признаков"], rows)


def recall(state: int) -> str:
    s = read("state_pairs")
    t = s[(s["true"] == state) & (s.pred == state)]
    values = t[t.space.isin(["pc2", "pca95", "features"])]
    m = values.groupby("space").share.mean() * 100
    return f"{m.min():.0f}–{m.max():.0f}"


def factor_analysis() -> dict[str, str]:
    chosen = read("fa_chosen")
    rows = [
        [
            SCALERS[r.scaler],
            r.n_factors,
            f"{r.n_heywood} из 48",
            f"{r.median_communality:.3f}",
            "да" if r.converged else "нет",
        ]
        for r in chosen.itertuples()
    ]
    selection = read("fa_selection")
    quantile = selection[selection.scaler == "quantile"]
    best_mean = quantile.loc[quantile.loglik_test_mean.idxmax(), "n_factors"]
    stability = []
    sets = [
        (f"48 признаков, {SCALERS[k]}", g)
        for k, g in read("fa_stability").groupby("scaler", sort=False)
    ]
    sets.append(("без дублей, квантильное (post hoc)", read("fa_dedup_stability")))
    for name, g in sets:
        x = g.congruence
        stability.append(
            [
                name,
                f"{x.median():.3f}",
                f"{(x > 0.95).mean():.0%}",
                f"{(x < 0.85).mean():.0%}",
                f"{x.min():.2f}",
            ]
        )
    loadings = read("fa_dedup_loadings")
    names = [c for c in loadings.columns if c.startswith("F")]
    factors = []
    for name in names:
        strong = loadings[loadings[name].abs() > 0.45]
        strong = strong.sort_values(name, key=np.abs, ascending=False)
        text = ", ".join(
            f"{f} ({v:+.2f})" for f, v in zip(strong.feature, strong[name], strict=True)
        )
        factors.append([name, text])
    return {
        "table_fa": table(
            [
                "масштабирование",
                "выбрано факторов",
                "случаи Хейвуда",
                "медианная общность",
                "сошёлся",
            ],
            rows,
        ),
        "heywood_one": str(selection[selection.n_factors == 1].n_heywood.min()),
        "fa_mean_argmax": str(best_mean),
        "table_fa_stability": table(
            ["модель", "медиана", "доля > 0.95", "доля < 0.85", "минимум"],
            stability,
        ),
        "dedup_features": str(len(loadings)),
        "dedup_factors": str(len(names)),
        "dedup_heywood": str((loadings.uniqueness < 0.005).sum()),
        "dedup_communality": f"{(1 - loadings.uniqueness).median():.2f}",
        "table_factors": table(
            ["фактор", "признаки с нагрузкой больше 0.45 по модулю"], factors
        ),
    }


def kmeans() -> dict[str, str]:
    k = read("kmeans").set_index("k")
    rows = [
        [
            n,
            f"{r.silhouette:.3f}",
            f"{r.stability_ari_median:.2f}",
            int(r.smallest_cluster),
            f"{r.ari_state:.3f}",
            f"{r.ari_block:.3f}",
        ]
        for n in (2, 3, 5, 8, 11, 14, 20, 25)
        for r in [k.loc[n]]
    ]
    repeats = read("kmeans_repeats")
    best = repeats.loc[repeats.groupby("seed").silhouette.idxmax()]
    return {
        "table_kmeans": table(
            [
                "K",
                "силуэт",
                "устойчивость",
                "мин. кластер",
                "ARI: состояния",
                "ARI: блоки",
            ],
            rows,
        ),
        "k_repeats": ", ".join(str(v) for v in best.k),
        "k11": str((best.k == 11).sum()),
    }


def alt_cluster() -> dict[str, str]:
    chosen = read("dbscan_chosen").iloc[0]
    pts = read("dbscan_points")
    noise = pts.dbscan == -1

    hier = read("hierarchical").set_index("k")
    km = read("kmeans").set_index("k")
    rows = []
    for k in (3, 8, 11, 12, 14, 20, 25):
        h, m = hier.loc[k], km.loc[k]
        rows.append(
            [
                k,
                f"{h.silhouette:.3f}",
                f"{m.silhouette:.3f}",
                f"{h.ari_state:.3f}",
                f"{m.ari_state:.3f}",
                f"{h.ari_block:.3f}",
                f"{m.ari_block:.3f}",
            ]
        )
    table_hier = table(
        [
            "k",
            "силуэт Ward",
            "силуэт KMeans",
            "ARI сост. Ward",
            "ARI сост. KMeans",
            "ARI блок Ward",
            "ARI блок KMeans",
        ],
        rows,
    )
    lk = read("hierarchical_linkages")
    table_linkages = table(
        ["связка", "силуэт", "ARI: состояния", "ARI: блоки", "кофенетическая"],
        [
            [
                r.linkage,
                f"{r.silhouette:.3f}",
                f"{r.ari_state:.3f}",
                f"{r.ari_block:.3f}",
                f"{r.cophenetic:.3f}",
            ]
            for r in lk.itertuples()
        ],
    )
    share = pts.assign(n=noise).groupby("state").n.mean().sort_index()
    table_noise = table(
        ["состояние", "строк", "доля шума"],
        [[int(s), int((noise & (pts.state == s)).sum()), f"{100 * v:.0f} %"] for s, v in share.items()],
    )
    pairwise = read("consensus_pairwise")
    table_pairwise = table(
        ["модель 1", "модель 2", "ARI", "NMI"],
        [[r.first, r.second, f"{r.ari:.3f}", f"{r.nmi:.3f}"] for r in pairwise.itertuples()],
    )
    summary = read("consensus_summary").iloc[0]
    groups = read("consensus_groups")
    covered = int(groups["size"].sum())
    labels = read("consensus_labels")
    states = read("consensus_states")
    united = ", ".join(
        f"{int(r.state)}: {100 * r.share_united_all3:.0f} %" for r in states.itertuples()
    )
    pure = groups[groups.share_top_state == 1.0]
    pure_text = (
        f"{len(pure)} групп по {pure['size'].min()}–{pure['size'].max()} строк"
        f" (состояния {', '.join(map(str, sorted(pure.top_state.unique())))})"
        if len(pure)
        else "нет"
    )
    big = groups.sort_values("size", ascending=False).head(10)
    table_groups = table(
        ["группа", "размер", "топ-состояние", "его доля", "топ-блок", "его доля"],
        [
            [
                int(r.group),
                int(r.size),
                int(r.top_state),
                f"{100 * r.share_top_state:.0f} %",
                int(r.top_block),
                f"{100 * r.share_top_block:.0f} %",
            ]
            for r in big.itertuples()
        ],
    )
    return {
        "dbscan_min_samples": str(int(chosen.min_samples)),
        "dbscan_eps": f"{chosen.eps:.2f}",
        "dbscan_q": f"{100 * chosen.q_eps:.0f}-й",
        "dbscan_clusters": str(int(chosen.n_clusters)),
        "dbscan_noise": f"{chosen.noise_share:.0%}",
        "dbscan_silhouette": f"{chosen.silhouette:.3f}",
        "dbscan_ari_state": f"{chosen.ari_state:.3f}",
        "dbscan_ari_block": f"{chosen.ari_block:.3f}",
        "noise_z": f"{pts.z_extreme[noise].mean():.1f}",
        "core_z": f"{pts.z_extreme[~noise].mean():.1f}",
        "noise_dist": f"{pts.dist_nearest_nonnoise[noise].mean():.1f}",
        "table_noise_state": table_noise,
        "noise_state11": f"{100 * share[11]:.0f} %",
        "noise_state7": f"{100 * share[7]:.0f} %",
        "table_hier": table_hier,
        "table_linkages": table_linkages,
        "table_pairwise": table_pairwise,
        "share_pairs_all3": f"{summary.share_pairs_all3:.1%}",
        "n_groups": str(len(groups)),
        "n_groups_covered": str(covered),
        "united_states": united,
        "pure_groups": pure_text,
        "table_groups": table_groups,
    }


def values() -> dict[str, str]:
    corr = np.load(RES / "correlation.npy")
    return {
        "data_sha256": data.SHA256,
        "n_pairs": str((np.abs(np.triu(corr, 1)) > 0.98).sum()),
        "table_recon": reconstruction(),
        "table_components": components(),
        "table_eta": eta(),
        "table_accuracy": accuracy(),
        "table_scalers": scalers(),
        "table_supervised": supervised(),
        "table_blocks": blocks(),
        "n_pca": str(read("embedding_metrics").n_pca.iloc[0]),
        "table_embed": embeddings(),
        "overlap": overlap(),
        "table_pairs": pairs(),
        "recall7": recall(7),
        **block_errors(),
        **factor_analysis(),
        **kmeans(),
        **alt_cluster(),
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
