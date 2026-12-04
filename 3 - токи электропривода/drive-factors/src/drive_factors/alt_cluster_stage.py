"""DBSCAN, иерархическая кластеризация и согласие моделей (post hoc).

Добавлено после просмотра результатов KMeans по замечанию: посмотреть DBSCAN и
иерархический анализ, выяснить, что оказывается шумом, и какие элементы все
модели объединяют в один кластер.

Все модели обучаются на той же выборке и в том же представлении, что и основной
KMeans: 1199 обучающих строк (109 на состояние), проекция PCA 95 %.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from drive_factors import core, data
from drive_factors.embed_stage import prepare

NOISE = -1


def sample_space(d, cfg):
    """Та же выборка и представление, что в embed_stage.kmeans (seed 0)."""
    train, _, project, k95 = prepare(d, cfg)
    rng = np.random.default_rng(cfg["seed"] + 2)
    rows = data.stratified(train, d.state, cfg["n_cluster"], rng)
    return rows, project(rows), k95


def scan_dbscan(P, y, block, acfg, out):
    """Сетка eps × min_samples: качество, доля шума, число кластеров.

    Силуэт и сравнение с метками считаются на не-шумовых точках; ARI/NMI «всех
    точек» дополнительно считает шум отдельным кластером.
    """
    rows, kdists = [], {}
    for m in acfg["min_samples"]:
        nn = NearestNeighbors(n_neighbors=m).fit(P)
        dist = np.sort(nn.kneighbors(P)[0][:, -1])
        kdists[m] = dist
        for q in np.linspace(acfg["q_min"], acfg["q_max"], acfg["eps_points"]):
            eps = float(np.quantile(dist, q))
            labels = DBSCAN(eps=eps, min_samples=m).fit_predict(P)
            inside = labels != NOISE
            n_clusters = len(set(labels[inside].tolist()))
            row = {
                "min_samples": m,
                "q_eps": q,
                "eps": eps,
                "noise_share": float((~inside).mean()),
                "n_clusters": n_clusters,
            }
            if n_clusters >= 2 and inside.sum() > n_clusters:
                row["silhouette"] = silhouette_score(P[inside], labels[inside])
                row["ari_state"] = adjusted_rand_score(y[inside], labels[inside])
                row["nmi_state"] = normalized_mutual_info_score(y[inside], labels[inside])
                row["ari_block"] = adjusted_rand_score(block[inside], labels[inside])
                row["nmi_block"] = normalized_mutual_info_score(
                    block[inside], labels[inside]
                )
                row["ari_state_all"] = adjusted_rand_score(y, labels)
                row["ari_block_all"] = adjusted_rand_score(block, labels)
            rows.append(row)
        print(f"  DBSCAN, min_samples = {m}", flush=True)
    frame = pd.DataFrame(rows)
    ok = frame.dropna(subset=["silhouette"])
    # Рабочая точка: максимум силуэта при содержательном числе кластеров
    # (не дегенеративное деление на 2) и умеренной доле шума.
    ok = ok[(ok.noise_share <= acfg["noise_max"]) & (ok.n_clusters >= acfg["clusters_min"])]
    if ok.empty:
        ok = frame.dropna(subset=["silhouette"])
    chosen = ok.loc[ok.silhouette.idxmax()]
    chosen.to_frame().T.to_csv(out / "dbscan_chosen.csv", index=False)
    return frame, kdists, chosen


def dbscan(d, cfg, out, P, y, block, rows):
    acfg = cfg["altcluster"]
    frame, kdists, chosen = scan_dbscan(P, y, block, acfg, out)
    frame.to_csv(out / "dbscan_scan.csv", index=False)
    kd = pd.DataFrame(
        {f"m{m}": kdists[m] for m in acfg["min_samples"]}
        | {"frac": np.linspace(0, 1, len(P))}
    )
    kd.to_csv(out / "dbscan_kdist.csv", index=False)
    labels = DBSCAN(
        eps=float(chosen.eps), min_samples=int(chosen.min_samples)
    ).fit_predict(P)
    pd.DataFrame({"state": y, "block": block, "dbscan": labels}).to_csv(
        out / "dbscan_labels.csv", index=False
    )

    # Что является шумом: расстояние до ближайшей не-шумовой точки и экстремальность
    # в исходных 48 признаках (z по обучающей части).
    noise_mask = labels == NOISE
    dist_nearest = np.full(len(P), np.nan)
    if noise_mask.any() and (~noise_mask).any():
        nn = NearestNeighbors(n_neighbors=1).fit(P[~noise_mask])
        dist_nearest[noise_mask] = nn.kneighbors(P[noise_mask])[0][:, 0]
    train, _ = data.random_split(d, cfg["n_train"], cfg["n_test"], cfg["seed"])
    scaler = core.make_scaler("standard").fit(d.X[train])
    z_extreme = np.abs(scaler.transform(d.X[rows])).max(axis=1)
    pd.DataFrame(
        {
            "state": y,
            "block": block,
            "dbscan": labels,
            "dist_nearest_nonnoise": dist_nearest,
            "z_extreme": z_extreme,
            "pc1": P[:, 0],
            "pc2": P[:, 1],
        }
    ).to_csv(out / "dbscan_points.csv", index=False)
    return labels


def hierarchical(d, cfg, out, P, y, block):
    acfg = cfg["altcluster"]
    rows = []
    for k in range(cfg["cluster"]["k_min"], cfg["cluster"]["k_max"] + 1):
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(P)
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(P, labels),
                "ari_state": adjusted_rand_score(y, labels),
                "nmi_state": normalized_mutual_info_score(y, labels),
                "ari_block": adjusted_rand_score(block, labels),
                "nmi_block": normalized_mutual_info_score(block, labels),
                "smallest_cluster": int(np.bincount(labels).min()),
            }
        )
        print(f"  Ward, k = {k}", flush=True)
    pd.DataFrame(rows).to_csv(out / "hierarchical.csv", index=False)

    # Сравнение связок при k = 11 + кофенетическая корреляция.
    lk_rows, ward_Z = [], None
    for lk in acfg["linkages"]:
        labels = AgglomerativeClustering(n_clusters=11, linkage=lk).fit_predict(P)
        Z = linkage(P, method=lk)
        if lk == "ward":
            ward_Z = Z
        lk_rows.append(
            {
                "linkage": lk,
                "silhouette": silhouette_score(P, labels),
                "ari_state": adjusted_rand_score(y, labels),
                "nmi_state": normalized_mutual_info_score(y, labels),
                "ari_block": adjusted_rand_score(block, labels),
                "nmi_block": normalized_mutual_info_score(block, labels),
                "cophenetic": cophenet(Z, pdist(P))[0],
            }
        )
        if lk == "ward":
            ward_labels = labels
    pd.DataFrame(lk_rows).to_csv(out / "hierarchical_linkages.csv", index=False)
    pd.DataFrame({"state": y, "block": block, "ward11": ward_labels}).to_csv(
        out / "hierarchical_labels.csv", index=False
    )
    np.save(out / "hierarchical_ward_linkage.npy", ward_Z)
    return ward_labels


def consensus(d, cfg, out, P, y, block, dbscan_labels, ward_labels):
    """Какие элементы все модели объединили в один кластер.

    Модели: KMeans k = 11 (основной запуск), DBSCAN (рабочая точка),
    иерархический Ward k = 11. Шумовые точки DBSCAN в объединение не участвуют.
    """
    kmeans_labels = pd.read_csv(out / "kmeans_labels.csv")["k11"].to_numpy()
    inside = dbscan_labels != NOISE
    models = {
        "kmeans": kmeans_labels,
        "dbscan": dbscan_labels,
        "ward": ward_labels,
    }

    # Попарное сходство разметок (на не-шумовых точках).
    pairs = []
    names = list(models)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairs.append(
                {
                    "first": a,
                    "second": b,
                    "ari": adjusted_rand_score(
                        models[a][inside], models[b][inside]
                    ),
                    "nmi": normalized_mutual_info_score(
                        models[a][inside], models[b][inside]
                    ),
                }
            )
    pd.DataFrame(pairs).to_csv(out / "consensus_pairwise.csv", index=False)

    # Попарное согласие «в одном кластере у всех трёх моделей».
    idx = np.flatnonzero(inside)
    same = (
        (models["kmeans"][:, None] == models["kmeans"][None, :])
        & (models["dbscan"][:, None] == models["dbscan"][None, :])
        & (models["ward"][:, None] == models["ward"][None, :])
    )
    same[~inside, :] = False
    same[:, ~inside] = False
    np.fill_diagonal(same, False)

    n_all3 = same.sum() // 2
    n_pairs = len(idx) * (len(idx) - 1) // 2

    # Компоненты связности графа полного согласия — «общие кластеры».
    parent = np.arange(len(P))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    ii, jj = np.where(same)
    for a, b in zip(ii, jj, strict=True):
        parent[find(a)] = find(b)
    roots = np.array([find(v) for v in range(len(P))])
    _, group_id = np.unique(roots, return_inverse=True)
    # Группы из одной точки без рёбер не считаются объединением.
    has_edge = np.zeros(len(np.bincount(group_id)), dtype=bool)
    has_edge[group_id[ii]] = True
    group = np.where(has_edge[group_id], group_id + 1, 0)

    frame = pd.DataFrame(
        {
            "state": y,
            "block": block,
            "consensus_group": group,
            "pc1": P[:, 0],
            "pc2": P[:, 1],
        }
    )
    frame.to_csv(out / "consensus_labels.csv", index=False)

    groups = []
    for g in np.unique(frame.consensus_group[frame.consensus_group > 0]):
        part = frame[frame.consensus_group == g]
        top_state = part.state.mode().iloc[0]
        top_block = part.block.mode().iloc[0]
        groups.append(
            {
                "group": int(g),
                "size": len(part),
                "top_state": int(top_state),
                "share_top_state": float((part.state == top_state).mean()),
                "top_block": int(top_block),
                "share_top_block": float((part.block == top_block).mean()),
            }
        )
    pd.DataFrame(groups).to_csv(out / "consensus_groups.csv", index=False)

    # Доля внутрисостоянийных пар, объединённых всеми моделями.
    state_rows = []
    for s in np.unique(y):
        m = inside & (y == s)
        ids = np.flatnonzero(m)
        n_within = len(ids) * (len(ids) - 1) // 2
        united = int(same[np.ix_(ids, ids)].sum() // 2)
        state_rows.append(
            {
                "state": int(s),
                "n_nonnoise": int(m.sum()),
                "n_within_pairs": n_within,
                "share_united_all3": united / n_within if n_within else np.nan,
            }
        )
    pd.DataFrame(state_rows).to_csv(out / "consensus_states.csv", index=False)

    summary = pd.DataFrame(
        [{"n_pairs_nonnoise": n_pairs, "n_pairs_all3": n_all3,
          "share_pairs_all3": n_all3 / n_pairs}]
    )
    summary.to_csv(out / "consensus_summary.csv", index=False)


def run(d, cfg, out):
    rows, P, k95 = sample_space(d, cfg)
    y, block = d.state[rows], d.block[rows]
    print(f"  выборка: {len(P)} строк, PCA 95 % = {k95} компонент", flush=True)
    db = dbscan(d, cfg, out, P, y, block, rows)
    ward = hierarchical(d, cfg, out, P, y, block)
    consensus(d, cfg, out, P, y, block, db, ward)
