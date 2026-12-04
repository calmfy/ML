"""Post hoc: кластеризация составов (KMeans, иерархическая Ward, DBSCAN).

Объект — точный состав (7 ингредиентов, без возраста), стандартизованный. Параметры
выбираются правилами из конфигурации; кластеры не считаются «настоящими» классами.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from concrete_strength import trend_stage

EPS_GRID = np.round(np.arange(0.5, 2.01, 0.1), 1)
MIN_GROUP = 10  # наименьший размер согласованной группы, которая описывается отдельно


def standardized(d) -> tuple[pd.DataFrame, np.ndarray]:
    recipe = trend_stage.mixes(d)
    return recipe, StandardScaler().fit_transform(recipe)


def silhouette(Z: np.ndarray, labels: np.ndarray) -> float:
    """Силуэт по точкам вне шума; пусто, если кластеров меньше двух."""
    keep = labels != -1
    if len(set(labels[keep])) < 2:
        return float("nan")
    return float(silhouette_score(Z[keep], labels[keep]))


def scan(Z: np.ndarray, cfg: dict) -> pd.DataFrame:
    c = cfg["cluster"]
    rows = []
    for k in range(2, c["k_max"] + 1):
        for method, labels in (
            ("kmeans", KMeans(k, n_init=20, random_state=0).fit_predict(Z)),
            ("ward", AgglomerativeClustering(k, linkage="ward").fit_predict(Z)),
        ):
            rows.append(
                {"method": method, "param": k, "n_clusters": k, "noise_share": 0.0,
                 "silhouette": silhouette(Z, labels)}
            )  # fmt: skip
    for eps in EPS_GRID:
        labels = DBSCAN(
            eps=float(eps), min_samples=c["dbscan_min_samples"]
        ).fit_predict(Z)
        rows.append(
            {"method": "dbscan", "param": float(eps),
             "n_clusters": len(set(labels) - {-1}),
             "noise_share": float((labels == -1).mean()),
             "silhouette": silhouette(Z, labels)}
        )  # fmt: skip
    return pd.DataFrame(rows)


def choose(table: pd.DataFrame, cfg: dict) -> tuple[int, float]:
    """k: наибольший средний силуэт KMeans и Ward; eps: наибольший силуэт при шуме
    не больше заданной доли."""
    both = table[table.method != "dbscan"].pivot(
        index="param", columns="method", values="silhouette"
    )
    k = int(both.mean(axis=1).idxmax())
    db = table[
        (table.method == "dbscan")
        & (table.noise_share <= cfg["cluster"]["dbscan_max_noise"])
    ].dropna(subset=["silhouette"])
    return k, float(db.loc[db.silhouette.idxmax(), "param"])


def agreement(frame: pd.DataFrame) -> pd.DataFrame:
    """Скорректированный индекс Рэнда между методами (шум DBSCAN — отдельная метка)."""
    names = ["kmeans", "ward", "dbscan"]
    return pd.DataFrame(
        [
            {"a": a, "b": b, "ari": adjusted_rand_score(frame[a], frame[b])}
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        ]
    )


def run(d, cfg, out):
    recipe, Z = standardized(d)
    table = scan(Z, cfg)
    k, eps = choose(table, cfg)
    frame = recipe.assign(
        kmeans=KMeans(k, n_init=20, random_state=0).fit_predict(Z),
        ward=AgglomerativeClustering(k, linkage="ward").fit_predict(Z),
        dbscan=DBSCAN(eps=eps, min_samples=cfg["cluster"]["dbscan_min_samples"])
        .fit(Z)
        .labels_,
    )
    # Группа согласия: состав, который все три метода относят к одним и тем же
    # соседям (одна и та же тройка меток, не шум).
    triple = frame[["kmeans", "ward", "dbscan"]].astype(str).agg("-".join, axis=1)
    frame["group"] = np.where(frame.dbscan == -1, "", triple)
    strength = d.table.groupby(d.exact_mix).strength.mean()
    frame["mean_strength"] = strength.reindex(frame.index).to_numpy()
    frame["n_rows"] = np.bincount(d.exact_mix, minlength=len(frame))
    frame.index.name = "mix"
    frame.to_csv(out / "clusters.csv")
    table.assign(
        chosen=lambda t: (
            ((t.method != "dbscan") & (t.param == k))
            | ((t.method == "dbscan") & (t.param == eps))
        )
    ).to_csv(out / "cluster_scan.csv", index=False)
    agreement(frame).to_csv(out / "cluster_agreement.csv", index=False)
    print(f"  кластеры: k = {k}, eps = {eps}", flush=True)
