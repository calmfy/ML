"""t-SNE (визуализация) и KMeans на малых подвыборках после PCA."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from drive_factors import core, data


def neighbour_purity(points: np.ndarray, labels: np.ndarray, k: int = 5) -> float:
    """Средняя доля соседей с той же меткой (сама точка не считается)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(points)
    index = nn.kneighbors(points, return_distance=False)[:, 1:]
    return float(np.mean(labels[index] == labels[:, None]))


def prepare(d, cfg):
    train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], cfg["seed"])
    s, pca = core.fit_pca(d.X[train])
    k95 = core.n_for_variance(pca, 0.95)

    def project(rows):
        return pca.transform(s.transform(d.X[rows]))[:, :k95]

    return train, test, project, k95


def tsne(d, cfg, out):
    _, test, project, k95 = prepare(d, cfg)
    rng = np.random.default_rng(cfg["seed"] + 1)
    rows = data.stratified(test, d.state, cfg["n_tsne"], rng)
    P = project(rows)
    y, block = d.state[rows], d.block[rows]
    embeddings = {"state": y, "block": block, "pc1": P[:, 0], "pc2": P[:, 1]}
    metrics = []

    def measure(name, E, **extra):
        metrics.append(
            {
                "embedding": name,
                **extra,
                "purity_state": neighbour_purity(E, y),
                "purity_block": neighbour_purity(E, block),
                "trustworthiness": trustworthiness(P, E, n_neighbors=10),
            }
        )

    measure("pca95 (исходное пространство)", P)
    measure("pca2", P[:, :2])
    # При init="pca" результат не зависит от seed, поэтому разброс между запусками
    # проверяется отдельно со случайным начальным расположением.
    neighbours = {}
    for perplexity in cfg["tsne"]["perplexities"]:
        runs = [("pca", 0)] + [("random", s) for s in cfg["tsne"]["seeds"]]
        for init, seed in runs:
            model = TSNE(
                perplexity=perplexity, init=init, learning_rate="auto",
                random_state=seed,
            )  # fmt: skip
            E = model.fit_transform(P)
            key = f"p{perplexity}_{init}{seed}"
            embeddings[f"{key}_x"], embeddings[f"{key}_y"] = E[:, 0], E[:, 1]
            nn = NearestNeighbors(n_neighbors=11).fit(E)
            neighbours[key] = nn.kneighbors(E, return_distance=False)[:, 1:]
            measure("tsne", E, perplexity=perplexity, init=init, seed=seed)
            print(f"  t-SNE {perplexity} {init} {seed}", flush=True)
    overlap = []
    for perplexity in cfg["tsne"]["perplexities"]:
        keys = [f"p{perplexity}_random{s}" for s in cfg["tsne"]["seeds"]]
        for i, first in enumerate(keys):
            for second in keys[i + 1 :]:
                shared = [
                    len(set(a) & set(b)) / 10
                    for a, b in zip(neighbours[first], neighbours[second], strict=True)
                ]
                overlap.append(
                    {"perplexity": perplexity, "first": first, "second": second,
                     "neighbour_overlap": float(np.mean(shared))}
                )  # fmt: skip
    pd.DataFrame(overlap).to_csv(out / "tsne_overlap.csv", index=False)
    pd.DataFrame(embeddings).to_csv(out / "embeddings.csv", index=False)
    table = pd.DataFrame(metrics)
    table["n_rows"], table["n_pca"] = len(rows), k95
    table.to_csv(out / "embedding_metrics.csv", index=False)


def kmeans(d, cfg, out):
    c = cfg["cluster"]
    train, _, project, k95 = prepare(d, cfg)
    rng = np.random.default_rng(cfg["seed"] + 2)
    rows = data.stratified(train, d.state, cfg["n_cluster"], rng)
    P = project(rows)
    y, block = d.state[rows], d.block[rows]
    table, labels_by_k = [], {"state": y, "block": block}
    for k in range(c["k_min"], c["k_max"] + 1):
        model = KMeans(k, n_init=c["n_init"], random_state=cfg["seed"]).fit(P)
        labels = model.labels_
        # Устойчивость: обучение на 80 % строк, назначение всех строк.
        agreement = []
        for r in range(c["n_stability"]):
            part = np.random.default_rng(r).choice(
                len(P), int(0.8 * len(P)), replace=False
            )
            other = KMeans(k, n_init=c["n_init"], random_state=r).fit(P[part])
            agreement.append(adjusted_rand_score(labels, other.predict(P)))
        sizes = np.bincount(labels, minlength=k)
        table.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(P, labels),
                "davies_bouldin": davies_bouldin_score(P, labels),
                "stability_ari_median": np.median(agreement),
                "stability_ari_q10": np.percentile(agreement, 10),
                "smallest_cluster": int(sizes.min()),
                "largest_cluster": int(sizes.max()),
                "ari_state": adjusted_rand_score(y, labels),
                "nmi_state": normalized_mutual_info_score(y, labels),
                "ari_block": adjusted_rand_score(block, labels),
                "nmi_block": normalized_mutual_info_score(block, labels),
            }
        )
        labels_by_k[f"k{k}"] = labels
        print(f"  KMeans {k}", flush=True)
    result = pd.DataFrame(table)
    result["n_rows"], result["n_pca"] = len(rows), k95
    result.to_csv(out / "kmeans.csv", index=False)
    pd.DataFrame(labels_by_k).to_csv(out / "kmeans_labels.csv", index=False)


def run(d, cfg, out):
    tsne(d, cfg, out)
    kmeans(d, cfg, out)
