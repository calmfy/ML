"""Проверки, добавленные после просмотра основных результатов (post hoc).

1. Сжатие с учителем (LDA, 10 измерений) как точка сравнения с PCA.
2. Устойчивость выбора K по силуэту на других подвыборках.
3. FA после удаления почти совпадающих признаков.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_rand_score, silhouette_score

from drive_factors import core, data
from drive_factors.fa_stage import HEYWOOD, congruence, fit_fa

DUPLICATE_R = 0.98


def supervised(d, cfg, out):
    rows = []
    for seed in range(cfg["n_repeats"]):
        train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], seed)
        s = core.make_scaler("standard").fit(d.X[train])
        A, B = s.transform(d.X[train]), s.transform(d.X[test])
        lda = LinearDiscriminantAnalysis(n_components=10).fit(A, d.state[train])
        T, U = lda.transform(A), lda.transform(B)
        for name in core.PROBES:
            score = core.probe(name, T, d.state[train], U, d.state[test])
            rows.append({"seed": seed, "probe": name, "k": 10, **score})
    pd.DataFrame(rows).to_csv(out / "supervised.csv", index=False)


def kmeans_repeats(d, cfg, out):
    c = cfg["cluster"]
    rows = []
    for seed in range(cfg["n_repeats"]):
        train, _ = data.random_split(d, cfg["n_train"], cfg["n_test"], seed)
        s, pca = core.fit_pca(d.X[train])
        k95 = core.n_for_variance(pca, 0.95)
        pick = data.stratified(
            train, d.state, cfg["n_cluster"], np.random.default_rng(seed + 2)
        )
        P = pca.transform(s.transform(d.X[pick]))[:, :k95]
        for k in range(c["k_min"], c["k_max"] + 1):
            labels = KMeans(k, n_init=c["n_init"], random_state=seed).fit_predict(P)
            rows.append(
                {
                    "seed": seed,
                    "k": k,
                    "silhouette": silhouette_score(P, labels),
                    "smallest_cluster": int(np.bincount(labels).min()),
                    "ari_state": adjusted_rand_score(d.state[pick], labels),
                    "ari_block": adjusted_rand_score(d.block[pick], labels),
                }
            )
        print(f"  KMeans, повтор {seed}", flush=True)
    pd.DataFrame(rows).to_csv(out / "kmeans_repeats.csv", index=False)


def distinct_columns(Z: np.ndarray, threshold: float = DUPLICATE_R) -> list[int]:
    """Жадный отбор: столбец берётся, если |r| со всеми взятыми ниже порога."""
    C = np.abs(np.corrcoef(Z, rowvar=False))
    kept: list[int] = []
    for j in range(Z.shape[1]):
        if all(C[j, i] <= threshold for i in kept):
            kept.append(j)
    return kept


def fa_deduplicated(d, cfg, out):
    train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], cfg["seed"])
    sample = data.stratified(
        train, d.state, cfg["n_fa"], np.random.default_rng(cfg["seed"])
    )
    s = core.make_scaler("quantile").fit(d.X[sample])
    Z, Z_test = s.transform(d.X[sample]), s.transform(d.X[test])
    kept = distinct_columns(Z)
    rows = []
    for n in range(1, 17):
        fa = fit_fa(Z[:, kept], n, rotation=None)
        uniqueness = fa.noise_variance_ / Z[:, kept].var(axis=0)
        rows.append(
            {
                "n_features": len(kept),
                "n_factors": n,
                "loglik_test_median": np.median(fa.score_samples(Z_test[:, kept])),
                "n_heywood": int((uniqueness < HEYWOOD).sum()),
            }
        )
        print(f"  FA без дублей: {n}", flush=True)
    pd.DataFrame(rows).to_csv(out / "fa_dedup.csv", index=False)
    # Число факторов — по параллельному анализу той же подвыборки.
    n = core.parallel_analysis(Z[:, kept], 30, cfg["seed"])[0]
    fa = fit_fa(Z[:, kept], n)
    frame = pd.DataFrame(fa.components_.T, columns=[f"F{i + 1}" for i in range(n)])
    frame.insert(0, "feature", [data.feature_names()[j] for j in kept])
    frame["uniqueness"] = fa.noise_variance_ / Z[:, kept].var(axis=0)
    frame.to_csv(out / "fa_dedup_loadings.csv", index=False)
    stability = []
    for r in range(cfg["fa"]["n_stability"]):
        other = data.stratified(
            train, d.state, cfg["n_fa"], np.random.default_rng(1000 + r)
        )
        s2 = core.make_scaler("quantile").fit(d.X[other])
        fb = fit_fa(s2.transform(d.X[other])[:, kept], n)
        for value in congruence(fa.components_, fb.components_):
            stability.append({"repeat": r, "congruence": float(value)})
    pd.DataFrame(stability).to_csv(out / "fa_dedup_stability.csv", index=False)


def run(d, cfg, out):
    supervised(d, cfg, out)
    kmeans_repeats(d, cfg, out)
    fa_deduplicated(d, cfg, out)
