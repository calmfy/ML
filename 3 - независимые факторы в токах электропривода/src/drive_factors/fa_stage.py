"""Факторный анализ на 48 признаках, не более 2000 обучающих строк."""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.exceptions import ConvergenceWarning

from drive_factors import core, data

HEYWOOD = 0.005  # уникальность ниже этого порога считается вырожденной
MAX_ITER = 5000


def fit_fa(Z: np.ndarray, n: int, rotation: str | None = "varimax"):
    model = FactorAnalysis(
        n, rotation=rotation, svd_method="lapack", max_iter=MAX_ITER, tol=1e-3
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(Z)


def congruence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Коэффициенты Такера между факторами (строки) после лучшего сопоставления."""
    norm = np.linalg.norm
    phi = np.abs(a @ b.T) / np.outer(norm(a, axis=1), norm(b, axis=1))
    i, j = linear_sum_assignment(-phi)
    return phi[i, j]


def run(d, cfg, out):
    fa_cfg = cfg["fa"]
    train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    sample = data.stratified(train, d.state, cfg["n_fa"], rng)
    rows, chosen = [], {}
    for scaler in ("standard", "quantile"):
        s = core.make_scaler(scaler).fit(d.X[sample])
        Z, Z_test = s.transform(d.X[sample]), s.transform(d.X[test])
        for n in range(1, fa_cfg["max_factors"] + 1):
            fa = fit_fa(Z, n, rotation=None)
            pca = PCA(n, svd_solver="full").fit(Z)
            ll = fa.score_samples(Z_test)
            ll_pca = pca.score_samples(Z_test)
            uniqueness = fa.noise_variance_ / Z.var(axis=0)
            rows.append(
                {
                    "scaler": scaler,
                    "n_factors": n,
                    "loglik_train": fa.score(Z),
                    "loglik_test_mean": ll.mean(),
                    "loglik_test_median": np.median(ll),
                    "ppca_test_mean": ll_pca.mean(),
                    "ppca_test_median": np.median(ll_pca),
                    "n_heywood": int((uniqueness < HEYWOOD).sum()),
                    "n_iter": fa.n_iter_,
                    "converged": fa.n_iter_ < MAX_ITER,
                }
            )
            print(f"  FA {scaler}: {n}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "fa_selection.csv", index=False)

    # Число факторов: максимум медианного логарифма правдоподобия на отложенной
    # части (медиана устойчивее к редким выбросам).
    detail, stability, probes = [], [], []
    for scaler in ("standard", "quantile"):
        t = table[table.scaler == scaler]
        n = int(t.loc[t.loglik_test_median.idxmax(), "n_factors"])
        chosen[scaler] = n
        s = core.make_scaler(scaler).fit(d.X[sample])
        Z = s.transform(d.X[sample])
        fa = fit_fa(Z, n)
        loadings = fa.components_
        communality = (loadings**2).sum(axis=0) / Z.var(axis=0)
        uniqueness = fa.noise_variance_ / Z.var(axis=0)
        frame = pd.DataFrame(loadings.T, columns=[f"F{i}" for i in range(1, n + 1)])
        frame.insert(0, "feature", data.feature_names())
        frame["communality"] = communality
        frame["uniqueness"] = uniqueness
        frame.to_csv(out / f"fa_loadings_{scaler}.csv", index=False)
        detail.append(
            {
                "scaler": scaler,
                "n_factors": n,
                "n_rows": len(sample),
                "n_heywood": int((uniqueness < HEYWOOD).sum()),
                "median_communality": float(np.median(communality)),
                "converged": fa.n_iter_ < MAX_ITER,
            }
        )
        # Устойчивость: независимые выборки того же объёма из обучающей части.
        for r in range(fa_cfg["n_stability"]):
            other = data.stratified(
                train, d.state, cfg["n_fa"], np.random.default_rng(1000 + r)
            )
            s2 = core.make_scaler(scaler).fit(d.X[other])
            fb = fit_fa(s2.transform(d.X[other]), n)
            for value in congruence(loadings, fb.components_):
                stability.append(
                    {"scaler": scaler, "repeat": r, "congruence": float(value),
                     "converged": fb.n_iter_ < MAX_ITER}
                )  # fmt: skip
        A, B = (
            fa.transform(s.transform(d.X[train])),
            fa.transform(s.transform(d.X[test])),
        )
        for name in core.PROBES:
            score = core.probe(name, A, d.state[train], B, d.state[test])
            probes.append({"scaler": scaler, "probe": name, "k": n, **score})
    pd.DataFrame(detail).to_csv(out / "fa_chosen.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "fa_stability.csv", index=False)
    pd.DataFrame(probes).to_csv(out / "fa_information.csv", index=False)
