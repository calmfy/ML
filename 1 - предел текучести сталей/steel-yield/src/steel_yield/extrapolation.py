"""Отложенные физические режимы и сравнение с интерполяцией того же размера."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

from steel_yield.evaluate import evaluate_split

REGIMES = {"high_Ti": "Ti", "high_Cr": "Cr", "high_Co": "Co", "high_strength": None}


def regime_masks(fractions, y, quantile, n_clusters, seed) -> dict[str, np.ndarray]:
    masks = {}
    for name, element in REGIMES.items():
        key = (y if element is None else fractions[element]).to_numpy()
        masks[name] = key > np.quantile(key, quantile)
    z = (fractions - fractions.mean()) / fractions.std(ddof=0)
    # Кластеры строятся только по составу, без целевой величины.
    major = z[["Cr", "Ni", "Co", "Mo", "C", "Ti"]]
    labels = KMeans(n_clusters, n_init=20, random_state=seed).fit_predict(major)
    for k in range(n_clusters):
        masks[f"cluster_{k}"] = labels == k
    return masks


def run_holdouts(models, feature_sets, y, masks, n_random, inner_splits, seed, n_jobs):
    rng = np.random.default_rng(seed)
    jobs = []
    for regime, mask in masks.items():
        everything = np.arange(len(y))
        jobs.append((regime, "extrapolation", 0, everything[~mask], everything[mask]))
        for r in range(n_random):
            order = rng.permutation(len(y))
            k = int(mask.sum())
            jobs.append((regime, "random", r, order[k:], order[:k]))

    def one(name, spec, job):
        regime, kind, r, train, test = job
        X = feature_sets[spec.features]
        row, pred = evaluate_split(spec, X, y, train, test, inner_splits, seed + r)
        row.pop("params"), row.pop("at_grid_edge")
        bias = float(np.mean(y.iloc[test].to_numpy() - pred))
        return {
            "model": name,
            "regime": regime,
            "kind": kind,
            "repeat": r,
            "n_test": len(test),
            "bias": bias,
            **row,
        }

    rows = Parallel(n_jobs=n_jobs)(
        delayed(one)(name, spec, job) for name, spec in models.items() for job in jobs
    )
    return pd.DataFrame(rows)
