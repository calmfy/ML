"""Устойчивость коэффициентов: бутстрэп и диагностика коллинеарности."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from steel_yield.evaluate import fit_search
from steel_yield.models import Spec

ZERO = 1e-8  # МПа на одно стандартное отклонение: меньшее считается нулём


def _one_fit(spec: Spec, X, y, idx, scale, inner_splits, params=None):
    Xb, yb = X.iloc[idx], y.iloc[idx]
    if params is None:
        # Копии одной строки не должны попадать и в обучение, и в проверку.
        cv = list(
            GroupKFold(inner_splits, shuffle=True, random_state=int(idx[0])).split(
                Xb, yb, groups=idx
            )
        )
        pipe = fit_search(spec, Xb, yb, cv, "neg_mean_squared_error").best_estimator_
    else:
        pipe = clone(spec.pipeline).set_params(**params).fit(Xb, yb)
    raw = pipe["model"].coef_ / pipe["scale"].scale_
    return raw * scale  # МПа на одно std признака по полной выборке


def bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_coefficients(
    spec: Spec, X, y, n_boot, inner_splits, seed, n_jobs, params=None
) -> np.ndarray:
    scale = X.std(ddof=0).to_numpy()
    draws = bootstrap_indices(len(y), n_boot, seed)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_one_fit)(spec, X, y, idx, scale, inner_splits, params) for idx in draws
    )
    return np.array(out)


def summarize(coefs: np.ndarray, point: np.ndarray, X: pd.DataFrame) -> pd.DataFrame:
    lo, med, hi = np.percentile(coefs, [2.5, 50, 97.5], axis=0)
    positive = (coefs > ZERO).mean(axis=0)
    negative = (coefs < -ZERO).mean(axis=0)
    return pd.DataFrame(
        {
            "feature": X.columns,
            "full_data": point,
            "median": med,
            "q2.5": lo,
            "q97.5": hi,
            "std": coefs.std(axis=0, ddof=1),
            "share_positive": positive,
            "share_negative": negative,
            "share_nonzero": positive + negative,
        }
    )


def verdict(row, expected: int) -> str:
    agree = row["share_positive"] if expected > 0 else row["share_negative"]
    against = row["share_negative"] if expected > 0 else row["share_positive"]
    if agree >= 0.95:
        return "поддержана"
    if against >= 0.95:
        return "опровергнута"
    return "не определена"


def vif(X: pd.DataFrame) -> pd.Series:
    """Коэффициент инфляции дисперсии; inf при точной линейной зависимости."""
    z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
    out = []
    for j in range(z.shape[1]):
        others = np.delete(z, j, axis=1)
        beta = np.linalg.lstsq(others, z[:, j], rcond=1e-10)[0]
        residual = np.mean((z[:, j] - others @ beta) ** 2)
        out.append(np.inf if residual < 1e-12 else 1.0 / residual)
    return pd.Series(out, index=X.columns)


def rank_and_condition(X: pd.DataFrame) -> dict:
    z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
    s = np.linalg.svd(z, compute_uv=False)
    keep = s > 1e-10 * s[0]
    return {
        "n_features": X.shape[1],
        "rank": int(keep.sum()),
        "condition_number_nonzero": float(s[0] / s[keep][-1]),
    }
