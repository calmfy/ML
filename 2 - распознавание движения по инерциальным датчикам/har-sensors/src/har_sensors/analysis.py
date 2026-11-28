"""Диагностика: матрицы ошибок, корреляции признаков, важность групп, устойчивость."""

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from har_sensors.data import CLASS_IDS, CLASS_NAMES
from har_sensors.models import build_pipeline
from har_sensors.splits import Split


def normalized_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Матрица ошибок, нормированная по истинному классу: каждая строка суммируется в 1."""
    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_IDS)).astype(float)
    return cm / cm.sum(axis=1, keepdims=True)


def top_confusions(cm_norm: np.ndarray, n: int = 6) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = [
        {"true": CLASS_NAMES[i], "pred": CLASS_NAMES[j], "rate": float(cm_norm[i, j])}
        for i in range(len(CLASS_IDS))
        for j in range(len(CLASS_IDS))
        if i != j
    ]
    return sorted(pairs, key=lambda p: -p["rate"])[:n]


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, Any]]:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASS_IDS), zero_division=0
    )
    return [
        {
            "class": CLASS_NAMES[i],
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
        }
        for i in range(len(CLASS_IDS))
    ]


def per_subject_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray
) -> dict[int, float]:
    return {
        int(s): float(np.mean(y_pred[subjects == s] == y_true[subjects == s]))
        for s in np.unique(subjects)
    }


def correlation_summary(X: np.ndarray) -> dict[str, Any]:
    """Насколько избыточны признаки: доли пар с большой |r|, ранг, главные компоненты."""
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    corr: np.ndarray = np.asarray(np.corrcoef(Z, rowvar=False))
    p = corr.shape[0]
    pairs = np.abs(corr[np.triu_indices(p, 1)])
    ev = np.linalg.svd(Z, compute_uv=False) ** 2 / (len(Z) - 1)
    cum = np.cumsum(ev) / ev.sum()
    n_comp = {str(q): int(np.searchsorted(cum, q) + 1) for q in (0.9, 0.95, 0.99)}
    n_clusters, labels = connected_components(csr_matrix(np.abs(corr) >= 0.95), directed=False)
    return {
        "n_features": p,
        "n_pairs": int(pairs.size),
        "frac_pairs_abs_r_over": {
            str(t): float((pairs > t).mean()) for t in (0.5, 0.9, 0.95, 0.99)
        },
        "n_pairs_abs_r_over_0.999": int((pairs > 0.999).sum()),
        "numerical_rank": int(np.linalg.matrix_rank(Z)),
        "n_components_for_variance": n_comp,
        "n_clusters_abs_r_0.95": int(n_clusters),
        "largest_cluster": int(np.bincount(labels).max()),
        "abs_r_hist": np.histogram(pairs, bins=50, range=(0, 1))[0].tolist(),
        "cum_variance_first_250": cum[:250].tolist(),
    }


def group_permutation_importance(
    fitted: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: dict[str, np.ndarray],
    n_perm: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Падение точности, когда колонки группы перемешиваются СОВМЕСТНО (одной перестановкой
    строк): внутренняя связь признаков группы сохраняется, рвётся связь группы с меткой.
    Для коррелирующих признаков так корректнее, чем по одному."""
    rng = np.random.default_rng(seed)
    base = float(np.mean(fitted.predict(X) == y))
    out: dict[str, dict[str, float]] = {}
    for name, idx in groups.items():
        drops = []
        for _ in range(n_perm):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            drops.append(base - float(np.mean(fitted.predict(Xp) == y)))
        out[name] = {"drop_mean": float(np.mean(drops)), "drop_std": float(np.std(drops))}
    return out


def fit_with_params(model: str, params: dict[str, Any], X: np.ndarray, y: np.ndarray) -> Any:
    pipe = build_pipeline(model, "full")
    pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
    return pipe.fit(X, y)


def subset_accuracy(
    model: str,
    params: dict[str, Any],
    split: Split,
    idx: np.ndarray,
    classes: tuple[int, ...] | None = None,
) -> float:
    """Точность модели, обученной только на колонках idx (и, опционально, на части классов)."""
    tr = np.isin(split.y_train, classes) if classes else np.ones(len(split.y_train), bool)
    te = np.isin(split.y_test, classes) if classes else np.ones(len(split.y_test), bool)
    fitted = fit_with_params(model, params, split.X_train[tr][:, idx], split.y_train[tr])
    return float(fitted.score(split.X_test[te][:, idx], split.y_test[te]))


def univariate_auc(X: np.ndarray, y: np.ndarray, pos: int, neg: int) -> np.ndarray:
    """AUC каждого признака для пары классов pos/neg (0.5 — нет различия)."""
    mask = np.isin(y, (pos, neg))
    target = (y[mask] == pos).astype(int)
    return np.array([roc_auc_score(target, X[mask][:, j]) for j in range(X.shape[1])])


def coefficient_stability(
    split: Split, idx: np.ndarray, C: float, n_boot: int, seed: int
) -> dict[str, float]:
    """Бутстрэп испытуемых: насколько повторяются коэффициенты логрегрессии.

    corr — средняя попарная корреляция векторов коэффициентов (по классам);
    sign_agreement — доля совпавших знаков коэффициентов между подвыборками.
    """
    rng = np.random.default_rng(seed)
    subjects = np.unique(split.g_train)
    coefs, accs = [], []
    for _ in range(n_boot):
        chosen = rng.choice(subjects, size=len(subjects), replace=True)
        rows = np.concatenate([np.flatnonzero(split.g_train == s) for s in chosen])
        scaler = StandardScaler().fit(split.X_train[rows][:, idx])
        lr = LogisticRegression(C=C, max_iter=2000).fit(
            scaler.transform(split.X_train[rows][:, idx]), split.y_train[rows]
        )
        coefs.append(lr.coef_)
        accs.append(lr.score(scaler.transform(split.X_test[:, idx]), split.y_test))
    stack = np.stack(coefs)  # (B, классы, признаки)
    corrs, signs = [], []
    for c in range(stack.shape[1]):
        m = np.corrcoef(stack[:, c, :])
        corrs.append(m[np.triu_indices(n_boot, 1)].mean())
        s = np.sign(stack[:, c, :])
        signs.append(np.mean([np.mean(s[a] == s[b]) for a in range(n_boot) for b in range(a)]))
    return {
        "coef_corr": float(np.mean(corrs)),
        "sign_agreement": float(np.mean(signs)),
        "test_accuracy_mean": float(np.mean(accs)),
        "test_accuracy_std": float(np.std(accs)),
        "n_features": int(len(idx)),
    }
