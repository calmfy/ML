"""Этапы экспериментов. Каждый этап пишет JSON в results/ и может запускаться отдельно."""

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier

from har_sensors import analysis
from har_sensors.config import Config
from har_sensors.data import CLASS_IDS, Dataset, group_indices
from har_sensors.evaluate import tune_and_score
from har_sensors.models import MODELS, TREE_MODELS, VARIANTS
from har_sensors.splits import (
    Split,
    official_split,
    random_subject_split,
    random_window_split,
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fit_all(
    split: Split,
    scheme: str,
    seed: int,
    cfg: Config,
    *,
    variant: str = "full",
    small: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in MODELS:
        out[model] = tune_and_score(
            split,
            scheme,
            model,
            variant=variant,
            C=cfg.variant_logreg_C if small else cfg.logreg_C,
            k=cfg.variant_knn_k if small else cfg.knn_k,
            n_folds=cfg.cv_folds,
            seed=seed,
            corr_threshold=cfg.corr_threshold,
            pca_variance=cfg.pca_variance,
        )
    return out


def _grids(cfg: Config) -> dict[str, tuple]:
    return {
        k: getattr(cfg, k)
        for k in (
            "tree_max_depth",
            "tree_min_samples_leaf",
            "rf_max_features",
            "rf_min_samples_leaf",
            "hgb_learning_rate",
            "hgb_max_depth",
        )
    }


def _strip(result: dict[str, Any]) -> dict[str, Any]:
    return {m: {k: v for k, v in r.items() if k != "y_pred"} for m, r in result.items()}


def _resume(path: Path, cfg: Config) -> dict[str, Any] | None:
    """Незавершённый результат того же конфига (для продолжения после обрыва)."""
    if not path.exists():
        return None
    prev = load_json(path)
    if prev.get("config") == _jsonable(asdict(cfg)) and "seconds" not in prev:
        return prev
    return None


def stage_main(cfg: Config, ds: Dataset, out: Path) -> dict[str, Any]:
    """Основное сравнение: разбиение по испытуемым (готовое и случайные) и по окнам."""
    t0 = time.time()
    split = official_split(ds)
    result = _resume(out / "main.json", cfg)
    if result is None:
        official = _fit_all(split, "subject", cfg.seed, cfg)
        baseline = DummyClassifier(strategy="most_frequent").fit(split.X_train, split.y_train)
        np.savez(
            out / "official_predictions.npz",
            y_true=split.y_test,
            subjects=split.g_test,
            **{m: official[m]["y_pred"] for m in MODELS},
        )
        result = {
            "config": asdict(cfg),
            "official": {
                **_strip(official),
                "baseline_majority_accuracy": float(baseline.score(split.X_test, split.y_test)),
                "n_train_windows": len(split.y_train),
                "n_test_windows": len(split.y_test),
                "n_train_subjects": len(np.unique(split.g_train)),
                "n_test_subjects": len(np.unique(split.g_test)),
                "per_subject_accuracy": {
                    m: analysis.per_subject_accuracy(
                        split.y_test, official[m]["y_pred"], split.g_test
                    )
                    for m in MODELS
                },
            },
            "subject_repeats": [],
            "window_repeats": [],
        }
    start = min(len(result["subject_repeats"]), len(result["window_repeats"]))
    result["subject_repeats"] = result["subject_repeats"][:start]
    result["window_repeats"] = result["window_repeats"][:start]
    for r in range(start, cfg.n_repeats):
        seed = cfg.seed + r
        for key, maker, scheme in (
            ("subject_repeats", random_subject_split, "subject"),
            ("window_repeats", random_window_split, "window"),
        ):
            sp = maker(ds, seed)
            res = _fit_all(sp, scheme, seed, cfg)
            result[key].append(
                {
                    "seed": seed,
                    "n_test_windows": len(sp.y_test),
                    "test_subjects": sorted(np.unique(sp.g_test).tolist()),
                    **_strip(res),
                }
            )
        save_json(out / "main.json", result)  # сохраняем после каждого повтора
        print(f"main: повтор {r + 1}/{cfg.n_repeats}, {time.time() - t0:.0f} с", flush=True)
    result["seconds"] = time.time() - t0
    save_json(out / "main.json", result)
    return result


def stage_variants(cfg: Config, ds: Dataset, out: Path) -> dict[str, Any]:
    """Влияние сильной корреляции признаков: полный набор, фильтр |r|, PCA, PCA-whitening.

    Всегда схема «по испытуемым» (и для CV, и для test)."""
    t0 = time.time()
    split = official_split(ds)
    result = _resume(out / "variants.json", cfg)
    if result is None:
        result = {"config": asdict(cfg), "official": {}, "repeats": []}
        for variant in VARIANTS:
            result["official"][variant] = _strip(
                _fit_all(split, "subject", cfg.seed, cfg, variant=variant, small=True)
            )
        save_json(out / "variants.json", result)
    for r in range(len(result["repeats"]), cfg.n_repeats_variants):
        seed = cfg.seed + r
        sp = random_subject_split(ds, seed)
        entry: dict[str, Any] = {"seed": seed}
        for variant in VARIANTS:
            entry[variant] = _strip(_fit_all(sp, "subject", seed, cfg, variant=variant, small=True))
        result["repeats"].append(entry)
        save_json(out / "variants.json", result)
        print(
            f"variants: повтор {r + 1}/{cfg.n_repeats_variants}, {time.time() - t0:.0f} с",
            flush=True,
        )
    result["seconds"] = time.time() - t0
    save_json(out / "variants.json", result)
    return result


def stage_interpret(cfg: Config, ds: Dataset, out: Path) -> dict[str, Any]:
    """Интерпретация на готовом разбиении: корреляции, вклад групп, сидение/стояние."""
    t0 = time.time()
    main = load_json(out / "main.json")["official"]
    split = official_split(ds)
    params = {m: main[m]["best_params"] for m in MODELS}
    coarse = group_indices(ds.feature_names, coarse=True)
    family = group_indices(ds.feature_names, coarse=False)
    fitted = {
        m: analysis.fit_with_params(m, params[m], split.X_train, split.y_train) for m in MODELS
    }
    res: dict[str, Any] = {
        "group_sizes": {
            "coarse": {k: len(v) for k, v in coarse.items()},
            "family": {k: len(v) for k, v in family.items()},
        },
        "correlation": analysis.correlation_summary(split.X_train),
    }
    preds = np.load(out / "official_predictions.npz")
    cm = {m: analysis.normalized_confusion(preds["y_true"], preds[m]) for m in MODELS}
    res["confusion_normalized"] = {m: cm[m].tolist() for m in MODELS}
    res["top_confusions"] = {m: analysis.top_confusions(cm[m]) for m in MODELS}
    res["per_class"] = {m: analysis.per_class_metrics(preds["y_true"], preds[m]) for m in MODELS}

    res["permutation"] = {
        m: {
            "coarse": analysis.group_permutation_importance(
                fitted[m],
                split.X_test,
                split.y_test,
                coarse,
                cfg.n_permutations,
                cfg.seed,
            ),
            "family": analysis.group_permutation_importance(
                fitted[m],
                split.X_test,
                split.y_test,
                family,
                cfg.n_permutations,
                cfg.seed,
            ),
        }
        for m in MODELS
    }
    res["single_group"] = {
        m: {
            "coarse": {
                g: analysis.subset_accuracy(m, params[m], split, idx) for g, idx in coarse.items()
            },
            "family": {
                g: analysis.subset_accuracy(m, params[m], split, idx) for g, idx in family.items()
            },
        }
        for m in MODELS
    }
    all_idx = np.arange(ds.n_features)
    res["leave_group_out"] = {
        m: {
            g: analysis.subset_accuracy(m, params[m], split, np.setdiff1d(all_idx, idx))
            for g, idx in coarse.items()
        }
        for m in MODELS
    }
    print(f"interpret: группы готовы, {time.time() - t0:.0f} с", flush=True)

    # Сидение vs стояние: какие признаки их различают.
    sit, stand = 4, 5
    auc_tr = analysis.univariate_auc(split.X_train, split.y_train, sit, stand)
    auc_te = analysis.univariate_auc(split.X_test, split.y_test, sit, stand)
    order = np.argsort(-np.abs(auc_tr - 0.5))[:10]
    fam_of = {int(i): g for g, idx in family.items() for i in idx}
    res["sit_vs_stand"] = {
        "top_features": [
            {
                "index": int(i),
                "name": ds.feature_names[i],
                "family": fam_of[int(i)],
                "auc_train": float(auc_tr[i]),
                "auc_test": float(auc_te[i]),
            }
            for i in order
        ],
        "logreg_full": analysis.subset_accuracy(
            "logreg", params["logreg"], split, all_idx, classes=(sit, stand)
        ),
        "logreg_single_coarse": {
            g: analysis.subset_accuracy(
                "logreg", params["logreg"], split, idx, classes=(sit, stand)
            )
            for g, idx in coarse.items()
        },
        "logreg_leave_out_coarse": {
            g: analysis.subset_accuracy(
                "logreg",
                params["logreg"],
                split,
                np.setdiff1d(all_idx, idx),
                classes=(sit, stand),
            )
            for g, idx in coarse.items()
        },
        "n_windows_test": int(np.isin(split.y_test, (sit, stand)).sum()),
    }

    # Устойчивость коэффициентов логрегрессии при сильной корреляции признаков.
    from sklearn.preprocessing import StandardScaler

    from har_sensors.models import CorrelationFilter

    scaled = StandardScaler().fit_transform(split.X_train)
    kept = CorrelationFilter(cfg.corr_threshold).fit(scaled).support_
    c_tuned = float(params["logreg"]["C"])
    res["coef_stability"] = {}
    for label, idx in (("full", all_idx), ("filter", kept)):
        for C in sorted({c_tuned, 100.0}):
            res["coef_stability"][f"{label}|C={C:g}"] = analysis.coefficient_stability(
                split, idx, C, cfg.n_bootstrap, cfg.seed
            )
    res["classes"] = list(CLASS_IDS)
    res["seconds"] = time.time() - t0
    save_json(out / "interpret.json", res)
    return res


_DEFAULT_SECONDS = {"tree": 60.0, "rf": 150.0, "hgb": 250.0}  # оценка до первого замера


def stage_models(
    cfg: Config, ds: Dataset, out: Path, max_seconds: float | None = None
) -> dict[str, Any]:
    """Дерево, случайный лес и бустинг с подбором гиперпараметров.

    Те же разбиения (готовое 21/9; случайные по людям и по окнам с теми же seed, что в
    stage_main, первые n_repeats_models повторов) и те же схемы CV, что у logreg/kNN.
    Результат пишется после каждой пары (разбиение, модель), поэтому этап можно
    прерывать и продолжать; max_seconds — мягкий лимит времени одного запуска.
    """
    t0 = time.time()
    path = out / "models.json"
    cfg_json = _jsonable(asdict(cfg))
    res: dict[str, Any] | None = None
    if path.exists():
        prev = load_json(path)
        if prev.get("config") == cfg_json:
            res = prev
    if res is None:
        res = {
            "config": cfg_json,
            "official": {},
            "subject_repeats": [],
            "window_repeats": [],
            "job_seconds": {},
        }
    pred_path = out / "official_predictions_models.npz"
    split_off = official_split(ds)
    preds: dict[str, np.ndarray] = {}
    if pred_path.exists():
        with np.load(pred_path) as z:
            preds = {m: z[m] for m in TREE_MODELS if m in z.files}

    jobs: list[tuple[str, int | None, str]] = [("official", None, m) for m in TREE_MODELS]
    for rep in range(cfg.n_repeats_models):
        jobs += [("subject_repeats", rep, m) for m in TREE_MODELS]
        jobs += [("window_repeats", rep, m) for m in TREE_MODELS]
    makers = {"subject_repeats": random_subject_split, "window_repeats": random_window_split}
    schemes = {"official": "subject", "subject_repeats": "subject", "window_repeats": "window"}

    def done(kind: str, r: int | None, model: str) -> bool:
        if kind == "official" or r is None:
            return model in res["official"] and model in preds
        return r < len(res[kind]) and model in res[kind][r]

    stopped = False
    for kind, r, model in jobs:
        if done(kind, r, model):
            continue
        est = max(
            [v for k, v in res["job_seconds"].items() if k.endswith(f"|{model}")]
            or [_DEFAULT_SECONDS[model]]
        )
        if max_seconds is not None and time.time() - t0 + est > max_seconds:
            stopped = True
            break
        t1 = time.time()
        if kind == "official":
            split, seed = split_off, cfg.seed
        else:
            seed = cfg.seed + int(r)  # type: ignore[arg-type]
            split = makers[kind](ds, seed)
        out_m = tune_and_score(
            split,
            schemes[kind],
            model,
            C=cfg.logreg_C,
            k=cfg.knn_k,
            n_folds=cfg.cv_folds,
            seed=seed,
            grids=_grids(cfg),
            n_estimators=cfg.rf_n_estimators,
            max_iter=cfg.hgb_max_iter,
        )
        y_pred = out_m.pop("y_pred")
        if kind == "official":
            res["official"][model] = out_m
            preds[model] = y_pred
            arrays: dict[str, np.ndarray] = {
                "y_true": split.y_test,
                "subjects": split.g_test,
                **preds,
            }
            np.savez(pred_path, **arrays)  # type: ignore[arg-type]
        else:
            while len(res[kind]) <= r:  # type: ignore[operator]
                res[kind].append(
                    {
                        "seed": cfg.seed + len(res[kind]),
                        "n_test_windows": len(split.y_test),
                        "test_subjects": sorted(np.unique(split.g_test).tolist()),
                    }
                )
            res[kind][r][model] = out_m
        sec = time.time() - t1
        res["job_seconds"][f"{kind}|{r}|{model}"] = sec
        save_json(path, res)
        print(
            f"models: {kind} #{r} {model}: test {out_m['test_accuracy']:.4f}, {sec:.0f} с",
            flush=True,
        )

    finished = not stopped and all(done(k, r, m) for k, r, m in jobs)
    if finished and "official_analysis" not in res:
        with np.load(pred_path) as z:
            yt, subj = z["y_true"], z["subjects"]
        cm = {m: analysis.normalized_confusion(yt, preds[m]) for m in TREE_MODELS}
        res["official_analysis"] = {
            "confusion_normalized": {m: cm[m].tolist() for m in TREE_MODELS},
            "top_confusions": {m: analysis.top_confusions(cm[m]) for m in TREE_MODELS},
            "per_class": {m: analysis.per_class_metrics(yt, preds[m]) for m in TREE_MODELS},
            "per_subject_accuracy": {
                m: analysis.per_subject_accuracy(yt, preds[m], subj) for m in TREE_MODELS
            },
        }
    res["complete"] = finished
    res["seconds"] = sum(res["job_seconds"].values())
    save_json(path, res)
    return res
