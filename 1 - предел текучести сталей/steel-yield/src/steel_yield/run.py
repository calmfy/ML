"""Полный расчёт: python -m steel_yield.run configs/main.toml [--stage all]"""

import argparse
import hashlib
import json
import platform
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold

from steel_yield import data, features, stability
from steel_yield.evaluate import fit_search, nested_cv, validation_curve
from steel_yield.extrapolation import regime_masks, run_holdouts
from steel_yield.models import build_models, log_grid

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["cv", "curves", "stability", "holdout"]
HYPOTHESES = [  # (номер, модель, признак, ожидаемый знак)
    ("H1", "physical", "sqrt_x_Ti", 1),
    ("H2", "physical", "sqrt_x_C", 1),
    ("H3", "physical", "x_Co*x_Mo", 1),
    ("H4", "physical", "x_Cr", -1),
    ("H5", "ridge", "std_radius", 1),
]


def load_all(cfg):
    fractions, y = data.load_steels()
    elements = data.load_elements()
    sets = {
        "full": features.full_features(fractions, elements, cfg["radius"]),
        "physical": features.physical_features(fractions),
        "physical_nosqrt": features.physical_features(fractions, sqrt=False),
        "poly": fractions[features.POLY_ELEMENTS].add_prefix("x_"),
    }
    return fractions, y, elements, sets


def stage_cv(cfg, models, sets, y, out):
    cv = RepeatedKFold(
        n_splits=cfg["outer_splits"],
        n_repeats=cfg["outer_repeats"],
        random_state=cfg["seed"],
    )
    common = (cfg["inner_splits"], cfg["seed"], cfg["n_jobs"])
    print("Повторная вложенная CV")
    scores, preds = nested_cv(models, sets, y, list(cv.split(y)), *common)
    scores.to_csv(out / "nested_cv_folds.csv", index=False)
    preds.to_csv(out / "oof_predictions.csv", index=False)
    print("Официальные разбиения Matbench")
    official = json.loads((data.RAW / "steels_splits.json").read_text())
    folds = official["splits"]["matbench_steels"]
    splits = [
        (y.index.get_indexer(f["train"]), y.index.get_indexer(f["test"]))
        for f in folds.values()
    ]
    assert all((tr >= 0).all() and (te >= 0).all() for tr, te in splits)
    scores, _ = nested_cv(models, sets, y, splits, *common)
    scores.to_csv(out / "matbench_folds.csv", index=False)


def stage_curves(cfg, models, sets, y, out):
    cv = RepeatedKFold(
        n_splits=cfg["outer_splits"],
        n_repeats=cfg["outer_repeats"],
        random_state=cfg["seed"],
    )
    splits = list(cv.split(y))
    g = cfg["grids"]
    for name in ("ridge", "lasso"):
        params = [{"model__alpha": a} for a in log_grid(g[name])]
        spec = models[name]
        validation_curve(spec.pipeline, sets["full"], y, params, splits).to_csv(
            out / f"curve_{name}.csv", index=False
        )
    params = [{"model__alpha": a, "model__l1_ratio": 0.5} for a in log_grid(g["enet"])]
    validation_curve(models["enet"].pipeline, sets["full"], y, params, splits).to_csv(
        out / "curve_enet.csv", index=False
    )
    params = [{"poly__degree": d} for d in (1, 2, 3, 4)]
    validation_curve(models["poly"].pipeline, sets["poly"], y, params, splits).to_csv(
        out / "curve_poly_degree.csv", index=False
    )
    params = [{"poly__degree": 3, "model__alpha": a} for a in log_grid(g["poly_ridge"])]
    validation_curve(
        models["poly_ridge"].pipeline, sets["poly"], y, params, splits
    ).to_csv(out / "curve_poly_ridge.csv", index=False)


def stage_stability(cfg, models, sets, y, fractions, elements, out):
    tables, draws = [], {}
    for name in ("ols_full", "physical", "ridge", "lasso", "enet"):
        spec, X = models[name], sets[models[name].features]
        cv = KFold(cfg["inner_splits"], shuffle=True, random_state=cfg["seed"])
        best = fit_search(spec, X, y, cv).best_estimator_
        point = best["model"].coef_ / best["scale"].scale_ * X.std(ddof=0).to_numpy()
        print(f"Бутстрэп: {name}")
        coefs = stability.bootstrap_coefficients(
            spec, X, y, cfg["n_bootstrap"], cfg["inner_splits"], cfg["seed"],
            cfg["n_jobs"],
        )  # fmt: skip
        draws[name] = coefs
        table = stability.summarize(coefs, point, X)
        table.insert(0, "model", name)
        table["std_of_feature"] = X.std(ddof=0).to_numpy()
        tables.append(table)
    coef = pd.concat(tables, ignore_index=True)
    coef.to_csv(out / "coefficients_bootstrap.csv", index=False)
    np.savez_compressed(out / "bootstrap_draws.npz", **draws)

    rows = []
    for h, model, feature, sign in HYPOTHESES:
        for m in dict.fromkeys(
            [
                model,
                "physical" if model == "physical" else "ols_full",
                *([] if model == "physical" else ["lasso", "enet"]),
            ]
        ):
            r = coef[(coef.model == m) & (coef.feature == feature)].iloc[0]
            rows.append(
                {"hypothesis": h, "model": m, "primary": m == model, "feature": feature,
                 "expected_sign": sign, "share_positive": r.share_positive,
                 "share_negative": r.share_negative,
                 "verdict": stability.verdict(r, sign)}
            )  # fmt: skip
    # Проверка чувствительности H5 к таблице атомных радиусов.
    alt = features.full_features(fractions, elements, "radius_empirical_angstrom")
    coefs = stability.bootstrap_coefficients(
        models["ridge"], alt, y, cfg["n_bootstrap"], cfg["inner_splits"],
        cfg["seed"], cfg["n_jobs"],
    )  # fmt: skip
    j = list(alt.columns).index("std_radius")
    share_pos, share_neg = (coefs[:, j] > 0).mean(), (coefs[:, j] < 0).mean()
    rows.append(
        {"hypothesis": "H5", "model": "ridge, эмпирические радиусы", "primary": False,
         "feature": "std_radius", "expected_sign": 1, "share_positive": share_pos,
         "share_negative": share_neg,
         "verdict": stability.verdict(
             {"share_positive": share_pos, "share_negative": share_neg}, 1)}
    )  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "hypotheses.csv", index=False)

    print("Бутстрэп вдоль пути регуляризации")
    path = []
    X = sets["full"]
    for name in ("ridge", "lasso"):
        for alpha in log_grid(cfg["grids"][name])[::2]:
            coefs = stability.bootstrap_coefficients(
                models[name], X, y, cfg["n_bootstrap_path"], cfg["inner_splits"],
                cfg["seed"], 1, params={"model__alpha": alpha},
            )  # fmt: skip
            pos, neg = (
                (coefs > stability.ZERO).mean(0),
                (coefs < -stability.ZERO).mean(0),
            )
            path.append(
                {"model": name, "alpha": alpha,
                 "share_sign_stable": float(np.mean(np.maximum(pos, neg) >= 0.95)),
                 "n_sign_stable": int(np.sum(np.maximum(pos, neg) >= 0.95)),
                 "median_coef_std": float(np.median(coefs.std(0, ddof=1))),
                 "max_coef_std": float(np.max(coefs.std(0, ddof=1)))}
            )  # fmt: skip
    pd.DataFrame(path).to_csv(out / "stability_path.csv", index=False)

    collinearity = {
        "full": stability.rank_and_condition(sets["full"]),
        "fractions_without_Fe": stability.rank_and_condition(
            fractions.drop(columns="Fe")
        ),
        "physical": stability.rank_and_condition(sets["physical"]),
    }
    (out / "collinearity.json").write_text(json.dumps(collinearity, indent=2))
    pd.DataFrame(
        {k: stability.vif(sets[k]) for k in ("full", "physical")}
        | {"fractions_without_Fe": stability.vif(
            fractions.drop(columns="Fe").add_prefix("x_"))}
    ).to_csv(out / "vif.csv", index_label="feature")  # fmt: skip
    reference_sensitivity(models, sets, y, fractions).to_csv(
        out / "reference_sensitivity.csv", index=False
    )


def reference_sensitivity(models, sets, y, fractions) -> pd.DataFrame:
    """Как коэффициент элемента (МПа на 1 ат.%) зависит от набора признаков."""
    variants = {
        "только этот элемент": None,
        "доли, основа Fe": fractions.drop(columns="Fe"),
        "доли, основа Ni": fractions.drop(columns="Ni"),
        "доли + дескрипторы, МНК": sets["full"],
    }
    rows = []
    for element in ["C", "Al", "Ti", "Cr", "Co", "Ni", "Mo", "V"]:
        for label, X in variants.items():
            if X is None:
                X = fractions[[element]]
            X = X.rename(columns=lambda c: c if c.startswith(("x_", "mean_", "std_"))
                         else f"x_{c}")  # fmt: skip
            if f"x_{element}" not in X:
                continue
            m = models["ols_full"].pipeline.fit(X, y)
            raw = m["model"].coef_ / m["scale"].scale_
            rows.append(
                {
                    "element": element,
                    "features": label,
                    "MPa_per_at_percent": raw[list(X).index(f"x_{element}")] / 100,
                }
            )
        cv = KFold(5, shuffle=True, random_state=0)
        m = fit_search(models["ridge"], sets["full"], y, cv).best_estimator_
        if f"x_{element}" in sets["full"]:
            raw = m["model"].coef_ / m["scale"].scale_
            rows.append(
                {
                    "element": element,
                    "features": "доли + дескрипторы, Ridge",
                    "MPa_per_at_percent": raw[list(sets["full"]).index(f"x_{element}")]
                    / 100,
                }
            )
    return pd.DataFrame(rows)


def stage_holdout(cfg, models, sets, y, fractions, out):
    masks = regime_masks(
        fractions, y, cfg["holdout_quantile"], cfg["n_clusters"], cfg["seed"]
    )
    info = []
    for name, mask in masks.items():
        row = {
            "regime": name,
            "n_test": int(mask.sum()),
            "y_mean_test": y[mask].mean(),
            "y_mean_train": y[~mask].mean(),
        }
        for e in ["C", "Ti", "Cr", "Co", "Ni", "Mo"]:
            row[f"{e}_at%_test"] = 100 * fractions[e][mask].mean()
            row[f"{e}_at%_train"] = 100 * fractions[e][~mask].mean()
        info.append(row)
    pd.DataFrame(info).to_csv(out / "holdout_regimes.csv", index=False)
    names = ["mean", "ols_full", "physical", "poly_ridge", "ridge", "lasso", "enet"]
    print("Отложенные режимы")
    run_holdouts(
        {n: models[n] for n in names}, sets, y, masks, cfg["n_random_holdouts"],
        cfg["inner_splits"], cfg["seed"], cfg["n_jobs"],
    ).to_csv(out / "holdout.csv", index=False)  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    fractions, y, elements, sets = load_all(cfg)
    models = build_models(cfg["grids"])
    stages = STAGES if args.stage == "all" else [args.stage]
    if "cv" in stages:
        stage_cv(cfg, models, sets, y, args.out)
    if "curves" in stages:
        stage_curves(cfg, models, sets, y, args.out)
    if "stability" in stages:
        stage_stability(cfg, models, sets, y, fractions, elements, args.out)
    if "holdout" in stages:
        stage_holdout(cfg, models, sets, y, fractions, args.out)
    meta = {
        "config": cfg,
        "data_sha256": data.DATA_SHA256,
        "elements_sha256": hashlib.sha256(
            (data.RAW / "elements.csv").read_bytes()
        ).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            n: version(n) for n in ("numpy", "pandas", "scipy", "scikit-learn")
        },
    }
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
