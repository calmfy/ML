"""PCA: дисперсия, реконструкция, сведения о состояниях и перенос на новый блок."""

import numpy as np
import pandas as pd

from drive_factors import core, data


def curves(d, cfg, out):
    """Дисперсия и ошибка реконструкции для всех масштабирований и выборок."""
    rows, summary = [], []
    for seed in range(cfg["n_repeats"]):
        train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], seed)
        for name in cfg["scalers"]:
            s, pca = core.fit_pca(d.X[train], name)
            Z_train, Z_test = s.transform(d.X[train]), s.transform(d.X[test])
            on_train = core.reconstruction_errors(pca, Z_train)
            on_test = core.reconstruction_errors(pca, Z_test)
            cumulative = np.r_[0.0, np.cumsum(pca.explained_variance_ratio_)]
            for k in range(data.N_FEATURES + 1):
                rows.append(
                    {
                        "seed": seed,
                        "scaler": name,
                        "k": k,
                        "cumulative_variance_train": cumulative[k],
                        "rel_error_train": on_train["relative"][k],
                        "rel_error_test": on_test["relative"][k],
                        "median_row_error_train": on_train["median_row"][k],
                        "median_row_error_test": on_test["median_row"][k],
                    }
                )
            row = {"seed": seed, "scaler": name}
            for level in cfg["variance_levels"]:
                row[f"k_{round(100 * level)}"] = core.n_for_variance(pca, level)
            row["k_parallel"] = core.parallel_analysis(Z_train, 30, seed)[0]
            summary.append(row)
    pd.DataFrame(rows).to_csv(out / "pca_curves.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "pca_components.csv", index=False)


def information(d, cfg, out):
    """Точность классификаторов на k компонентах и на всех 48 признаках."""
    rows = []
    for seed in range(cfg["n_repeats"]):
        train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], seed)
        y_train, y_test = d.state[train], d.state[test]
        s, pca = core.fit_pca(d.X[train])
        Z_train, Z_test = s.transform(d.X[train]), s.transform(d.X[test])
        T_train, T_test = pca.transform(Z_train), pca.transform(Z_test)
        for name in core.PROBES:
            score = core.probe(name, Z_train, y_train, Z_test, y_test)
            rows.append({"seed": seed, "probe": name, "space": "features", "k": 48,
                         **score})  # fmt: skip
            for k in cfg["probe_components"]:
                score = core.probe(name, T_train[:, :k], y_train, T_test[:, :k], y_test)
                rows.append({"seed": seed, "probe": name, "space": "pca", "k": k,
                             **score})  # fmt: skip
        # Другие масштабирования: только k для 95 % дисперсии и все признаки.
        for scaler in cfg["scalers"][1:]:
            s2, p2 = core.fit_pca(d.X[train], scaler)
            A, B = s2.transform(d.X[train]), s2.transform(d.X[test])
            k = core.n_for_variance(p2, 0.95)
            for name in core.PROBES:
                score = core.probe(name, A, y_train, B, y_test)
                space = f"features:{scaler}"
                rows.append({"seed": seed, "probe": name, "space": space,
                             "k": 48, **score})  # fmt: skip
                score = core.probe(
                    name, p2.transform(A)[:, :k], y_train,
                    p2.transform(B)[:, :k], y_test,
                )  # fmt: skip
                rows.append({"seed": seed, "probe": name, "space": f"pca95:{scaler}",
                             "k": k, **score})  # fmt: skip
        print(f"  информация: выборка {seed}", flush=True)
    pd.DataFrame(rows).to_csv(out / "information.csv", index=False)


def unseen_block(d, cfg, out):
    """Leave-one-block-out против случайного разбиения того же размера."""
    rows = []
    for held in range(1, len(data.BLOCK_SIZES) + 1):
        train, test = data.block_split(
            d, held, cfg["n_train"], cfg["n_test"], cfg["seed"]
        )
        random = data.random_split(d, cfg["n_train"], len(test), cfg["seed"] + held)
        for kind, (tr, te) in (("block", (train, test)), ("random", random)):
            s, pca = core.fit_pca(d.X[tr])
            A, B = s.transform(d.X[tr]), s.transform(d.X[te])
            k95 = core.n_for_variance(pca, 0.95)
            error = core.reconstruction_errors(pca, B)
            spaces = {
                "features": (A, B),
                "pca95": (pca.transform(A)[:, :k95], pca.transform(B)[:, :k95]),
            }
            for space, (a, b) in spaces.items():
                for name in core.PROBES:
                    score = core.probe(name, a, d.state[tr], b, d.state[te])
                    rows.append(
                        {
                            "held": held,
                            "kind": kind,
                            "space": space,
                            "probe": name,
                            "k95": k95,
                            "n_test": len(te),
                            "rel_error_k95": error["relative"][k95],
                            "median_row_error_k95": error["median_row"][k95],
                            **score,
                        }
                    )
        print(f"  новый блок: {held}", flush=True)
    pd.DataFrame(rows).to_csv(out / "unseen_block.csv", index=False)


def components(d, cfg, out):
    """Основная выборка: нагрузки, что объясняет каждая компонента, близость
    состояний."""
    train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], cfg["seed"])
    s, pca = core.fit_pca(d.X[train])
    both = np.r_[train, test]
    T = pca.transform(s.transform(d.X[both]))
    k95 = core.n_for_variance(pca, 0.95)
    state, block = d.state[both], d.block[both]
    cell = state * 100 + block
    pd.DataFrame(
        {
            "component": np.arange(1, 49),
            "variance_ratio": pca.explained_variance_ratio_,
            "eta2_state": core.eta_squared(T, state),
            "eta2_block": core.eta_squared(T, block),
            "eta2_state_x_block": core.eta_squared(T, cell),
        }
    ).to_csv(out / "pca_eta.csv", index=False)
    pd.DataFrame(
        pca.components_.T,
        index=data.feature_names(),
        columns=[f"PC{i}" for i in range(1, 49)],
    ).to_csv(out / "pca_loadings.csv", index_label="feature")
    # Какие признаки хуже всего восстанавливаются при k95.
    Z = s.transform(d.X[test])
    P = pca.components_[:k95]
    residual = Z - (pca.mean_ + (Z - pca.mean_) @ P.T @ P)
    pd.DataFrame(
        {
            "feature": data.feature_names(),
            "rel_error": (residual**2).sum(0) / ((Z - pca.mean_) ** 2).sum(0),
            "median_abs_residual": np.median(np.abs(residual), axis=0),
        }
    ).to_csv(out / "pca_feature_error.csv", index=False)
    C = np.corrcoef(s.transform(d.X[train]), rowvar=False)
    np.save(out / "correlation.npy", C)


def pairs(d, cfg, out):
    """Какие состояния смешиваются: матрицы ошибок 5NN по выборкам."""
    rows = []
    for seed in range(cfg["n_repeats"]):
        train, test = data.random_split(d, cfg["n_train"], cfg["n_test"], seed)
        s, pca = core.fit_pca(d.X[train])
        A, B = s.transform(d.X[train]), s.transform(d.X[test])
        k95 = core.n_for_variance(pca, 0.95)
        T, U = pca.transform(A), pca.transform(B)
        for space, a, b in (
            ("pc2", T[:, :2], U[:, :2]),
            ("pca95", T[:, :k95], U[:, :k95]),
            ("features", A, B),
        ):
            model = core.clone(core.PROBES["knn"]).fit(a, d.state[train])
            pred = model.predict(b)
            for i in range(1, 12):
                mask = d.state[test] == i
                for j in range(1, 12):
                    rows.append(
                        {"seed": seed, "space": space, "true": i, "pred": j,
                         "share": float(np.mean(pred[mask] == j))}
                    )  # fmt: skip
        # Расстояния между центрами в единицах внутриклассового разброса.
        for space, a in (("pc2", T[:, :2]), ("pca95", T[:, :k95])):
            y = d.state[train]
            centres = {i: np.median(a[y == i], axis=0) for i in range(1, 12)}
            spread = {
                i: np.median(np.linalg.norm(a[y == i] - centres[i], axis=1))
                for i in centres
            }
            for i in range(1, 12):
                for j in range(i + 1, 12):
                    distance = np.linalg.norm(centres[i] - centres[j])
                    rows.append(
                        {"seed": seed, "space": f"dist:{space}", "true": i,
                         "pred": j,
                         "share": float(distance / (spread[i] + spread[j]))}
                    )  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "state_pairs.csv", index=False)


def run(d, cfg, out):
    curves(d, cfg, out)
    components(d, cfg, out)
    pairs(d, cfg, out)
    information(d, cfg, out)
    unseen_block(d, cfg, out)
