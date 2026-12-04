"""Числа, набранные в тексте отчёта вручную, и актуальность отчёта."""

import numpy as np
import pandas as pd
import pytest

from concrete_strength import assemble, data
from concrete_strength.run import ROOT

read = assemble.read


@pytest.fixture(scope="module")
def d():
    return data.load()


def test_report_is_up_to_date():
    template = (ROOT / "report" / "template.md").read_text(encoding="utf-8")
    report = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert assemble.render(template, assemble.values()) == report


def test_report_figures_exist():
    report = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
    lines = [line for line in report.splitlines() if line.startswith("![")]
    assert len(lines) == 13
    for line in lines:
        assert (ROOT / "report" / line.split("](")[1].rstrip(")")).exists()


def test_data_numbers(d):
    t = d.table
    means = t.groupby("age").strength.mean()
    assert [round(means[a], 1) for a in (56, 90, 91)] == [51.9, 40.5, 69.8]
    repeated = t.groupby([d.exact_mix, t.age]).strength.agg(["size", "min", "max"])
    worst = repeated.loc[(repeated["max"] - repeated["min"]).idxmax()]
    assert (worst["size"], round(worst["min"], 1), round(worst["max"], 1)) == (
        4,
        22.9,
        55.9,
    )


def test_cross_validation_numbers():
    c = read("cv_scores")
    mean = c.groupby(["split", "features", "model"]).rmse.mean()
    expected = {
        ("record", "physical", "mlp"): 4.84,
        ("record", "physical", "ridge"): 7.14,
        ("mix", "physical", "mlp"): 6.18,
        ("mix", "physical", "ridge"): 7.29,
        ("record", "raw", "ridge"): 10.46,
        ("record", "log_age", "ridge"): 7.18,
    }
    for key, value in expected.items():
        assert mean[key] == pytest.approx(value, abs=0.005)
    folds = c.pivot_table(
        index=["split", "repeat", "fold"], columns=["features", "model"], values="rmse"
    ).loc["record"]
    for name in assemble.FEATURES:
        assert (folds[name, "ridge"] > folds[name, "mlp"]).all()
    new = mean.loc["mix"].xs("mlp", level="model").drop("-", errors="ignore")
    assert new.max() - new.min() < 0.25
    assert c[c.model != "mean"].converged.astype(bool).all()


def test_regularisation_numbers():
    path = read("l2_path").set_index(["width", "alpha"])
    assert round(path.valid_rmse[32, 3.0], 1) == 5.2
    assert round(path.valid_rmse[32, 10.0], 1) == 6.0
    assert path.valid_rmse.idxmin() == (16, 0.01)
    assert round(path.valid_rmse.min(), 2) == 4.68
    assert path.converged_share[16, 0.01] < 1
    assert path.valid_rmse[32].idxmin() == 1.0
    assert read("wide").valid_rmse.min() > path.valid_rmse.min()


def test_trend_numbers():
    med = read("trend_summary").groupby(["features", "model"]).median(numeric_only=True)
    assert round(100 * med.share_violating["physical", "mlp"]) == 2
    assert round(100 * med.share_violating["raw", "mlp"]) == 56
    assert round(100 * med.share_water_rise["physical", "mlp"]) == 32
    ridge = med.xs("ridge", level="model")
    assert (ridge.share_violating == 0).all()
    assert (ridge.share_water_rise == 0).all()
    water = med.share_water_rise
    assert water["physical", "mlp"] < 0.55 * water["log_age", "mlp"]


def test_late_numbers(d):
    for features in assemble.FEATURES:
        excluded, clamp = assemble.late_values(features, "mlp", 100)
        assert clamp < excluded.median()
    for cut in (100, 56):
        excluded, clamp = assemble.late_values("physical", "mlp", cut)
        assert clamp < excluded.median()
    excluded, clamp = assemble.late_values("physical", "mlp", 28)
    assert excluded.median() < clamp
    for cut in (100, 56, 28):
        raw = assemble.late_values("raw", "ridge", cut)[0].iloc[0]
        assert 60 < raw < 90
    late = read("late_scores")
    assert 1 - late.converged.dropna().astype(bool).mean() < 0.01
    for cut in (100, 56, 28):
        old = d.table.age > cut
        seen = np.isin(d.exact_mix[old], d.exact_mix[~old])
        assert seen.mean() > 0.95


def test_compared_models_numbers():
    s = read("compare_scores")
    per = s.groupby(["split", "holdout", "model"])[["val_rmse", "test_rmse"]].median()
    mean = per.groupby(["split", "model"]).test_rmse.mean()
    expected = {
        ("record", "boost"): 3.25,
        ("mix", "boost"): 5.44,
        ("record", "mlp"): 4.76,
        ("mix", "mlp"): 6.23,
        ("record", "mlp_deep"): 4.35,
        ("mix", "mlp_deep"): 5.96,
    }
    for key, value in expected.items():
        assert mean[key] == pytest.approx(value, abs=0.005)
    for split in ("record", "mix"):
        assert mean[split].drop("mean").idxmin() == "boost"
    fitted = per[per.index.get_level_values("model") != "mean"]
    for _, g in fitted.groupby(level=["split", "holdout"]):
        assert g.val_rmse.idxmin()[2] == "boost"
    assert s.groupby(["split", "holdout"]).n_test.first().min() >= 200


def test_architecture_claims():
    a = read("compare_arch")
    mix = a[a.split == "mix"].copy()
    mix["depth"] = mix.layers.map(lambda text: text.count(",") + 1)
    test = mix.groupby(["layers", "activation", "depth", "holdout"]).test_rmse.median()
    by = test.groupby(["layers", "activation", "depth"]).mean().reset_index()
    depth = by.groupby("depth").test_rmse.mean()
    assert depth[1] < depth[2] < depth[3]
    wins = by.pivot(index="layers", columns="activation", values="test_rmse")
    assert (wins.relu < wins.tanh).sum() == 8


def test_cluster_numbers(d):
    c = read("clusters").set_index("mix")
    assert len(c) == d.exact_mix.max() + 1
    scan = read("cluster_scan")
    chosen = scan[scan.chosen].set_index("method")
    assert int(chosen.loc["kmeans", "n_clusters"]) == 9
    assert chosen.loc["dbscan", "param"] == pytest.approx(1.3)
    assert (c.dbscan == -1).sum() == 86
    assert chosen.silhouette.max() < 0.3
    sizes = c[c.group.notna()].groupby("group").size()
    assert (sizes >= 10).sum() == 7


def test_age_numbers():
    observed = read("age_observed").set_index("age")
    assert observed.loc[3.0, "median"] == pytest.approx(0.46, abs=0.005)
    assert observed.loc[365.0, "median"] == pytest.approx(1.21, abs=0.005)
    laws = read("age_laws")
    median = laws.groupby("law").rmse.median()
    assert median["log"] < median["saturation"] < median["power"]
    models = read("age_models")
    late = models[np.isclose(models.age, 365.0)].groupby(["features", "model"])[
        "median"
    ]
    assert late.median().min() > 1.4


def test_nested_architecture_claims():
    """Числа и утверждения раздела 10б, набранные в тексте вручную."""
    a = read("arch_cv_scores")
    index = ["repeat", "fold"]
    assert a[index].drop_duplicates().shape[0] == 10  # 5 внешних блоков x 2 повтора
    # те же внешние блоки, что в основной проверке: базовая MLP берёт её параметры
    cv = read("cv_scores")
    cv = cv[(cv.split == "mix") & (cv.features == "physical") & (cv.model == "mlp")]
    base = a[a.name == "mlp_tanh_1"].groupby(index).agg(width=("layers", "first"))
    assert len(base) == len(cv) == 10
    blocks = a.groupby(["group", "name"] + index, as_index=False).rmse.mean()
    by = blocks[blocks.group == "architecture"].groupby("name").rmse.mean()
    ridge = read("cv_scores")
    ridge = ridge[(ridge.split == "mix") & (ridge.features == "physical")]
    ridge = ridge[ridge.model == "ridge"].rmse.mean()
    assert by.max() < ridge  # любая архитектура лучше Ridge
    relu, tanh = by[by.index.str.endswith("relu")], by[by.index.str.endswith("tanh")]
    pairs = pd.DataFrame(
        {
            "relu": relu.rename(lambda n: n.split("|")[0]),
            "tanh": tanh.rename(lambda n: n.split("|")[0]),
        }
    )
    assert (pairs.relu < pairs.tanh).all()  # "9 из 9"
    depth = by.groupby(
        [by.index.str.split("|").str[1], by.index.str.count("-") + 1]
    ).mean()
    assert abs(depth["relu", 2] - depth["relu", 1]) < 0.1  # второй слой ничего не даёт
    assert (
        depth["relu", 3] - depth["relu", 2] > 0.2
        and depth["tanh", 3] > depth["tanh", 2]
    )
    selected = a[(a.group == "selected") & (a.name == "all") & (a.init == 0)]
    assert (selected.activation == "relu").all()
    assert (selected.alpha == max(assemble.config()["deep"]["alphas"])).all()
    inner = blocks[blocks.group == "architecture"].merge(
        a[a.group == "architecture"]
        .groupby(["name"] + index, as_index=False)
        .inner_rmse.first(),
        on=["name"] + index,
    )
    mean = inner.groupby("name")[["rmse", "inner_rmse"]].mean()
    assert (mean.inner_rmse > mean.rmse).all()  # проверка выше теста у всех 18
