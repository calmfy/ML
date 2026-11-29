"""Числа, набранные в тексте отчёта вручную, и актуальность отчёта."""

import numpy as np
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
    assert len(lines) == 8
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
