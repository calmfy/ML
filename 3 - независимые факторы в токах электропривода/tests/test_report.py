"""Ограничения задания и числа, набранные в тексте отчёта вручную."""

import numpy as np
import pytest

from drive_factors import assemble
from drive_factors.run import ROOT, load_config

read = assemble.read


def test_config_respects_limits(tmp_path):
    cfg = load_config(ROOT / "configs" / "main.toml")
    assert cfg["n_train"] + cfg["n_test"] <= 8000
    text = (ROOT / "configs" / "main.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace("n_cluster = 1199", "n_cluster = 1300"))
    with pytest.raises(ValueError):
        load_config(bad)


def test_sample_sizes_in_results():
    assert read("embedding_metrics").n_rows.max() <= 1000
    assert read("kmeans").n_rows.max() <= 1200
    assert read("fa_chosen").n_rows.max() <= 2000


def test_report_is_up_to_date():
    template = (ROOT / "report" / "template.md").read_text(encoding="utf-8")
    report = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert assemble.render(template, assemble.values()) == report


def test_report_figures_exist():
    report = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
    for line in report.splitlines():
        if line.startswith("!["):
            assert (ROOT / "report" / line.split("](")[1].rstrip(")")).exists()


def test_component_numbers():
    c = read("pca_components").groupby("scaler")
    z = c.get_group("standard")
    assert (z.k_95.min(), z.k_95.median(), z.k_95.max()) == (18, 20, 21)
    assert (z.k_99.median(), z.k_parallel.median()) == (25, 13)
    medians = c.k_95.median()
    assert [medians[s] for s in assemble.SCALERS] == [20, 9, 20, 20]
    robust = c.get_group("robust").k_95
    assert (robust.min(), robust.max()) == (1, 16)


def test_information_numbers():
    i = read("information")
    mean = i.groupby(["space", "probe", "k"]).accuracy.mean()
    assert mean["features", "lda", 48] == pytest.approx(0.856, abs=5e-4)
    assert mean["pca", "lda", 20] == pytest.approx(0.746, abs=5e-4)
    assert mean["features", "forest", 48] == pytest.approx(0.993, abs=5e-4)
    assert mean["pca", "forest", 48] == pytest.approx(0.835, abs=5e-4)
    drops = {"lda": 11.1, "forest": 19.4, "knn": 1.6}
    for probe, drop in drops.items():
        value = mean["features", probe, 48] - mean["pca", probe, 20]
        assert 100 * value == pytest.approx(drop, abs=0.05)
    at_11 = [mean["pca", p, 11] for p in assemble.PROBES]
    assert (round(min(at_11), 2), round(max(at_11), 2)) == (0.59, 0.75)
    cumulative = read("pca_curves").query("scaler == 'standard' and k == 11")
    assert cumulative.cumulative_variance_train.mean() == pytest.approx(0.8, abs=5e-3)


def test_component_state_and_block_numbers():
    e = read("pca_eta").set_index("component")
    assert round(e.eta2_block[1], 3) == 0.724
    assert round(e.eta2_state[1], 3) == 0.009
    assert e.eta2_state.loc[6:10].max() < 0.01


def test_unseen_block_differences():
    m = read("unseen_block").groupby(["space", "probe", "kind"]).accuracy.mean()
    expected = {
        ("features", "knn"): -21.2,
        ("features", "lda"): -6.6,
        ("features", "forest"): -16.9,
        ("pca95", "lda"): -3.7,
    }
    for (space, probe), value in expected.items():
        diff = m[space, probe, "block"] - m[space, probe, "random"]
        assert 100 * diff == pytest.approx(value, abs=0.05)
    assert round(m["features", "forest", "block"], 3) == 0.824


@pytest.mark.parametrize("space", ["pc2", "pca95", "features"])
def test_closest_pairs(space):
    values = assemble.pair_shares(space)
    top = sorted(values, key=values.get, reverse=True)
    assert top[:2] == [(2, 10), (1, 6)]
    if space == "pc2":
        assert (4, 8) in top[:6] and (3, 5) in top[:6]
        assert (4, 5) not in top[:6] and (5, 8) not in top[:6]
    else:
        assert {(4, 5), (5, 8)} <= set(top[:4])


def test_kmeans_numbers():
    k = read("kmeans").set_index("k")
    assert k.silhouette.idxmax() == 11
    assert round(k.ari_state[11], 3) == 0.061
    assert round(k.ari_block[11], 3) == 0.269
    labels = read("kmeans_labels")
    only_11 = [g for _, g in labels.groupby("k11").state if set(g) == {11}]
    assert len(only_11) == 2
    repeats = read("kmeans_repeats")
    best = repeats.loc[repeats.groupby("seed").silhouette.idxmax()]
    assert (best.k == 11).sum() == 4
    assert best[best.k == 2].smallest_cluster.tolist() == [1]


def test_correlated_pairs():
    corr = np.load(ROOT / "results" / "correlation.npy")
    assert (np.abs(np.triu(corr, 1)) > 0.98).sum() == 35
