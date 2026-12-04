import json
from pathlib import Path

import pytest
from conftest import make_dataset

from har_sensors import experiments, plots, report
from har_sensors.config import Config, load_config
from har_sensors.run import main as run_main

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize("config", sorted(CONFIGS.glob("*.toml")), ids=lambda p: p.stem)
def test_shipped_configs_load(config):
    cfg = load_config(config)
    assert isinstance(cfg.logreg_C, tuple) and cfg.n_repeats >= 1


@pytest.mark.parametrize(
    "bad",
    [
        {"n_repeats": 0},
        {"cv_folds": 1},
        {"logreg_C": (0.0,)},
        {"knn_k": (0,)},
        {"corr_threshold": 1.0},
        {"pca_variance": 0.0},
        {"n_repeats": 2, "n_repeats_variants": 3},
    ],
)
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_unknown_config_key_rejected(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text("n_repeats = 1\nmystery = 3\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(cfg)


def test_end_to_end_on_synthetic_data(tmp_path):
    cfg = Config(
        n_repeats=2,
        n_repeats_variants=1,
        cv_folds=3,
        logreg_C=(0.1, 1.0),
        knn_k=(3, 7),
        variant_logreg_C=(1.0,),
        variant_knn_k=(5,),
        n_permutations=2,
        n_bootstrap=3,
        results_dir=str(tmp_path),
    )
    ds = make_dataset(n_train=6, n_test=3, per_class=6)
    experiments.stage_main(cfg, ds, tmp_path)
    experiments.stage_variants(cfg, ds, tmp_path)
    experiments.stage_interpret(cfg, ds, tmp_path)
    plots.make_all(tmp_path)
    report.write_tables(tmp_path)

    main = json.loads((tmp_path / "main.json").read_text(encoding="utf-8"))
    assert len(main["subject_repeats"]) == len(main["window_repeats"]) == 2
    off = main["official"]
    assert off["n_train_subjects"] == 6 and off["n_test_subjects"] == 3
    # схема по окнам завышает качество: окна одних людей есть в train и test
    for model in ("logreg", "knn"):
        win = sum(r[model]["test_accuracy"] for r in main["window_repeats"]) / 2
        assert win >= 0.5
    for name in (
        "fig1_confusion",
        "fig2_split_comparison",
        "fig3_group_importance",
        "fig4_family_importance",
        "fig5_correlation",
        "fig6_correlation_variants",
        "fig7_per_subject",
    ):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    assert "Сравнение схем разбиения" in (tmp_path / "tables.md").read_text(encoding="utf-8")


def test_cli_runs_requested_stage(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("har_sensors.run.load_har", lambda root: "ds")
    monkeypatch.setattr("har_sensors.run.data_checksums", lambda root: {})
    monkeypatch.setattr(experiments, "stage_main", lambda cfg, ds, out: seen.append("main"))
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'results_dir = "{tmp_path / "out"}"\n', encoding="utf-8")
    run_main(["main", "--config", str(cfg)])
    assert seen == ["main"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["seed"] == 0 and "config_sha256" in summary


def _tiny_cfg(tmp_path, **kw):
    base = dict(
        n_repeats=2,
        n_repeats_variants=1,
        cv_folds=3,
        logreg_C=(1.0,),
        knn_k=(5,),
        variant_logreg_C=(1.0,),
        variant_knn_k=(5,),
        results_dir=str(tmp_path),
    )
    return Config(**{**base, **kw})


def test_main_stage_resumes_after_interruption(tmp_path):
    ds = make_dataset(per_class=6)
    cfg = _tiny_cfg(tmp_path)
    experiments.stage_main(cfg, ds, tmp_path)
    full = experiments.load_json(tmp_path / "main.json")

    partial = {
        k: v for k, v in full.items() if k != "seconds"
    }  # имитация обрыва после 1-го повтора
    partial["subject_repeats"] = partial["subject_repeats"][:1]
    partial["window_repeats"] = partial["window_repeats"][:1]
    experiments.save_json(tmp_path / "main.json", partial)

    resumed = experiments.stage_main(cfg, ds, tmp_path)
    assert len(resumed["subject_repeats"]) == len(resumed["window_repeats"]) == 2
    assert resumed["subject_repeats"] == full["subject_repeats"]  # результаты воспроизводимы
    assert resumed["official"] == full["official"]


def test_changed_config_does_not_resume_stale_results(tmp_path):
    ds = make_dataset(per_class=6)
    experiments.stage_main(_tiny_cfg(tmp_path), ds, tmp_path)
    stale = experiments.load_json(tmp_path / "main.json")
    stale.pop("seconds")
    experiments.save_json(tmp_path / "main.json", stale)
    other = _tiny_cfg(tmp_path, knn_k=(3,))  # другой конфиг -> старые данные не берутся
    res = experiments.stage_main(other, ds, tmp_path)
    assert list(res["config"]["knn_k"]) == [3]
    assert all(r["knn"]["best_params"]["n_neighbors"] == 3 for r in res["window_repeats"])


def test_models_stage_resumes_and_feeds_plots_and_tables(tmp_path):
    cfg = Config(
        n_repeats=2,
        n_repeats_variants=1,
        n_repeats_models=1,
        cv_folds=3,
        logreg_C=(1.0,),
        knn_k=(3,),
        variant_logreg_C=(1.0,),
        variant_knn_k=(5,),
        n_permutations=2,
        n_bootstrap=3,
        tree_max_depth=(3,),
        tree_min_samples_leaf=(1,),
        rf_n_estimators=5,
        rf_max_features=(0.3,),
        rf_min_samples_leaf=(1,),
        hgb_learning_rate=(0.2,),
        hgb_max_depth=(3,),
        hgb_max_iter=3,
        results_dir=str(tmp_path),
    )
    ds = make_dataset(n_train=6, n_test=3, per_class=6)
    experiments.stage_main(cfg, ds, tmp_path)
    experiments.stage_variants(cfg, ds, tmp_path)
    experiments.stage_interpret(cfg, ds, tmp_path)
    partial = experiments.stage_models(cfg, ds, tmp_path, max_seconds=0.0)  # ничего не успели
    assert partial["complete"] is False
    res = experiments.stage_models(cfg, ds, tmp_path)
    assert res["complete"] is True
    assert set(res["official"]) == {"tree", "rf", "hgb"}
    assert len(res["subject_repeats"]) == len(res["window_repeats"]) == 1
    # те же seed, что в main -> те же случайные люди в test
    main = json.loads((tmp_path / "main.json").read_text(encoding="utf-8"))
    assert res["subject_repeats"][0]["test_subjects"] == main["subject_repeats"][0]["test_subjects"]
    again = experiments.stage_models(cfg, ds, tmp_path)
    assert again["job_seconds"] == res["job_seconds"]  # ничего не пересчитывалось
    plots.make_all(tmp_path)
    report.write_tables(tmp_path)
    for name in ("fig8_confusion_all_models", "fig9_models_split_comparison"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    assert "Градиентный бустинг" in (tmp_path / "tables.md").read_text(encoding="utf-8")
