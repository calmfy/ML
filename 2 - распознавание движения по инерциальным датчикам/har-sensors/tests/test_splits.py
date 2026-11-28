import numpy as np
import pytest

from har_sensors.splits import (
    cv_splits,
    official_split,
    random_subject_split,
    random_window_split,
)


def _with_row_ids(ds):
    """Первый столбец -> уникальный номер строки, чтобы проверять непересечение окон."""
    from dataclasses import replace

    n_tr = len(ds.y_train)
    X_tr, X_te = ds.X_train.copy(), ds.X_test.copy()
    X_tr[:, 0] = np.arange(n_tr)
    X_te[:, 0] = np.arange(n_tr, n_tr + len(ds.y_test))
    return replace(ds, X_train=X_tr, X_test=X_te)


def test_official_split_is_by_subject(ds):
    sp = official_split(ds)
    assert not set(sp.g_train.tolist()) & set(sp.g_test.tolist())


def test_random_window_split_sizes_stratified_disjoint(ds):
    ds = _with_row_ids(ds)
    sp = random_window_split(ds, seed=1)
    assert len(sp.y_test) == len(ds.y_test)
    assert len(sp.y_train) + len(sp.y_test) == len(ds.y_train) + len(ds.y_test)
    assert not set(sp.X_train[:, 0]) & set(sp.X_test[:, 0])
    # окна одних и тех же людей есть и в train, и в test — в этом смысл «утечки»
    assert set(sp.g_train.tolist()) & set(sp.g_test.tolist())
    counts = np.bincount(sp.y_test)[1:]
    assert counts.max() - counts.min() <= 1  # стратификация (классы поровну)


def test_random_window_split_deterministic(ds):
    a, b = random_window_split(ds, 5), random_window_split(ds, 5)
    np.testing.assert_array_equal(a.X_test, b.X_test)
    c = random_window_split(ds, 6)
    assert not np.array_equal(a.X_test, c.X_test)


def test_random_subject_split_keeps_people_whole(ds):
    sp = random_subject_split(ds, seed=2)
    assert not set(sp.g_train.tolist()) & set(sp.g_test.tolist())
    assert len(np.unique(sp.g_test)) == len(np.unique(ds.s_test))
    assert len(sp.y_train) + len(sp.y_test) == len(ds.y_train) + len(ds.y_test)
    assert sorted(np.unique(sp.y_train)) == sorted(np.unique(sp.y_test)) == [1, 2, 3, 4, 5, 6]


def test_subject_cv_never_splits_a_person(ds):
    sp = official_split(ds)
    folds = cv_splits("subject", sp.y_train, sp.g_train, n_folds=3, seed=0)
    assert len(folds) == 3
    seen = []
    for tr, va in folds:
        assert not set(sp.g_train[tr].tolist()) & set(sp.g_train[va].tolist())
        seen.extend(va.tolist())
    assert sorted(seen) == list(range(len(sp.y_train)))  # каждое окно в валидации ровно раз


def test_window_cv_mixes_people_by_design(ds):
    sp = official_split(ds)
    tr, va = cv_splits("window", sp.y_train, sp.g_train, n_folds=3, seed=0)[0]
    assert set(sp.g_train[tr].tolist()) & set(sp.g_train[va].tolist())


def test_unknown_scheme_rejected(ds):
    sp = official_split(ds)
    with pytest.raises(ValueError):
        cv_splits("other", sp.y_train, sp.g_train, 3, 0)
