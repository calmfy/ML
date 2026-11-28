import numpy as np
import pytest
from conftest import NAMES, REAL_DATA, make_dataset, requires_real_data

from har_sensors.data import (
    Dataset,
    coarse_group,
    feature_family,
    group_indices,
    load_har,
)


def test_feature_family_and_coarse_group():
    assert feature_family("tBodyAcc-mean()-X") == "tBodyAcc"
    assert feature_family("fBodyBodyGyroMag-std()") == "fBodyGyroMag"  # опечатка набора
    assert feature_family("angle(tBodyAccMean,gravity)") == "angle"
    assert coarse_group("tGravityAccMag") == "gravity"
    assert coarse_group("fBodyAccJerk") == "acc_f"
    assert coarse_group("tBodyGyroJerkMag") == "gyro_t"
    assert coarse_group("angle") == "angle"


@pytest.mark.parametrize("coarse", [True, False])
def test_groups_partition_all_features(coarse):
    groups = group_indices(NAMES, coarse=coarse)
    flat = np.concatenate(list(groups.values()))
    assert sorted(flat.tolist()) == list(range(len(NAMES)))  # без пропусков и повторов


def test_dataset_rejects_overlapping_subjects(ds):
    with pytest.raises(ValueError, match="пересекаются"):
        Dataset(
            ds.X_train,
            ds.y_train,
            ds.s_train,
            ds.X_test,
            ds.y_test,
            ds.s_train[: len(ds.y_test)],
            ds.feature_names,
        )


def test_dataset_rejects_nan_and_bad_shapes(ds):
    bad = ds.X_train.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        Dataset(bad, ds.y_train, ds.s_train, ds.X_test, ds.y_test, ds.s_test, ds.feature_names)
    with pytest.raises(ValueError, match="одной длины"):
        Dataset(
            ds.X_train,
            ds.y_train[:-1],
            ds.s_train,
            ds.X_test,
            ds.y_test,
            ds.s_test,
            ds.feature_names,
        )
    with pytest.raises(ValueError, match="число признаков"):
        Dataset(
            ds.X_train,
            ds.y_train,
            ds.s_train,
            ds.X_test[:, :-1],
            ds.y_test,
            ds.s_test,
            ds.feature_names,
        )


def test_pooled_has_all_windows(ds):
    X, y, g = ds.pooled()
    assert len(X) == len(y) == len(g) == len(ds.y_train) + len(ds.y_test)


def test_subject_ids_are_not_features(ds):
    for j in range(ds.n_features):
        assert not np.array_equal(ds.X_train[:, j], ds.s_train)


@requires_real_data
def test_real_dataset_matches_documented_structure():
    real = load_har(REAL_DATA)
    assert real.X_train.shape == (7352, 561) and real.X_test.shape == (2947, 561)
    assert len(np.unique(real.s_train)) == 21 and len(np.unique(real.s_test)) == 9
    assert not set(real.s_train.tolist()) & set(real.s_test.tolist())
    assert sorted(np.unique(real.y_train).tolist()) == [1, 2, 3, 4, 5, 6]
    assert len(real.y_train) + len(real.y_test) == 10299
    for j in range(real.n_features):  # номер испытуемого не среди 561 признака
        assert not np.array_equal(real.X_train[:, j], real.s_train)


@requires_real_data
def test_real_feature_groups_partition_561():
    real = load_har(REAL_DATA)
    assert len(group_indices(real.feature_names, coarse=True)) == 6
    for coarse in (True, False):
        groups = group_indices(real.feature_names, coarse=coarse)
        assert sorted(np.concatenate(list(groups.values())).tolist()) == list(range(561))


def test_make_dataset_is_reproducible():
    a, b = make_dataset(seed=3), make_dataset(seed=3)
    np.testing.assert_array_equal(a.X_train, b.X_train)
