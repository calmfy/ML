import numpy as np
import pytest

from concrete_strength import data
from concrete_strength.late_stage import late_split


@pytest.fixture(scope="module")
def d():
    return data.load()


def test_shape_and_groups(d):
    assert d.table.shape == (1030, 9)
    assert d.record.max() + 1 == 996
    assert d.exact_mix.max() + 1 == 428
    assert d.mix.max() + 1 == 408


def test_age_bins_edges():
    ages = np.array([1, 3, 7, 14, 28, 56, 90, 100, 120, 365])
    assert data.age_bins(ages).tolist() == [0, 0, 1, 2, 3, 4, 5, 5, 6, 6]


@pytest.mark.parametrize("split", ["record", "mix"])
def test_folds_keep_groups_together(d, split):
    rows = np.arange(len(d.table))
    groups = getattr(d, split)
    tested = []
    for train, test in data.folds(d, rows, split, 5, 0):
        assert not set(groups[train]) & set(groups[test])
        assert not set(train) & set(test)
        counts = np.bincount(data.age_bins(d.table.age.to_numpy()[test]), minlength=7)
        assert counts.min() >= 8  # каждая группа возраста есть в каждом блоке
        tested.extend(test)
    assert sorted(tested) == rows.tolist()


def test_inner_folds_stay_inside_given_rows(d):
    rows = np.arange(0, 1030, 2)
    for train, test in data.folds(d, rows, "record", 4, 1):
        assert set(train) | set(test) <= set(rows)


def test_late_split(d):
    age = d.table.age.to_numpy()
    train, test = late_split(age, 100)
    assert age[train].max() <= 100 < age[test].min()
    assert len(test) == 62


def test_wrong_file_is_rejected(tmp_path):
    path = tmp_path / data.FILE_NAME
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="контрольная сумма"):
        data.load(path)
    with pytest.raises(FileNotFoundError):
        data.load(tmp_path / "нет.xls")
