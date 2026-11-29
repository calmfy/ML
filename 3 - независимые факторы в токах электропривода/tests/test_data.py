import numpy as np
import pytest

from drive_factors import data

HAS_DATA = (data.RAW / data.FILE_NAME).exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="нет файла данных")


def synthetic() -> data.Drive:
    state = np.repeat(np.arange(1, 12), data.PER_CLASS)
    X = np.zeros((len(state), data.N_FEATURES))
    return data.Drive(X, state, data.blocks_from_order(state))


def test_block_sizes_cover_one_state():
    assert sum(data.BLOCK_SIZES) == data.PER_CLASS
    assert len(data.BLOCK_SIZES) == 12


def test_blocks_require_contiguous_states():
    state = np.repeat(np.arange(1, 12), data.PER_CLASS)
    state[[0, -1]] = state[[-1, 0]]
    with pytest.raises(ValueError):
        data.blocks_from_order(state)


def test_stratified_is_balanced_without_repeats():
    d = synthetic()
    rng = np.random.default_rng(0)
    rows = data.stratified(np.arange(len(d.state)), d.state, 1199, rng)
    counts = np.bincount(d.state[rows])[1:]
    assert len(rows) == len(set(rows)) == 1199
    assert counts.max() - counts.min() <= 1


def test_random_split_is_disjoint():
    d = synthetic()
    train, test = data.random_split(d, 6000, 2000, seed=3)
    assert (len(train), len(test)) == (6000, 2000)
    assert not set(train) & set(test)


def test_block_split_holds_out_whole_block():
    d = synthetic()
    train, test = data.block_split(d, 7, 6000, 2000, seed=0)
    assert set(d.block[test]) == {7}
    assert 7 not in set(d.block[train])


def test_wrong_file_is_rejected(tmp_path):
    path = tmp_path / data.FILE_NAME
    path.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="контрольная сумма"):
        data.load(path)


def test_missing_file_has_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        data.load(tmp_path / "нет.txt")


@needs_data
def test_real_data_keeps_label_out_of_features():
    d = data.load()
    assert d.X.shape == (58509, 48)
    assert np.bincount(d.state)[1:].tolist() == [data.PER_CLASS] * 11
    assert not any(np.array_equal(column, d.state) for column in d.X.T)
