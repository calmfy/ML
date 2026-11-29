import numpy as np

from hexleg import sim
from hexleg.data import TARGETS, feature_columns, split_by_episode


def small_mpc():
    return sim.gen_mpc(np.random.default_rng(1), n_ep=6, n=60)


def test_columns_and_no_nans():
    df = small_mpc()
    assert df.isna().sum().sum() == 0
    feats = feature_columns(df)
    assert len(feats) == 12 + 3 * len(sim.REF_IDX)
    assert not set(feats) & set(TARGETS)      # цели не попали во входы
    assert not any(c.endswith("_next") for c in feats)


def test_split_by_episode_has_no_leakage():
    df = small_mpc()
    p = split_by_episode(df, 0.5, 0.17, seed=0)
    sets = [set(v.episode) for v in p.values()]
    assert sum(len(s) for s in sets) == df.episode.nunique()
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])


def test_ik_fk_roundtrip():
    q = np.deg2rad([10, 30, -60])
    assert np.allclose(sim.ik(sim.fk(q)), q, atol=1e-6)


def test_encoder_quantization():
    rng = np.random.default_rng(0)
    s = sim.Servo(rng, 0.02)
    v = s.read(0.3) / sim.RAD_PER_TICK
    assert abs(v - round(v)) < 1e-9
