import numpy as np

from hexleg import model as M
from hexleg import sim
from hexleg.data import TARGETS, feature_columns


def test_mpc_respects_joint_limits():
    mpc = sim.MPC()
    q = np.deg2rad([0, 80, -100])
    ref = np.tile(np.deg2rad([60, 120, -200]), (10, 1))     # заведомо за лимитами
    for j in range(3):
        u = mpc(j, q, q[j], ref[:, j])
        assert sim.Q_LIM[j, 0] - 1e-9 <= u <= sim.Q_LIM[j, 1] + 1e-9


def test_mlp_fits_and_beats_zero_predictor():
    df = sim.gen_mpc(np.random.default_rng(2), n_ep=10, n=120)
    X, Y = df[feature_columns(df)], df[TARGETS]
    m = M.build_mlp((32,), max_iter=80).fit(X, Y)
    pred_err = M.rmse_deg(m, X, Y)
    zero_err = np.rad2deg(np.sqrt((Y.values ** 2).mean(0)))
    assert (pred_err < zero_err).all()
