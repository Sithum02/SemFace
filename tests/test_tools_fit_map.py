import numpy as np

from semface.code import ARKIT_INDEX
from semface.code.arkit_to_flame import ArkitToFlame
from tools.fit_map_synth import correct_gains, fit, sample


def _pairs(n=400, seed=0):
    """Synthetic pairs where FLAME jaw-x = 0.5 * jawOpen exactly."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 0.5, (n, 52)).astype(np.float32)
    J = np.zeros((n, 3), np.float32)
    J[:, 0] = 0.5 * X[:, ARKIT_INDEX["jawOpen"]]
    return {"blend": X, "expression": rng.normal(0, 0.01, (n, 100)).astype(np.float32), "jaw_pose": J,
            "eye_pose": np.zeros((n, 6), np.float32), "identity": np.zeros(n, np.int32)}


def test_fit_recovers_linear_jaw():
    m = fit(_pairs(), ridge=1e-6, holdout=0.2, seed=0)
    assert m.meta["r2_holdout"]["jaw_pose"] > 0.99
    assert abs(m.meta["jaw_open_slope"] - 1.0) < 0.02


def test_correct_gains_scales_rows_and_keeps_bias():
    m = ArkitToFlame(np.ones((52, 109), np.float32), np.full(109, 0.5, np.float32), 100)
    loop = {"jawOpen": {"slope": 0.5, "corr": 0.9}, "mouthPucker": {"slope": 0.2, "corr": 0.1},
            "eyeBlinkLeft": {"slope": 0.01, "corr": 0.9}, "mouthSmileLeft": {"slope": 1.1, "corr": 0.9}}
    out, applied = correct_gains(m, loop, damping=1.0)
    # pucker untouched (corr too low), smile inside the deadband, blink capped at 3
    assert applied == {"jawOpen": 2.0, "eyeBlinkLeft": 3.0}
    assert np.allclose(out.W[ARKIT_INDEX["jawOpen"]], 2.0)
    assert np.allclose(out.W[ARKIT_INDEX["mouthPucker"]], 1.0)
    assert np.allclose(out.b, m.b)
    out2, _ = correct_gains(out, {"jawOpen": {"slope": 0.64, "corr": 0.9}})   # default damping 0.5
    assert out2.meta["input_gain"]["jawOpen"] == 2.5             # 2.0 * 0.64**-0.5, cumulative record


def test_correct_gains_symmetric_pairs_share_one_gain():
    m = ArkitToFlame(np.ones((52, 109), np.float32), None, 100)
    loop = {"eyeLookInLeft": {"slope": 0.25, "corr": 0.9}, "eyeLookInRight": {"slope": 1 / 9, "corr": 0.9},
            "browOuterUpLeft": {"slope": 0.25, "corr": 0.9}, "jawOpen": {"slope": 0.25, "corr": 0.9}}
    out, applied = correct_gains(m, loop, damping=0.5, symmetric=True)
    # In: 2 and 3 -> sqrt(6) each; brow: 2 and an uncorrected right (1) -> sqrt(2) each; jaw has no pair
    assert applied["eyeLookInLeft"] == applied["eyeLookInRight"] == round(6 ** 0.5, 3)
    assert applied["browOuterUpLeft"] == applied["browOuterUpRight"] == round(2 ** 0.5, 3)
    assert applied["jawOpen"] == 2.0
    assert np.allclose(out.W[ARKIT_INDEX["browOuterUpRight"]], 2 ** 0.5)
    assert np.allclose(out.W[ARKIT_INDEX["mouthPucker"]], 1.0)


def test_sample_respects_pose_range():
    seeds = {"expression": np.zeros((5, 100), np.float32), "jaw_pose": np.zeros((5, 3), np.float32),
             "eye_pose": np.zeros((5, 6), np.float32)}
    rng = np.random.default_rng(0)
    poses = np.array([sample(seeds, rng, lambda p6: np.zeros(3, np.float32), (40, 10, 5))[1] for _ in range(300)])
    assert np.abs(poses[:, 0]).max() <= 40 and np.abs(poses[:, 0]).max() > 30
    assert np.abs(poses[:, 1]).max() <= 10 and np.abs(poses[:, 2]).max() <= 5
