import numpy as np
import pytest

from semface.code import ARKIT_INDEX, SemanticCode
from semface.code.calibration import MAX_NEUTRAL, NeutralCalibration, neutral_frames, neutral_score


def test_rest_maps_to_zero_and_full_to_one():
    n = np.full(52, 0.3, np.float32)
    c = NeutralCalibration(n)
    assert np.allclose(c.apply(n), 0)
    assert np.allclose(c.apply(np.ones(52)), 1)
    assert np.allclose(c.apply(np.zeros(52)), 0)          # below rest clips to 0
    mid = c.apply(np.full(52, 0.65))
    assert np.allclose(mid, 0.5)


def test_invert_round_trip():
    rng = np.random.default_rng(0)
    c = NeutralCalibration(rng.uniform(0, 0.5, 52))
    b = c.neutral + rng.uniform(0, 1, 52) * (1 - c.neutral)
    assert np.allclose(c.invert(c.apply(b)), b, atol=1e-6)


def test_neutral_is_capped():
    c = NeutralCalibration(np.ones(52))
    assert c.neutral.max() <= MAX_NEUTRAL
    assert np.isfinite(c.apply(np.ones(52))).all()


def test_bytes_round_trip():
    c = NeutralCalibration(np.linspace(0, 0.8, 52))
    d = NeutralCalibration.from_bytes(c.to_bytes())
    assert len(c.to_bytes()) == 52
    assert np.allclose(c.neutral, d.neutral, atol=1 / 255)
    with pytest.raises(ValueError):
        NeutralCalibration.from_bytes(b"\x00" * 10)


def test_apply_code_keeps_pose_and_no_face():
    c = NeutralCalibration(np.full(52, 0.2))
    code = SemanticCode(40, np.arange(6, dtype=np.float32), np.full(52, 0.6, np.float32))
    out = c.apply_code(code)
    assert np.allclose(out.pose, code.pose) and out.t_ms == 40
    assert np.allclose(out.blend, 0.5)
    empty = SemanticCode.empty(80)
    assert c.apply_code(empty) is empty


def test_from_frames_median_and_neutral_frames():
    T = 50
    pose = np.zeros((T, 6), np.float32)
    blend = np.full((T, 52), 0.1, np.float32)
    blend[:10, ARKIT_INDEX["jawOpen"]] = 0.8          # talking frames
    pose[10:20, 0] = 30                                # turned frames
    idx = neutral_frames(pose, blend, fraction=0.2)
    assert len(idx) == 10 and (idx >= 20).all()
    c = NeutralCalibration.from_frames(blend[idx])
    assert np.allclose(c.neutral, 0.1)
    assert neutral_score(pose, blend)[25] < neutral_score(pose, blend)[5]
    valid = np.zeros(T, bool); valid[:3] = True
    assert set(neutral_frames(pose, blend, valid, min_frames=5)) == {0, 1, 2}
