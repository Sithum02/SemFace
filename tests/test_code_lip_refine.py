"""The sender's lip correction: the lip points, the network, and how the sender uses them."""
import numpy as np
import pytest

from semface.code.calibration import NeutralCalibration
from semface.code.channels import ARKIT_INDEX
from semface.code.lip_refine import DEFAULT, MP_EYES, MP_LIPS, MP_NOSE, LipRefiner, lip_points
from semface.code.pose_utils import euler_to_matrix
from semface.code.semantic_code import SemanticCode


def face(yaw=0.0, pitch=0.0, roll=0.0, scale=0.3, at=(0.5, 0.5), w=640, h=480, drop=0.0):
    """A made-up 3D face (x right, y up, z to the camera) as MediaPipe would report it, orthographic."""
    rng = np.random.default_rng(0)
    p = np.zeros((478, 3))
    p[MP_LIPS] = rng.normal((0, -0.6, 0.1), (0.2, 0.1, 0.05), (21, 3))
    p[MP_LIPS[18], 1] -= drop                              # the lower inner lip
    p[MP_EYES] = [(-0.5, 0.1, 0), (-0.2, 0.1, 0.05), (0.2, 0.1, 0.05), (0.5, 0.1, 0)]
    p[MP_NOSE] = (0, 0.1, 0.1)
    q = p @ euler_to_matrix(yaw, pitch, roll).T * scale * h
    return np.stack([at[0] + q[:, 0] / w, at[1] - q[:, 1] / h, -q[:, 2] / w], 1).astype(np.float32), w, h


@pytest.mark.parametrize("pose", [(25, 0, 0), (0, 15, 0), (0, 0, 20), (20, -10, 10)])
def test_lip_points_do_not_depend_on_where_the_head_turns(pose):
    lm, w, h = face()
    turned, *_ = face(*pose, scale=0.2, at=(0.3, 0.6))
    np.testing.assert_allclose(lip_points(turned, np.array(pose), w, h), lip_points(lm, np.zeros(3), w, h), atol=1e-4)


def test_lip_points_see_the_mouth_open():
    lm, w, h = face()
    opened, *_ = face(drop=0.2)
    d = lip_points(opened, np.zeros(3), w, h) - lip_points(lm, np.zeros(3), w, h)
    assert d[18, 1] > 0.1 and np.abs(np.delete(d, 18, 0)).max() < 1e-4


def test_refiner_saves_and_only_touches_its_channels(tmp_path):
    rng = np.random.default_rng(0)
    r = LipRefiner([3, 7], [(rng.normal(size=(8, 94)), rng.normal(size=8)), (rng.normal(size=(2, 8)), rng.normal(size=2))])
    r.save(tmp_path / "r.npz")
    b, d = rng.random((5, 52)).astype(np.float32), rng.normal(size=(5, 21, 2)) * 0.05
    out = LipRefiner.load(tmp_path / "r.npz")(b, d)
    np.testing.assert_allclose(out, r(b, d))
    np.testing.assert_allclose(out[2], r(b[2], d[2]), atol=1e-6)
    same = np.ones(52, bool)
    same[[3, 7]] = False
    np.testing.assert_array_equal(out[:, same], b[:, same])
    assert out.min() >= 0 and out.max() <= 1 and np.abs(out - b).max() > 0.01


@pytest.mark.skipif(not DEFAULT.is_file(), reason="no weights/lip_refine.npz")
def test_the_one_we_ship_leaves_a_resting_mouth_alone_and_shuts_shut_lips():
    r, rest = LipRefiner.default(), np.zeros((21, 2))
    assert np.abs(r(np.zeros(52, np.float32), rest)).max() < 1e-4
    jaw = np.zeros(52, np.float32)
    jaw[ARKIT_INDEX["jawOpen"]] = 0.4                      # the blendshapes say open, the lips say shut
    d = r(jaw, rest) - jaw
    assert d[ARKIT_INDEX["mouthClose"]] - d[ARKIT_INDEX["jawOpen"]] > 0.1


def test_sender_corrects_the_mouth_once_it_knows_the_resting_lips():
    from semface.app.codec import SenderCodec
    k = ARKIT_INDEX["jawOpen"]
    w = np.zeros((1, 94), np.float32)
    w[0, 52 + 2 * 18 + 1] = 1.0                            # jawOpen += 8 x the lower lip's drop
    rest, sent = np.zeros((21, 2)), []
    s = SenderCodec(None, encode=lambda code, seq: sent.append(code) or b"x", lip_refiner=LipRefiner([k], [(w, np.zeros(1))]))
    lips = rest.copy()
    lips[18, 1] = 0.05
    code = lambda: SemanticCode(0, np.zeros(6, np.float32), np.full(52, 0.2, np.float32))   # noqa: E731
    s.last_lips = lips
    s.calibration = NeutralCalibration(np.zeros(52))       # no resting lips known: untouched
    s.encode_code(code(), 0)
    s.calibration = NeutralCalibration.from_frames(np.zeros((3, 52)), [rest, None, rest])
    s.encode_code(code(), 33)
    assert sent[0].blend[k] == pytest.approx(0.2)
    assert sent[1].blend[k] == pytest.approx(0.6, abs=1e-5)
    assert len(s.calibration.to_bytes()) == 52             # nothing more on the wire


def test_resting_lips_follow_a_quiet_mouth():
    from semface.app.codec import SenderCodec
    s = SenderCodec(None, encode=lambda code, seq: b"x", lip_refiner=LipRefiner([0], [(np.zeros((1, 94)), np.zeros(1))]))
    s.calibration = NeutralCalibration(np.zeros(52), np.zeros((21, 2)))
    s.last_lips = np.full((21, 2), 0.04)
    for i in range(400):
        s.encode_code(SemanticCode(0, np.zeros(6, np.float32), np.zeros(52, np.float32)), 33 * i)
    np.testing.assert_allclose(s._lip_rest, 0.04, atol=2e-3)
    s.last_lips = np.full((21, 2), 0.3)                    # speaking: stays
    loud = np.zeros(52, np.float32)
    loud[ARKIT_INDEX["jawOpen"]] = 0.5
    s.encode_code(SemanticCode(0, np.zeros(6, np.float32), loud), 99999)
    np.testing.assert_allclose(s._lip_rest, 0.04, atol=2e-3)
