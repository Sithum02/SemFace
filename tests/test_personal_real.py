"""'Learn your real mouth' (train/personal/real_face.py): the pure helpers, the personal map's wire format, and the
renderer drawing an avatar through its own map."""
import numpy as np
import pytest

from semface.code.arkit_to_flame import ArkitToFlame
from semface.code.map_wire import from_bytes, is_map_item, to_bytes
from train.personal import real_face as R


def _map(curves: bool = False) -> ArkitToFlame:
    rng = np.random.default_rng(1)
    cx = cy = None
    if curves:
        cx = np.tile(np.linspace(0, 1, 5, dtype=np.float32), (52, 1))
        cy = cx.copy()
        cy[3] = cx[3] ** 0.5
    return ArkitToFlame(rng.normal(size=(52, 109)).astype(np.float32), rng.normal(size=109).astype(np.float32), 100,
                        meta={"source": "test"}, curve_x=cx, curve_y=cy)


@pytest.mark.parametrize("curves", [False, True])
def test_map_wire_round_trip(curves):
    m = _map(curves)
    data = to_bytes(m)
    assert is_map_item(data) and len(data) < 60_000
    back = from_bytes(data)
    x = np.random.default_rng(2).random((4, 52)).astype(np.float32)
    for k in ("expression", "jaw_pose", "eye_pose"):
        assert np.allclose(back(x)[k], m(x)[k], atol=1e-6)
    assert back.meta["source"] == "test"


def test_map_wire_rejects_bad_items():
    good = to_bytes(_map())
    for bad in (b"SFRF" + good[4:], good[:4] + bytes([9]) + good[5:], good[:40], b"SFMP\x01garbage"):
        with pytest.raises(ValueError):
            from_bytes(bad)


def test_avatar_draws_through_its_own_map():
    from semface.code.semantic_code import SemanticCode
    from semface.render.base import Avatar
    from semface.render.gagavatar import GAGAvatarRenderer
    r = GAGAvatarRenderer()
    r.load = lambda: None
    seen = []
    r.render_flame = lambda avatar, params: seen.append(params) or params
    shared, own = _map(), _map()
    own.W[:] = 0.0
    own.b[:] = 0.5
    r._mapping = shared
    av = Avatar("gagavatar", 512, np.zeros((8, 8, 3), np.uint8), {"last": None}, 0.0, {})
    code = SemanticCode(0, np.zeros(6, np.float32), np.full(52, 0.3, np.float32))
    r.render(av, code)
    r.attach_mapping(av, to_bytes(own))
    r.render(av, code)
    assert not np.allclose(seen[0]["expression"], 0.5)
    assert np.allclose(seen[1]["expression"], 0.5) and av.meta["personal_map"]
    r.attach_mapping(av, None)
    r.render(av, code)
    assert np.allclose(seen[2]["expression"], seen[0]["expression"])


def test_frame_times_and_splits():
    idx = R.frame_times(n_src=300, src_fps=30.0, fps=10.0)
    assert len(idx) == 100 and idx[0] == 0 and idx[1] == 3
    idx = R.frame_times(n_src=300, src_fps=30.0, fps=10.0, start_s=2.0, dur_s=3.0)
    assert idx[0] == 60 and len(idx) == 30
    sp = R.make_splits(100, test_frac=0.2, val_frac=0.1)
    assert (sp[80:] == R.SPLIT_TEST).all() and (sp[:80] != R.SPLIT_TEST).all()
    assert (sp == R.SPLIT_VAL).sum() == 8


def test_boxes_crop_and_opening():
    boxes = [None, np.array([10, 10, 50, 60.0]), None, np.array([12, 10, 52, 60.0])]
    sm = R.smooth_boxes(boxes)
    assert sm.shape == (4, 4) and np.isfinite(sm).all()
    sq = R.expand_box(np.array([0, 0, 40, 40.0]), 1.5)
    assert np.allclose(sq[2] - sq[0], 60) and np.allclose(sq[3] - sq[1], 60)
    frame = np.full((100, 100, 3), 200, np.uint8)
    crop = R.crop_square(frame, np.array([-50, -50, 50, 50.0]), 64)
    assert crop.shape == (64, 64, 3) and crop[0, 0].max() == 0 and crop[-1, -1].min() == 200
    lm = np.zeros((2, 478, 2), np.float32)
    lm[:, R.MP_EYE_OUT[1], 0] = 100.0
    lm[1, R.MP_INNER_LO, 1] = 20.0
    assert np.allclose(R.mouth_opening(lm), [0.0, 0.2])
    b = R.region_boxes(None)
    assert b.shape == (3, 4)
    pts = np.random.default_rng(0).random((478, 2)).astype(np.float32) * 400 + 50
    b = R.region_boxes(pts)
    assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_ridge_map_fit():
    rng = np.random.default_rng(0)
    X = rng.random((400, 52))
    W_true = rng.normal(size=(52, 109))
    b_true = rng.normal(size=109)
    Y = X @ W_true + b_true
    W0, b0 = np.zeros((52, 109)), np.zeros(109)
    rows = np.ones(52, bool)
    W, b = R.fit_ridge(X, Y, W0, b0, 1e-6, 1e-6, rows)
    assert np.allclose(W, W_true, atol=1e-3) and np.allclose(b, b_true, atol=1e-3)
    W, b = R.fit_ridge(X, Y, W0, b0, 1e9, 1e9, rows)          # a huge lambda keeps the prior
    assert np.abs(W).max() < 1e-3 and np.abs(b).max() < 1e-3
    rows[:5] = False                                           # fixed rows stay exactly the prior
    W, b = R.fit_ridge(X, Y, W0 + 1.0, b0, 1e-6, 1e-6, rows)
    assert np.allclose(W[:5], 1.0)


def test_app_blend_lip_correction():
    rng = np.random.default_rng(3)
    n = 6
    blend = (rng.random((n, 52)) * 0.3).astype(np.float32)
    blend[2] = np.nan                                       # a frame without a face
    lips = rng.normal(size=(n, 21, 2)).astype(np.float32) * 0.01
    tr = {"blend_cal": blend, "lips_app": lips, "calib_lips": np.zeros((21, 2), np.float32)}
    plain = R.app_blend(tr, lip_correction=False)
    assert np.allclose(plain[[0, 1, 3]], blend[[0, 1, 3]]) and np.allclose(plain[2], 0)
    fixed = R.app_blend(tr, lip_correction=True)
    assert fixed.shape == (n, 52) and np.isfinite(fixed).all()
    assert np.allclose(fixed[2], 0)                         # no face: left alone
    from semface.code.lip_refine import LipRefiner
    if LipRefiner.default() is not None:
        assert not np.allclose(fixed[[0, 1, 3]], plain[[0, 1, 3]])
