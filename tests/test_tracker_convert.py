"""Tracker helpers that do not need MediaPipe: name mapping, mirroring, pose
from the transformation matrix, position from landmarks, One-Euro.

Run:  python -m tests.test_tracker_convert
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.channels import ARKIT_52, ARKIT_INDEX  # noqa: E402
from semface.code.mediapipe_order import MEDIAPIPE_52, MISSING_IN_MEDIAPIPE  # noqa: E402
from semface.code.pose_utils import euler_to_matrix  # noqa: E402
from semface.code.semantic_code import FLAG_KEYFRAME, SemanticCode  # noqa: E402
from semface.tracker import convert as C  # noqa: E402
from semface.tracker.one_euro import OneEuroFilter  # noqa: E402


def test_mediapipe_names_match_arkit():
    assert set(MEDIAPIPE_52) - {"_neutral"} <= set(ARKIT_52)
    assert MISSING_IN_MEDIAPIPE == ("tongueOut",)


def test_categories_to_arkit_by_name():
    cats = [SimpleNamespace(category_name=n, score=(i + 1) / 100) for i, n in enumerate(MEDIAPIPE_52)]
    b = C.categories_to_arkit(cats)
    assert b.shape == (52,) and b.dtype == np.float32
    for n in ("jawOpen", "eyeBlinkLeft", "mouthRight", "browInnerUp"):
        assert np.isclose(b[ARKIT_INDEX[n]], (MEDIAPIPE_52.index(n) + 1) / 100)
    assert b[ARKIT_INDEX["tongueOut"]] == 0
    scores = (np.arange(52) + 1) / 100
    assert np.allclose(C.mediapipe_array_to_arkit(scores), b)
    assert np.allclose(C.names_scores_to_arkit(MEDIAPIPE_52, scores), b)
    # shuffled order still maps by name
    rng = np.random.default_rng(0)
    assert np.allclose(C.categories_to_arkit([cats[i] for i in rng.permutation(52)]), b)


def test_mirror():
    rng = np.random.default_rng(1)
    code = SemanticCode(10, rng.normal(size=6), rng.uniform(size=52), flags=FLAG_KEYFRAME)
    m = C.mirror_code(code)
    for a, b in (("eyeBlinkLeft", "eyeBlinkRight"), ("jawLeft", "jawRight"), ("mouthLeft", "mouthRight"),
                 ("eyeLookInLeft", "eyeLookInRight"), ("browOuterUpLeft", "browOuterUpRight")):
        assert m.blend[ARKIT_INDEX[a]] == code.blend[ARKIT_INDEX[b]]
    for n in ("jawOpen", "browInnerUp", "tongueOut", "cheekPuff"):
        assert m.blend[ARKIT_INDEX[n]] == code.blend[ARKIT_INDEX[n]]
    assert np.allclose(m.pose, code.pose * [-1, 1, -1, -1, 1, 1])
    mm = C.mirror_code(m)
    assert np.allclose(mm.blend, code.blend) and np.allclose(mm.pose, code.pose) and mm.flags == code.flags
    # mirroring the rotation geometrically agrees with mirror_pose
    R = euler_to_matrix(25, -12, 8)
    F = np.diag([-1.0, 1, 1])
    M = np.eye(4)
    M[:3, :3] = F @ R @ F
    assert np.allclose(C.angles_from_matrix(M), [-25, -12, -8], atol=1e-4)


def test_angles_from_matrix():
    rng = np.random.default_rng(2)
    for _ in range(50):
        ang = rng.uniform([-60, -40, -30], [60, 40, 30])
        M = np.eye(4)
        M[:3, :3] = 1.7 * euler_to_matrix(*ang)            # MediaPipe matrices may carry scale
        M[:3, 3] = [3, -2, -50]
        assert np.allclose(C.angles_from_matrix(M), ang, atol=1e-3)


def test_position_from_landmarks():
    lm = np.array([[0.25, 0.2, 0], [0.75, 0.6, 0], [0.5, 0.4, 0]])
    tx, ty, s = C.position_from_landmarks(lm, 640, 480)
    assert np.isclose(tx, 0) and np.isclose(ty, -0.2)
    assert np.isclose(s, np.log(np.sqrt(320 * 192) / 480))


def test_eye_openness_and_lr_check():
    lm = np.zeros((478, 3))
    for side, cx in (("left", 0.6), ("right", 0.4)):
        e = C.EYE_LANDMARKS[side]
        lm[e["outer"], :2] = [cx + 0.05, 0.4]
        lm[e["inner"], :2] = [cx - 0.05, 0.4]
        lm[e["upper"], :2] = [cx, 0.39]
        lm[e["lower"], :2] = [cx, 0.41]
    ol, orr = C.eye_openness(lm)
    assert np.isclose(ol, 0.2) and np.isclose(orr, 0.2)
    rng = np.random.default_rng(3)
    wl, wr = rng.uniform(size=200), rng.uniform(size=200)         # independent winks
    good = C.blink_lr_check(wl, wr, 0.3 - 0.3 * wl, 0.3 - 0.3 * wr)
    bad = C.blink_lr_check(wr, wl, 0.3 - 0.3 * wl, 0.3 - 0.3 * wr)
    assert good["same_side_corr"] > 0.9 and good["lr_difference_corr"] > 0.9
    assert bad["crossed_corr"] > 0.9 and bad["lr_difference_corr"] < -0.9


def test_one_euro():
    rng = np.random.default_rng(4)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    x = 0.5 + rng.normal(0, 0.05, (200, 3))
    y = np.array([f(v, k / 25) for k, v in enumerate(x)])
    assert np.allclose(y[0], x[0])                                 # first sample passes through
    assert y[50:].std(0).max() < 0.5 * x[50:].std(0).min()         # jitter reduced
    # a step is followed (beta > 0 speeds it up)
    for beta in (0.0, 5.0):
        f = OneEuroFilter(1.0, beta)
        ys = [f(np.array([0.0 if k < 10 else 1.0]), k / 25)[0] for k in range(60)]
        assert ys[-1] > 0.95
    slow = OneEuroFilter(1.0, 0.0)
    fast = OneEuroFilter(1.0, 5.0)
    s_ = [slow(np.array([0.0 if k < 10 else 1.0]), k / 25)[0] for k in range(13)]
    f_ = [fast(np.array([0.0 if k < 10 else 1.0]), k / 25)[0] for k in range(13)]
    assert f_[-1] > s_[-1]
    # per-channel cutoffs and repeated timestamps do not crash
    g = OneEuroFilter(np.array([1.0, 10.0]), np.array([0.0, 1.0]))
    g(np.zeros(2), 0.0)
    out = g(np.ones(2), 0.0)
    assert np.all(np.isfinite(out))
    g.reset()
    assert np.allclose(g(np.full(2, 3.0), 1.0), 3.0)


def _run(ns: dict) -> int:
    fails = 0
    for name, fn in list(ns.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                fails += 1
                traceback.print_exc()
                print(f"FAIL {name}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run(globals()) else 0)
