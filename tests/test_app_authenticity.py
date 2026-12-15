"""Authenticity check (semface/app/authenticity.py): five points, the hysteresis of the verdict, no work on the
capture path, and, when the ArcFace model is installed, real public faces: same person high, two people low."""
import os
from pathlib import Path

import numpy as np
import pytest

from semface.app.authenticity import AuthGuard, as_rgb_uint8, five_points

IMG = Path(__file__).resolve().parents[2] / "project_guide" / "img"


def _landmarks():
    lm = np.zeros((478, 3), np.float32)
    for i, (x, y) in {33: (0.30, 0.40), 133: (0.40, 0.40), 362: (0.60, 0.40), 263: (0.70, 0.40),
                      1: (0.50, 0.55), 61: (0.38, 0.70), 291: (0.62, 0.70)}.items():
        lm[i, :2] = (x, y)
    return lm


def test_five_points_in_pixels():
    p = five_points(_landmarks(), 200, 100)
    assert p.shape == (5, 2)
    assert np.allclose(p[0], (70, 40)) and np.allclose(p[1], (130, 40)) and np.allclose(p[2], (100, 55))


def test_as_rgb_uint8_from_chw_float():
    a = as_rgb_uint8(np.ones((3, 8, 8), np.float32) * 0.5)
    assert a.shape == (8, 8, 3) and a.dtype == np.uint8 and a[0, 0, 0] in (127, 128)


class _Emb:
    """Owner is e0; the live face has the similarity set in `.next`."""
    def __init__(self):
        self.next = 0.9
        self.calls = 0

    def embed(self, rgb, kps):
        self.calls += 1
        if rgb.shape[0] == 4:                        # the owner photo (4x4 in these tests)
            return np.array([1.0, 0.0])
        s = self.next
        return np.array([s, np.sqrt(max(0.0, 1 - s * s))])


def _guard(changes):
    emb = _Emb()
    g = AuthGuard(lambda ok, sc: changes.append(ok), embedder_factory=lambda: emb,
                  landmarks_of_photo=lambda img: _landmarks())
    g._emb = emb
    g.set_owner(np.zeros((4, 4, 3), np.uint8))
    return g, emb


def test_verdict_needs_a_streak_both_ways():
    changes = []
    g, emb = _guard(changes)
    frame = np.zeros((10, 10, 3), np.uint8)
    for _ in range(3):
        g.offer(frame, _landmarks()); g.step()
    assert g.state is True and changes == [True]
    emb.next = 0.05                                  # someone else sits down
    g.offer(frame, _landmarks()); g.step()
    assert g.state is True                           # one frame is not enough
    for _ in range(4):
        g.offer(frame, _landmarks()); g.step()
    assert g.state is False and changes == [True, False]


def test_offer_does_no_work_and_new_owner_resets():
    changes = []
    g, emb = _guard(changes)
    n = emb.calls
    g.offer(np.zeros((10, 10, 3), np.uint8), _landmarks())
    assert emb.calls == n                            # nothing runs on the capture thread
    g.offer(np.zeros((10, 10, 3), np.uint8), None)   # no face: nothing kept
    for _ in range(3):
        g.offer(np.zeros((10, 10, 3), np.uint8), _landmarks()); g.step()
    assert g.state is True
    g.set_owner(np.zeros((4, 4, 3), np.uint8))
    assert g.state is None and changes[-1] is None


MODEL = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models" / "buffalo_l" / "w600k_r50.onnx"


@pytest.mark.skipif(not MODEL.exists() or not (IMG / "d13_photo.jpg").exists(), reason="ArcFace model or images missing")
def test_real_faces_same_high_different_low():
    import cv2
    from semface.app.authenticity import ArcFaceEmbedder, photo_landmarks

    def load(name):
        return np.ascontiguousarray(cv2.imread(str(IMG / name))[..., ::-1])

    emb = ArcFaceEmbedder(device="cpu")

    def vec(img):
        lm = photo_landmarks(img)
        assert lm is not None
        return emb.embed(img, five_points(lm, img.shape[1], img.shape[0]))

    a, b = vec(load("d13_photo.jpg")), vec(load("d13_neutral.jpg"))       # one public person: photo and render
    c, d = vec(load("pair14_jm_cam.jpg")), vec(load("pair14_bm_cam.jpg"))  # two other public people
    same, diff1, diff2 = float(a @ b), float(a @ c), float(c @ d)
    assert same > AuthGuard.HIGH, same
    assert diff1 < AuthGuard.LOW and diff2 < AuthGuard.LOW, (diff1, diff2)
