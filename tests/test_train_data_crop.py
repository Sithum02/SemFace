"""train/data/crop.py: the stable head crop (smoothing, framing, padding,
landmark mapping). Numpy + OpenCV only.

Run:  python -m tests.test_train_data_crop
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.tracker.convert import position_from_landmarks  # noqa: E402
from train.data.crop import (crop_square, face_boxes, fill_missing, gaussian_smooth,  # noqa: E402
                             landmarks_in_crop, pad_fraction, scale_box, stable_crop_boxes)

W, H = 1280, 720


def _pose(cx: np.ndarray, cy: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Raw pose rows whose tx, ty, s describe face boxes centred at (cx, cy) px of side `size`."""
    p = np.zeros((len(cx), 6), np.float32)
    p[:, 3] = 2 * cx / W - 1
    p[:, 4] = 2 * cy / H - 1
    p[:, 5] = np.log(size / H)
    return p


def test_face_boxes_inverts_position_from_landmarks():
    lm = np.array([[0.40, 0.30, 0], [0.60, 0.70, 0]], np.float32)
    p = np.zeros((1, 6), np.float32)
    p[0, 3:] = position_from_landmarks(lm, W, H)
    b = face_boxes(p, np.array([True]), W, H)[0]
    bw, bh = 0.2 * W, 0.4 * H
    assert np.allclose(b, [0.5 * W, 0.5 * H, np.sqrt(bw * bh)], rtol=1e-4)
    assert np.isnan(face_boxes(p, np.array([False]), W, H)).all()


def test_fill_missing_and_smoothing():
    x = np.array([np.nan, 1.0, np.nan, 3.0, np.nan])
    assert np.allclose(fill_missing(x, np.isfinite(x)), [1, 1, 2, 3, 3])
    try:
        fill_missing(np.array([np.nan]), np.array([False]))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert np.allclose(gaussian_smooth(np.full(30, 7.0), 3.0), 7.0)
    ramp = np.arange(100, dtype=np.float64)
    assert np.allclose(gaussian_smooth(ramp, 4.0)[20:80], ramp[20:80])      # zero phase: no lag
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 500)
    assert gaussian_smooth(noise, 5.0).std() < 0.3 * noise.std()


def test_stable_boxes_framing_and_steadiness():
    T = 200
    rng = np.random.default_rng(1)
    cx = 640 + rng.normal(0, 3, T)                         # landmark jitter of a still head
    cy = 360 + rng.normal(0, 3, T)
    size = 250 * np.exp(rng.normal(0, 0.02, T))
    face = np.ones(T, bool)
    face[50:60] = False                                    # a short dropout
    b = stable_crop_boxes(_pose(cx, cy, size), face, W, H, 25.0, zoom=2.0, y_shift=0.1)
    assert b.shape == (T, 3) and np.isfinite(b).all()
    side = b[:, 2]
    assert np.allclose(np.median(side), 500, rtol=0.02)
    centre_x = b[:, 0] + side / 2
    centre_y = b[:, 1] + side / 2
    assert np.allclose(np.median(centre_x), 640, atol=2)
    assert np.allclose(np.median(centre_y), 360 - 0.1 * 500, atol=3)   # face sits below the crop centre
    assert np.diff(centre_x).std() < 0.2 * np.diff(cx).std()            # far steadier than the raw boxes
    assert np.diff(side).std() < 0.05 * np.diff(size * 2).std()


def test_crop_square_inside_and_padded():
    import cv2
    img = (np.arange(H * W * 3) % 251).astype(np.uint8).reshape(H, W, 3)
    box = np.array([100, 50, 300], np.float32)
    out = crop_square(img, box, 300)
    assert np.array_equal(out, img[50:350, 100:400])
    small = crop_square(img, box, 150)
    assert np.array_equal(small, cv2.resize(img[50:350, 100:400], (150, 150), interpolation=cv2.INTER_AREA))
    edge = crop_square(img, np.array([-100, -100, 200], np.float32), 200)     # top-left quarter inside
    assert not edge[:100, :100].any() and np.array_equal(edge[100:, 100:], img[:100, :100])
    gone = crop_square(img, np.array([5000, 5000, 64], np.float32), 32)
    assert gone.shape == (32, 32, 3) and not gone.any()
    pf = pad_fraction(np.array([[100, 50, 300], [-100, -100, 200], [5000, 5000, 64]], np.float32), W, H)
    assert np.allclose(pf, [0.0, 0.75, 1.0])


def test_scale_box_and_landmarks_in_crop():
    b = scale_box(np.array([100, 100, 200], np.float32), 1.5)
    assert np.allclose(b, [50, 50, 300])
    lm = np.array([[[200 / W, 200 / H, 0.0], [100 / W, 100 / H, 0.0]]], np.float32)    # centre and corner
    p = landmarks_in_crop(lm, np.array([[100, 100, 200]], np.float32), W, H, 512)
    assert np.allclose(p[0], [[256, 256], [0, 0]], atol=1e-3)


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
