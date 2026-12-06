"""The stable head crop: a square that follows the head smoothly over time.

Per frame, the face box comes from MediaPipe's 478 landmarks (the code's
raw tx, ty, s: box centre and sqrt(box area)). Missing frames are
interpolated, then the centre and the log size are smoothed with a
zero-phase Gaussian (no lag, unlike a causal filter). The centre follows
the head; the size changes slowly, so the face scale in the crop stays
almost constant.

Framing matches GAGAvatar_track's reference crop (VGGHead box x 1.65,
512 px). Measured on 6 Dec 2026 on three tracked references: MediaPipe's
landmark box is 46-50 % of the crop side and its centre is 7-10 % of the
side below the crop centre. So zoom = 2.1 and y_shift = 0.08. Training
targets then line up with what the renderer draws from a reference tracked
by GAGAvatar_track (T3/T4).

Boxes that leave the frame are padded with black rather than shifted
inside: shifting would make the head jump within the crop. GAGAvatar's own
crops pad with zeros too.
"""
from __future__ import annotations

import numpy as np

GAG_ZOOM = 2.1          # crop side / face size (sqrt of the landmark box area)
GAG_Y_SHIFT = 0.08      # face centre lies this fraction of the side below the crop centre
SIGMA_CENTER_S = 0.2    # Gaussian sigma for the centre, seconds
SIGMA_SIZE_S = 1.0      # ... and for the size: slow, so zoom stays steady


def face_boxes(raw_pose: np.ndarray, face: np.ndarray, width: int, height: int) -> np.ndarray:
    """(T, 6) raw pose (tx, ty, s in columns 3-5) -> (T, 3) cx, cy, size in
    pixels, NaN where there is no face. Inverse of convert.position_from_landmarks."""
    p = np.asarray(raw_pose, np.float64).reshape(-1, 6)
    out = np.full((len(p), 3), np.nan)
    f = np.asarray(face, bool)
    out[f, 0] = (p[f, 3] + 1.0) / 2.0 * width
    out[f, 1] = (p[f, 4] + 1.0) / 2.0 * height
    out[f, 2] = np.exp(p[f, 5]) * height
    return out


def fill_missing(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear interpolation over invalid samples; the ends hold the nearest
    valid value. Raises if nothing is valid."""
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, bool) & np.isfinite(x)
    if not valid.any():
        raise ValueError("no valid samples to interpolate from")
    if valid.all():
        return x.copy()
    t = np.arange(len(x))
    return np.interp(t, t[valid], x[valid])


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along axis 0 (sigma in samples), with the
    edge values repeated as padding."""
    x = np.asarray(x, np.float64)
    if sigma <= 0 or len(x) < 2:
        return x.copy()
    r = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([np.repeat(x[:1], r), x, np.repeat(x[-1:], r)])
    return np.convolve(padded, k, mode="valid")


def stable_crop_boxes(raw_pose: np.ndarray, face: np.ndarray, width: int, height: int,
                      fps: float = 25.0, *, zoom: float = GAG_ZOOM, y_shift: float = GAG_Y_SHIFT,
                      sigma_center_s: float = SIGMA_CENTER_S,
                      sigma_size_s: float = SIGMA_SIZE_S) -> np.ndarray:
    """-> (T, 3) float32 x0, y0, side in source pixels: one square per frame."""
    b = face_boxes(raw_pose, face, width, height)
    ok = np.asarray(face, bool) & np.isfinite(b).all(axis=1)
    cx = gaussian_smooth(fill_missing(b[:, 0], ok), sigma_center_s * fps)
    cy = gaussian_smooth(fill_missing(b[:, 1], ok), sigma_center_s * fps)
    log_size = gaussian_smooth(fill_missing(np.log(np.maximum(b[:, 2], 1e-6)), ok), sigma_size_s * fps)
    side = zoom * np.exp(log_size)
    x0 = cx - side / 2.0
    y0 = cy - y_shift * side - side / 2.0
    return np.stack([x0, y0, side], axis=1).astype(np.float32)


def pad_fraction(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """(T,) fraction of each crop square that lies outside the frame."""
    b = np.asarray(boxes, np.float64).reshape(-1, 3)
    x0, y0, s = b[:, 0], b[:, 1], b[:, 2]
    iw = np.clip(np.minimum(x0 + s, width) - np.maximum(x0, 0), 0, None)
    ih = np.clip(np.minimum(y0 + s, height) - np.maximum(y0, 0), 0, None)
    return 1.0 - iw * ih / np.maximum(s * s, 1e-9)


def scale_box(box: np.ndarray, factor: float) -> np.ndarray:
    """Same centre, side x factor (used for the wider reference crops)."""
    x0, y0, s = (float(v) for v in box)
    c = (x0 + s / 2, y0 + s / 2)
    s2 = s * factor
    return np.array([c[0] - s2 / 2, c[1] - s2 / 2, s2], np.float32)


def crop_square(rgb: np.ndarray, box: np.ndarray, out_size: int) -> np.ndarray:
    """Cut the square box (x0, y0, side; may leave the frame) out of an RGB
    image, pad the outside with black, and resize to out_size x out_size
    (area filter when shrinking, cubic when enlarging)."""
    import cv2
    h, w = rgb.shape[:2]
    x0, y0, side = int(round(float(box[0]))), int(round(float(box[1]))), max(1, int(round(float(box[2]))))
    x1, y1 = x0 + side, y0 + side
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        patch = rgb[y0:y1, x0:x1]
    else:
        patch = np.zeros((side, side, rgb.shape[2]), rgb.dtype)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    if side == out_size:
        return np.ascontiguousarray(patch)
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_CUBIC
    return cv2.resize(patch, (out_size, out_size), interpolation=interp)


def landmarks_in_crop(landmarks: np.ndarray, boxes: np.ndarray, width: int, height: int,
                      out_size: int = 512) -> np.ndarray:
    """(T, N, >=2) normalised landmarks of the source frame -> (T, N, 2) pixel
    coordinates in the out_size crop of each frame (NaN stays NaN)."""
    lm = np.asarray(landmarks, np.float32)[..., :2] * np.array([width, height], np.float32)
    b = np.asarray(boxes, np.float32).reshape(-1, 1, 3)
    return (lm - b[..., :2]) * (out_size / b[..., 2:3])


__all__ = ["GAG_ZOOM", "GAG_Y_SHIFT", "face_boxes", "fill_missing", "gaussian_smooth", "stable_crop_boxes",
           "pad_fraction", "scale_box", "crop_square", "landmarks_in_crop"]
