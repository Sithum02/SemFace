"""Numpy-only conversions from MediaPipe outputs to SemanticCode fields.

Left/right: MediaPipe's *Left/*Right blendshapes refer to the subject's own
face (its source says so: "Passing a horizontally mirrored image will invert
these outputs"), the same as ARKit. So run the tracker on the camera frame as
captured (not the mirrored selfie preview). If you must feed mirrored frames,
set mirrored_input=True and mirror_code() undoes it.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from semface.code.channels import ARKIT_52, ARKIT_INDEX
from semface.code.mediapipe_order import MEDIAPIPE_52, MP_TO_ARKIT
from semface.code.pose_utils import matrix_to_euler, orthonormalize
from semface.code.semantic_code import SemanticCode

# ── blendshapes ──────────────────────────────────────────────────────────────


def categories_to_arkit(categories: Iterable) -> np.ndarray:
    """MediaPipe blendshape categories (objects with .category_name and .score)
    -> float32[52] in ARKit order, mapped by name. `_neutral` is ignored and
    channels MediaPipe lacks (tongueOut) stay 0."""
    out = np.zeros(52, np.float32)
    for c in categories:
        j = ARKIT_INDEX.get(c.category_name)
        if j is not None:
            out[j] = c.score
    return np.clip(out, 0.0, 1.0)


def names_scores_to_arkit(names: Iterable[str], scores: Iterable[float]) -> np.ndarray:
    out = np.zeros(52, np.float32)
    for n, s in zip(names, scores):
        j = ARKIT_INDEX.get(n)
        if j is not None:
            out[j] = s
    return np.clip(out, 0.0, 1.0)


def mediapipe_array_to_arkit(scores: np.ndarray) -> np.ndarray:
    """(..., 52) scores in MediaPipe index order -> (..., 52) ARKit order."""
    scores = np.asarray(scores, np.float32)
    out = np.zeros(scores.shape[:-1] + (52,), np.float32)
    keep = MP_TO_ARKIT >= 0
    out[..., MP_TO_ARKIT[keep]] = scores[..., keep]
    return out


def _lr_partner(name: str) -> str:
    if name.endswith("Left"):
        return name[:-4] + "Right"
    if name.endswith("Right"):
        return name[:-5] + "Left"
    return name


# LR_SWAP[i] = index of channel i's left/right partner (itself if unpaired).
LR_SWAP: np.ndarray = np.array([ARKIT_INDEX[_lr_partner(n)] for n in ARKIT_52], np.int64)


def mirror_blend(blend: np.ndarray) -> np.ndarray:
    return np.asarray(blend)[..., LR_SWAP]


def mirror_pose(pose: np.ndarray) -> np.ndarray:
    """Horizontal mirror: yaw, roll and tx change sign; pitch, ty, s do not."""
    p = np.array(pose, np.float32, copy=True)
    p[..., [0, 2, 3]] *= -1
    return p


def mirror_code(code: SemanticCode) -> SemanticCode:
    """The code of the horizontally mirrored picture (an involution)."""
    return SemanticCode(code.t_ms, mirror_pose(code.pose), mirror_blend(code.blend),
                        code.residual.copy(), code.flags)


# ── pose ─────────────────────────────────────────────────────────────────────


def angles_from_matrix(M: np.ndarray) -> np.ndarray:
    """MediaPipe facial transformation matrix (4x4, canonical face -> camera,
    x right / y up / z towards the camera) -> yaw, pitch, roll in degrees
    (pose_utils convention). Scale and noise are removed first."""
    return matrix_to_euler(orthonormalize(np.asarray(M, np.float64)[:3, :3])).astype(np.float32)


def position_from_landmarks(lm: np.ndarray, width: int, height: int) -> np.ndarray:
    """tx, ty, s from normalised landmarks (N, >=2), x/width and y/height in [0, 1].

    tx, ty = centre of the landmark bounding box in [-1, 1] (ty grows downwards,
    like image rows); s = log(sqrt(box_w * box_h) / image_height), box in pixels."""
    lm = np.asarray(lm, np.float64)
    x0, y0 = lm[:, 0].min(), lm[:, 1].min()
    x1, y1 = lm[:, 0].max(), lm[:, 1].max()
    tx = (x0 + x1) - 1.0                       # 2 * centre - 1
    ty = (y0 + y1) - 1.0
    bw = max((x1 - x0) * width, 1e-6)
    bh = max((y1 - y0) * height, 1e-6)
    s = np.log(np.sqrt(bw * bh) / height)
    return np.array([tx, ty, s], np.float32)


# ── eye openness from landmarks, to sanity-check left/right ──────────────────
# MediaPipe face-mesh indices. "Left" = the subject's left eye.
# Checked 6 Dec 2026: in an un-mirrored frame, 263/362/386/374 fall on the image's
# right side, i.e. the subject's left eye. A wink test agreed (same-side corr 0.94,
# crossed 0.79, L-R difference corr +0.93). With only two-eye blinks and head turns
# the check is meaningless (one such clip came out "reversed"), so judge it on winks.
EYE_LANDMARKS = {
    "left": {"upper": 386, "lower": 374, "outer": 263, "inner": 362},
    "right": {"upper": 159, "lower": 145, "outer": 33, "inner": 133},
}


def eye_openness(lm: np.ndarray, width: int = 1, height: int = 1) -> tuple[float, float]:
    """(left, right) lid gap / eye width, from normalised landmarks (N >= 468)."""
    lm = np.asarray(lm, np.float64)[:, :2] * np.array([width, height], np.float64)
    out = []
    for side in ("left", "right"):
        e = EYE_LANDMARKS[side]
        gap = np.linalg.norm(lm[e["upper"]] - lm[e["lower"]])
        wid = np.linalg.norm(lm[e["outer"]] - lm[e["inner"]])
        out.append(float(gap / max(wid, 1e-9)))
    return out[0], out[1]


def blink_lr_check(blink_left: np.ndarray, blink_right: np.ndarray,
                   open_left: np.ndarray, open_right: np.ndarray) -> dict:
    """Does eyeBlinkLeft follow the subject's left eye? Correlates the blink
    channels with the *closure* (minus openness) of each eye from landmarks.
    'same' > 'crossed' means left/right are consistent. Needs some blinks or
    winks in the clip to be meaningful."""
    def corr(a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.size < 3 or a.std() < 1e-9 or b.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    def mean2(a, b):
        v = [x for x in (a, b) if x == x]           # drop NaNs
        return float(np.mean(v)) if v else float("nan")
    cl, cr = -np.asarray(open_left), -np.asarray(open_right)
    same = mean2(corr(blink_left, cl), corr(blink_right, cr))
    crossed = mean2(corr(blink_left, cr), corr(blink_right, cl))
    # The two eyes usually blink together, so also compare the L-R differences.
    diff = corr(np.asarray(blink_left) - np.asarray(blink_right), cl - cr)
    return {"same_side_corr": float(same), "crossed_corr": float(crossed), "lr_difference_corr": diff}


__all__ = ["categories_to_arkit", "names_scores_to_arkit", "mediapipe_array_to_arkit", "LR_SWAP",
           "mirror_blend", "mirror_pose", "mirror_code", "angles_from_matrix",
           "position_from_landmarks", "eye_openness", "blink_lr_check", "MEDIAPIPE_52"]
