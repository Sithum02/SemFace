"""How the sender smooths its blendshapes and head pose (numpy only), live and for recorded clips.

The mouth is barely smoothed, the rest lightly (11 Dec 2026). Until then every channel had a One-Euro filter with a
3 Hz floor. On real HDTF videos that took 19 % off the jaw's movement and made the drawn lips follow the real ones
less well (lip-point correlation 0.700 against 0.725 without it), while saving only 1.5 % of the bits: 197 against
200 per code. Speech moves the mouth at 3-8 Hz, so a 3 Hz filter blurs it; the receiver smooths what little jitter
is left (semface/app/motion.py).

The head is smoothed lightly too. Until 11 Dec its filter had a 1 Hz floor: the avatar's head came 80 ms late and turned
10 % too little. Now it is 40 ms and 2 %, for 1.3 % more bits (HDTF test clips).
"""
from __future__ import annotations

import numpy as np

from semface.code.channels import MOUTH_ARTICULATION_IDX, MOUTH_EMOTION_IDX

from .one_euro import OneEuroFilter

MOUTH = (12.0, 4.0)    # One-Euro (min_cutoff Hz, beta): mouth channels, speech and emotion
OTHER = (5.0, 2.0)     # eyes, brows, cheeks, nose
ANGLES = (2.5, 0.2)    # yaw, pitch, roll (degrees)
POSITION = (2.5, 4.0)  # tx, ty, log scale
MOUTH_CHANNELS = np.zeros(52, bool)
MOUTH_CHANNELS[list(MOUTH_ARTICULATION_IDX) + list(MOUTH_EMOTION_IDX)] = True


def blend_filter(mouth: tuple[float, float] = MOUTH, other: tuple[float, float] = OTHER,
                 d_cutoff: float = 1.0) -> OneEuroFilter:
    """The filter for one (52,) blendshape vector per frame."""
    return OneEuroFilter(np.where(MOUTH_CHANNELS, mouth[0], other[0]), np.where(MOUTH_CHANNELS, mouth[1], other[1]), d_cutoff)


def pose_filter(angles: tuple[float, float] = ANGLES, position: tuple[float, float] = POSITION,
                d_cutoff: float = 1.0) -> OneEuroFilter:
    """The filter for one (6,) head pose per frame."""
    return OneEuroFilter(np.repeat([angles[0], position[0]], 3), np.repeat([angles[1], position[1]], 3), d_cutoff)


def smooth_blend(raw: np.ndarray, t_ms: np.ndarray, face: np.ndarray | None = None, **kw) -> np.ndarray:
    """A recorded clip's raw blendshapes (T, 52) as the live sender would have smoothed them; the filter restarts
    when the face is lost, and frames without a face stay as they are."""
    out = _run(lambda: blend_filter(**kw), raw, t_ms, face)
    return np.clip(out, 0.0, 1.0)


def smooth_pose(raw: np.ndarray, t_ms: np.ndarray, face: np.ndarray | None = None, **kw) -> np.ndarray:
    """The same for a clip's raw head poses (T, 6)."""
    return _run(lambda: pose_filter(**kw), raw, t_ms, face)


def _run(make, raw, t_ms, face) -> np.ndarray:
    f, out, had = make(), np.array(raw, np.float32, copy=True), True
    for i, t in enumerate(np.asarray(t_ms)):
        if face is not None and not face[i]:
            had = False
            continue
        if not had:
            f, had = make(), True
        out[i] = f(raw[i], float(t) / 1000.0)
    return out


def lip_filter() -> OneEuroFilter:
    """The same smoothing as the mouth's, for lip points in eye distances (which move about 1/8 as far as blendshapes)."""
    return OneEuroFilter(MOUTH[0], 8 * MOUTH[1], 1.0)
