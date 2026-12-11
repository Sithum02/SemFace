"""How the sender smooths its blendshapes (numpy only), live and for recorded clips.

The mouth is barely smoothed, the rest lightly (11 Dec 2026). Until then every channel had a One-Euro filter with a
3 Hz floor. On real HDTF videos that took 19 % off the jaw's movement and made the drawn lips follow the real ones
less well (lip-point correlation 0.700 against 0.725 without it), while saving only 1.5 % of the bits: 197 against
200 per code. Speech moves the mouth at 3-8 Hz, so a 3 Hz filter blurs it; the receiver smooths what little jitter
is left (semface/app/motion.py).
"""
from __future__ import annotations

import numpy as np

from semface.code.channels import MOUTH_ARTICULATION_IDX, MOUTH_EMOTION_IDX

from .one_euro import OneEuroFilter

MOUTH = (12.0, 4.0)    # One-Euro (min_cutoff Hz, beta): mouth channels, speech and emotion
OTHER = (5.0, 2.0)     # eyes, brows, cheeks, nose
MOUTH_CHANNELS = np.zeros(52, bool)
MOUTH_CHANNELS[list(MOUTH_ARTICULATION_IDX) + list(MOUTH_EMOTION_IDX)] = True


def blend_filter(mouth: tuple[float, float] = MOUTH, other: tuple[float, float] = OTHER,
                 d_cutoff: float = 1.0) -> OneEuroFilter:
    """The filter for one (52,) blendshape vector per frame."""
    return OneEuroFilter(np.where(MOUTH_CHANNELS, mouth[0], other[0]), np.where(MOUTH_CHANNELS, mouth[1], other[1]), d_cutoff)


def smooth_blend(raw: np.ndarray, t_ms: np.ndarray, face: np.ndarray | None = None, **kw) -> np.ndarray:
    """A recorded clip's raw blendshapes (T, 52) as the live sender would have smoothed them; the filter restarts
    when the face is lost, and frames without a face stay as they are."""
    f, out, had = blend_filter(**kw), np.array(raw, np.float32, copy=True), True
    for i, t in enumerate(np.asarray(t_ms)):
        if face is not None and not face[i]:
            had = False
            continue
        if not had:
            f, had = blend_filter(**kw), True
        out[i] = np.clip(f(raw[i], float(t) / 1000.0), 0.0, 1.0)
    return out
