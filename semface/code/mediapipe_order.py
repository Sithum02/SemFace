"""MediaPipe Face Landmarker's blendshape order (its output index order).

It is alphabetical with `_neutral` first, and has no `tongueOut`. Several
public ARKit<->FLAME assets (PeizhiYan's mp2flame, EMAGE's mat_final.npy as
used by B2F) use this order, so it lives here, next to the ARKit order.
"""
from __future__ import annotations

import numpy as np

from .channels import ARKIT_52, ARKIT_INDEX

MEDIAPIPE_52: tuple[str, ...] = (
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
)
assert len(MEDIAPIPE_52) == 52 and len(set(MEDIAPIPE_52)) == 52

# The 51 real channels in the same (alphabetical) order, without `_neutral`.
ALPHABETICAL_51: tuple[str, ...] = MEDIAPIPE_52[1:]

# For each MediaPipe index, the ARKit index (or -1 for `_neutral`).
MP_TO_ARKIT: np.ndarray = np.array([ARKIT_INDEX.get(n, -1) for n in MEDIAPIPE_52], np.int64)

# ARKit channels MediaPipe never outputs.
MISSING_IN_MEDIAPIPE: tuple[str, ...] = tuple(n for n in ARKIT_52 if n not in MEDIAPIPE_52)


def rows_to_arkit(rows: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Re-order the rows of a matrix whose rows follow `names` into ARKit
    order (52 rows). Names not in ARKit (e.g. `_neutral`) are dropped; ARKit
    channels missing from `names` (e.g. tongueOut) get zero rows."""
    rows = np.asarray(rows)
    if rows.shape[0] != len(names):
        raise ValueError(f"{rows.shape[0]} rows but {len(names)} names")
    out = np.zeros((52,) + rows.shape[1:], rows.dtype)
    for i, n in enumerate(names):
        j = ARKIT_INDEX.get(n)
        if j is not None:
            out[j] = rows[i]
    return out
