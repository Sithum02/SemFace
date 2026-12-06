"""The single list of semantic face channels used everywhere in SemFace.

Blendshapes follow Apple ARKit order (52 channels). Trackers that use another
order (MediaPipe, for example) must map *by name* through ``ARKIT_INDEX``.
"""
from __future__ import annotations

ARKIT_52: tuple[str, ...] = (
    # eyes (14)
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight",
    "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    # jaw (4)
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    # mouth (23)
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    # brows (5)
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    # cheeks (3)
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    # nose (2)
    "noseSneerLeft", "noseSneerRight",
    # tongue (1)
    "tongueOut",
)
assert len(ARKIT_52) == 52 and len(set(ARKIT_52)) == 52

ARKIT_INDEX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_52)}

POSE_FIELDS: tuple[str, ...] = ("yaw", "pitch", "roll", "tx", "ty", "s")
"""Head pose: yaw/pitch/roll in degrees; tx, ty = face centre in normalised
image coordinates [-1, 1]; s = log of face size relative to the image."""

# Mouth channels that carry *speech articulation*. When the listener hears a
# translation, these come from the translated audio, not from the webcam.
MOUTH_ARTICULATION: tuple[str, ...] = (
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "tongueOut",
)

# Mouth channels that carry *emotion*. Always from the webcam, added on top of
# the audio-driven articulation.
MOUTH_EMOTION: tuple[str, ...] = (
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "cheekPuff",
)

# Everything else: eyes, brows, cheek squint, nose. Always from the webcam.
UPPER: tuple[str, ...] = tuple(
    n for n in ARKIT_52 if n not in MOUTH_ARTICULATION and n not in MOUTH_EMOTION
)

MOUTH_ARTICULATION_IDX: tuple[int, ...] = tuple(ARKIT_INDEX[n] for n in MOUTH_ARTICULATION)
MOUTH_EMOTION_IDX: tuple[int, ...] = tuple(ARKIT_INDEX[n] for n in MOUTH_EMOTION)
UPPER_IDX: tuple[int, ...] = tuple(ARKIT_INDEX[n] for n in UPPER)

assert len(MOUTH_ARTICULATION) + len(MOUTH_EMOTION) + len(UPPER) == 52
