"""Neutral calibration: send expression relative to the sender's own resting face.

MediaPipe's blendshapes for a resting face are far from zero and differ per
person and camera set-up. A laptop user looking down at the screen reads
eyeLookDown ~0.35, eyeSquint ~0.4 and eyeBlink ~0.2 with the eyes open. A
blendshape->FLAME map then closes the avatar's eyes (seen 6 Dec 2026).

So the sender measures its neutral n (52 values) at enrolment, from the same
frames it picks the reference from, and sends
    b' = clip((b - n) / (1 - n), 0, 1)
per channel. At rest the code is then ~0, so the avatar looks like the
reference, and the code compresses better. n is 52 bytes, sent once with the
reference (to_bytes/from_bytes), in case a receiver wants absolute values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channels import ARKIT_INDEX
from .semantic_code import SemanticCode

MAX_NEUTRAL = 0.8             # never treat more than this as "rest" (keeps a usable range)


@dataclass
class NeutralCalibration:
    neutral: np.ndarray                         # (52,) in ARKit order, 0..MAX_NEUTRAL
    lips: np.ndarray | None = None              # (21, 2) the resting lip points (lip_refine.py); stays with the sender

    def __post_init__(self) -> None:
        n = np.asarray(self.neutral, np.float32).reshape(52)
        self.neutral = np.clip(n, 0.0, MAX_NEUTRAL)

    # ── build ────────────────────────────────────────────────────────────────

    @classmethod
    def identity(cls) -> "NeutralCalibration":
        return cls(np.zeros(52, np.float32))

    @classmethod
    def from_frames(cls, blend: np.ndarray, lips=None) -> "NeutralCalibration":
        """Median of resting frames (T, 52), e.g. the most neutral frames of
        the enrolment window (see neutral_frames); `lips`: their lip points, if known."""
        blend = np.asarray(blend, np.float32).reshape(-1, 52)
        if len(blend) == 0:
            return cls.identity()
        known = [p for p in (lips if lips is not None else ()) if p is not None]
        return cls(np.median(blend, axis=0), np.median(np.stack(known), axis=0) if known else None)

    # ── apply ────────────────────────────────────────────────────────────────

    def apply(self, blend: np.ndarray) -> np.ndarray:
        """(..., 52) absolute -> relative to neutral, in 0..1."""
        b = np.asarray(blend, np.float32)
        n = self.neutral
        return np.clip((b - n) / (1.0 - n), 0.0, 1.0).astype(np.float32)

    def invert(self, rel: np.ndarray) -> np.ndarray:
        """Relative -> absolute (exact for values that were not clipped)."""
        n = self.neutral
        return (np.asarray(rel, np.float32) * (1.0 - n) + n).astype(np.float32)

    def apply_code(self, code: SemanticCode) -> SemanticCode:
        if code.no_face:
            return code
        return SemanticCode(code.t_ms, code.pose, self.apply(code.blend), code.residual, code.flags)

    # ── wire format: 52 bytes ────────────────────────────────────────────────

    def to_bytes(self) -> bytes:
        return np.round(self.neutral * 255.0).astype(np.uint8).tobytes()

    @classmethod
    def from_bytes(cls, buf: bytes) -> "NeutralCalibration":
        if len(buf) != 52:
            raise ValueError(f"calibration is 52 bytes, got {len(buf)}")
        return cls(np.frombuffer(buf, np.uint8).astype(np.float32) / 255.0)


def neutral_score(pose: np.ndarray, blend: np.ndarray) -> np.ndarray:
    """(T,) lower = more frontal and neutral: eyes open, mouth closed, no smile."""
    pose = np.asarray(pose, np.float32).reshape(-1, 6)
    blend = np.asarray(blend, np.float32).reshape(-1, 52)
    i = ARKIT_INDEX
    expr = (blend[:, i["eyeBlinkLeft"]] + blend[:, i["eyeBlinkRight"]]) / 2 + blend[:, i["jawOpen"]] \
        + (blend[:, i["mouthSmileLeft"]] + blend[:, i["mouthSmileRight"]]) / 2
    return np.abs(pose[:, 0]) + np.abs(pose[:, 1]) + 0.5 * np.abs(pose[:, 2]) + 30.0 * expr


def neutral_frames(pose: np.ndarray, blend: np.ndarray, valid: np.ndarray | None = None,
                   fraction: float = 0.2, min_frames: int = 5) -> np.ndarray:
    """Indices of the most neutral valid frames (the best `fraction`, at
    least `min_frames`), for NeutralCalibration.from_frames."""
    s = neutral_score(pose, blend)
    if valid is not None:
        s = np.where(np.asarray(valid, bool), s, np.inf)
    n_valid = int(np.isfinite(s).sum())
    k = min(n_valid, max(min_frames, int(round(fraction * n_valid))))
    return np.argsort(s)[:k]


__all__ = ["NeutralCalibration", "neutral_score", "neutral_frames", "MAX_NEUTRAL"]
