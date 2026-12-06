"""Tiny stand-ins used ONLY when the real SemFace modules cannot be imported.

The real ones are the defaults: semface.code.packet, semface.tracker.
mediapipe_tracker and semface.render.stub. codec.py falls back to these (with
a warning in the log) so the app and its tests still run while those modules
are being written. Numpy only.
"""

from __future__ import annotations

import math
import struct

import numpy as np

from semface.code.channels import ARKIT_INDEX, MOUTH_ARTICULATION
from semface.code.semantic_code import FLAG_NO_FACE, SemanticCode

# ── packets ──────────────────────────────────────────────────────────────────
# Motion: magic 'S', version, flags, seq u16, t_ms u32 | pose 6 x f16 | blend 52 x u8
PACKET_MAGIC = b"S"
MOUTH_MAGIC = b"M"
_VERSION = 0xF0                                  # marks "fallback format"
_HDR = struct.Struct("<cBBHI")                   # 9 bytes
_MOUTH_HDR = struct.Struct("<cBHI")              # magic, version, seq, t_ms: 8 bytes
N_ART = len(MOUTH_ARTICULATION)                  # 22


def encode(code: SemanticCode, seq: int) -> bytes:
    pose = code.pose.astype(np.float16).tobytes()
    blend = np.clip(np.rint(code.blend * 255), 0, 255).astype(np.uint8).tobytes()
    return _HDR.pack(PACKET_MAGIC, _VERSION, code.flags & 0xFF, seq & 0xFFFF,
                     code.t_ms & 0xFFFFFFFF) + pose + blend


def decode(buf: bytes) -> tuple[int, SemanticCode]:
    if len(buf) < _HDR.size + 12 + 52 or buf[:1] != PACKET_MAGIC:
        raise ValueError("not a (fallback) motion packet")
    _, _, flags, seq, t_ms = _HDR.unpack_from(buf, 0)
    o = _HDR.size
    pose = np.frombuffer(buf, np.float16, 6, o).astype(np.float32)
    blend = np.frombuffer(buf, np.uint8, 52, o + 12).astype(np.float32) / 255.0
    return seq, SemanticCode(t_ms, pose, blend, flags=flags)


def encode_mouth(t_ms: int, seq: int, articulation: np.ndarray) -> bytes:
    """Same argument order as semface.code.packet.encode_mouth (t_ms first)."""
    art = np.clip(np.rint(np.asarray(articulation, np.float32) * 255), 0, 255).astype(np.uint8)
    return _MOUTH_HDR.pack(MOUTH_MAGIC, _VERSION, seq & 0xFFFF, t_ms & 0xFFFFFFFF) + art.tobytes()


def decode_mouth(buf: bytes) -> tuple[int, int, np.ndarray]:
    if len(buf) < _MOUTH_HDR.size + N_ART or buf[:1] != MOUTH_MAGIC:
        raise ValueError("not a (fallback) mouth packet")
    _, _, seq, t_ms = _MOUTH_HDR.unpack_from(buf, 0)
    art = np.frombuffer(buf, np.uint8, N_ART, _MOUTH_HDR.size).astype(np.float32) / 255.0
    return seq, t_ms, art


# ── renderer ─────────────────────────────────────────────────────────────────

class _StubAvatar:
    def __init__(self, base: np.ndarray):
        self.base = base


def _resize_nearest(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)                                 # centre square first
    y0, x0 = (h - side) // 2, (w - side) // 2
    idx = (np.arange(size) * side / size).astype(int)
    return img[y0 + idx][:, x0 + idx][..., :3]


class StubRenderer:
    """Draws the code as a cartoon over the first reference frame: shifted by
    head position, eyes close on blinks, a mouth opens with jawOpen. Enough to
    see motion, A/V sync and the translated-speech mouth without a model."""

    name = "stub"
    size = 256

    def build(self, reference_frames: list[np.ndarray]) -> _StubAvatar:
        if not reference_frames:
            raise ValueError("no reference frames")
        return _StubAvatar(_resize_nearest(np.asarray(reference_frames[0], np.uint8), self.size))

    def render(self, avatar: _StubAvatar, code: SemanticCode) -> np.ndarray:
        s = self.size
        b = code.blend
        dx = int(np.clip(code.pose[3], -1, 1) * s * 0.1)
        dy = int(np.clip(code.pose[4], -1, 1) * s * 0.1)
        img = np.roll(avatar.base, (dy, dx), axis=(0, 1)).copy()
        yy, xx = np.mgrid[0:s, 0:s]
        # mouth: an ellipse whose height follows jawOpen, width smile/pucker
        jaw = float(b[ARKIT_INDEX["jawOpen"]])
        wide = 1.0 + 0.4 * float(b[ARKIT_INDEX["mouthSmileLeft"]] + b[ARKIT_INDEX["mouthSmileRight"]]) / 2 \
            - 0.4 * float(b[ARKIT_INDEX["mouthPucker"]])
        cy, cx = s * 0.74 + dy, s * 0.5 + dx
        ry, rx = 2 + jaw * s * 0.09, s * 0.10 * wide
        mouth = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        img[mouth] = (90, 20, 30)
        # eyes: bars that get taller as the eye opens
        for name, ex in (("eyeBlinkLeft", 0.36), ("eyeBlinkRight", 0.64)):
            h = max(1, int((1 - float(b[ARKIT_INDEX[name]])) * s * 0.025))
            y0, x0 = int(s * 0.42) + dy, int(s * ex) + dx
            img[max(0, y0 - h):max(0, y0 + h), max(0, x0 - 12):max(0, x0 + 12)] = (20, 20, 20)
        return img


# ── tracker ──────────────────────────────────────────────────────────────────

class SyntheticTracker:
    """Ignores the picture and produces a gently moving face: talking jaw,
    blinks, slow head sway. Lets the whole call run without MediaPipe."""

    def track(self, rgb: np.ndarray, t_ms: int) -> SemanticCode:
        t = (t_ms & 0xFFFFFFFF) / 1000.0
        blend = np.zeros(52, np.float32)
        blend[ARKIT_INDEX["jawOpen"]] = 0.35 * max(0.0, math.sin(2 * math.pi * 3.0 * t))
        blink = 1.0 if (t % 4.0) < 0.15 else 0.0
        blend[ARKIT_INDEX["eyeBlinkLeft"]] = blink
        blend[ARKIT_INDEX["eyeBlinkRight"]] = blink
        blend[ARKIT_INDEX["mouthSmileLeft"]] = blend[ARKIT_INDEX["mouthSmileRight"]] = 0.2
        pose = np.array([10 * math.sin(0.5 * t), 4 * math.sin(0.3 * t), 0,
                         0.1 * math.sin(0.5 * t), 0, 0], np.float32)
        return SemanticCode(t_ms & 0xFFFFFFFF, pose, blend)


def no_face(t_ms: int) -> SemanticCode:
    return SemanticCode(t_ms, np.zeros(6, np.float32), np.zeros(52, np.float32), flags=FLAG_NO_FACE)
