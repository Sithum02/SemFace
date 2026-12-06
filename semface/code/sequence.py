"""A sequence of SemanticCodes as plain arrays, and its .npz file format.

npz keys: t_ms (T,) int64, pose (T, 6) float32, blend (T, 52) float32,
flags (T,) uint8, fps () float, channels (52,) str; optional landmarks
(T, 478, 3) float16 and any extra arrays the caller adds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np

from .channels import ARKIT_52, POSE_FIELDS
from .semantic_code import FLAG_NO_FACE, SemanticCode


@dataclass
class CodeArrays:
    t_ms: np.ndarray                     # (T,) int64
    pose: np.ndarray                     # (T, 6) float32
    blend: np.ndarray                    # (T, 52) float32
    flags: np.ndarray                    # (T,) uint8
    fps: float = 25.0
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t_ms.shape[0])

    @property
    def face(self) -> np.ndarray:
        """(T,) bool: True where a face was found."""
        return (self.flags & FLAG_NO_FACE) == 0

    def codes(self) -> list[SemanticCode]:
        return [SemanticCode(int(t), p, b, flags=int(f))
                for t, p, b, f in zip(self.t_ms, self.pose, self.blend, self.flags)]


CodesLike = Union[CodeArrays, Sequence[SemanticCode], Iterable[SemanticCode], dict]


def as_arrays(codes: CodesLike, fps: float | None = None) -> CodeArrays:
    """Accept a CodeArrays, a list of SemanticCode, or a dict / npz with
    t_ms/pose/blend/flags arrays."""
    if isinstance(codes, CodeArrays):
        if fps is not None:
            codes.fps = float(fps)
        return codes
    if isinstance(codes, (dict, np.lib.npyio.NpzFile)):
        T = len(codes["pose"])
        flags = codes["flags"] if "flags" in codes else np.zeros(T, np.uint8)
        t_ms = codes["t_ms"] if "t_ms" in codes else np.arange(T) * (1000.0 / (fps or 25.0))
        f = fps if fps is not None else (float(codes["fps"]) if "fps" in codes else 25.0)
        return CodeArrays(np.asarray(t_ms, np.int64), np.asarray(codes["pose"], np.float32),
                          np.asarray(codes["blend"], np.float32), np.asarray(flags, np.uint8), f)
    codes = list(codes)
    if not codes:
        return CodeArrays(np.zeros(0, np.int64), np.zeros((0, 6), np.float32),
                          np.zeros((0, 52), np.float32), np.zeros(0, np.uint8), fps or 25.0)
    return CodeArrays(
        np.array([c.t_ms for c in codes], np.int64),
        np.stack([c.pose for c in codes]).astype(np.float32),
        np.stack([c.blend for c in codes]).astype(np.float32),
        np.array([c.flags for c in codes], np.uint8),
        fps or 25.0,
    )


def save_npz(path: str | Path, codes: CodesLike, fps: float | None = None, **extra) -> Path:
    """Write a code sequence (plus any extra arrays) to .npz."""
    a = as_arrays(codes, fps)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t_ms=a.t_ms, pose=a.pose, blend=a.blend, flags=a.flags,
                        fps=np.float64(a.fps), channels=np.array(ARKIT_52),
                        pose_fields=np.array(POSE_FIELDS), **extra)
    return path


def load_npz(path: str | Path) -> CodeArrays:
    with np.load(path, allow_pickle=False) as z:
        a = as_arrays(z)
        a.extra = {k: z[k] for k in z.files
                   if k not in ("t_ms", "pose", "blend", "flags", "fps", "channels", "pose_fields")}
    return a
