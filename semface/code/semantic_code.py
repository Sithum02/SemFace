"""SemanticCode: what the sender transmits for every captured frame."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channels import MOUTH_ARTICULATION_IDX

FLAG_NO_FACE = 0x01
FLAG_KEYFRAME = 0x02


@dataclass
class SemanticCode:
    t_ms: int
    pose: np.ndarray                       # float32[6]: yaw, pitch, roll (deg), tx, ty, s
    blend: np.ndarray                      # float32[52], ARKit order, each in [0, 1]
    residual: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    flags: int = 0

    def __post_init__(self) -> None:
        self.pose = np.asarray(self.pose, np.float32).reshape(6)
        self.blend = np.asarray(self.blend, np.float32).reshape(52)
        self.residual = np.asarray(self.residual, np.float32).reshape(-1)

    @property
    def no_face(self) -> bool:
        return bool(self.flags & FLAG_NO_FACE)

    def with_mouth(self, articulation: np.ndarray) -> "SemanticCode":
        """Return a copy whose speech-articulation channels are replaced
        (e.g. by values predicted from translated audio)."""
        blend = self.blend.copy()
        blend[list(MOUTH_ARTICULATION_IDX)] = np.asarray(articulation, np.float32)
        return SemanticCode(self.t_ms, self.pose.copy(), blend, self.residual.copy(), self.flags)

    @staticmethod
    def empty(t_ms: int) -> "SemanticCode":
        return SemanticCode(t_ms, np.zeros(6, np.float32), np.zeros(52, np.float32), flags=FLAG_NO_FACE)
