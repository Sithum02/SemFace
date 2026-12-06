"""A synthetic but realistic driving sequence for benchmarks and tests.

Talking jaw (open/close at about 4 Hz, the syllable rate of speech), slow head
yaw of +-25 degrees with smaller pitch and roll, blinks every few seconds,
gaze shifts, and a slow smooth drift of the first FLAME expression
coefficients. The same timeline is available both as SemanticCode (ARKit) and
as native FLAME parameters, so the FLAME path needs no ARKit -> FLAME mapping.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import SemanticCode

from .base import pose_to_global_axis_angle

_JAW_OPEN_RAD = 0.35      # matches base.fallback_arkit_to_flame


@dataclass
class SyntheticDriver:
    fps: float = 25.0
    jaw_hz: float = 4.0
    jaw_max: float = 0.7           # peak jawOpen (ARKit units, 0..1)
    yaw_deg: float = 25.0
    yaw_hz: float = 0.2
    pitch_deg: float = 6.0
    pitch_hz: float = 0.33
    roll_deg: float = 4.0
    roll_hz: float = 0.13
    blink_every_s: float = 3.0
    blink_s: float = 0.15          # full close-open duration
    expr_dims: int = 10
    expr_amp: float = 0.8          # FLAME expression coefficients are roughly N(0, 1)
    seed: int = 0
    _phases: np.ndarray = field(init=False, repr=False)
    _freqs: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self._phases = rng.uniform(0, 2 * math.pi, self.expr_dims)
        self._freqs = rng.uniform(0.1, 0.6, self.expr_dims)

    # ── shared timeline ──────────────────────────────────────────────────────

    def t(self, i: int) -> float:
        return i / self.fps

    def jaw_open(self, t: float) -> float:
        """0..jaw_max, raised cosine at jaw_hz with a slow loudness envelope."""
        env = 0.75 + 0.25 * math.sin(2 * math.pi * 0.31 * t)
        return self.jaw_max * env * 0.5 * (1 - math.cos(2 * math.pi * self.jaw_hz * t))

    def blink(self, t: float) -> float:
        """0..1 triangle pulse every blink_every_s seconds."""
        phase = (t + 0.5) % self.blink_every_s
        if phase >= self.blink_s:
            return 0.0
        return 1.0 - abs(2 * phase / self.blink_s - 1.0)

    def pose(self, t: float) -> np.ndarray:
        yaw = self.yaw_deg * math.sin(2 * math.pi * self.yaw_hz * t)
        pitch = self.pitch_deg * math.sin(2 * math.pi * self.pitch_hz * t + 0.7)
        roll = self.roll_deg * math.sin(2 * math.pi * self.roll_hz * t + 1.3)
        tx = 0.05 * math.sin(2 * math.pi * 0.11 * t)
        ty = 0.03 * math.sin(2 * math.pi * 0.07 * t)
        return np.array([yaw, pitch, roll, tx, ty, math.log(0.35)], np.float32)

    def gaze(self, t: float) -> tuple[float, float]:
        """(right, up) in -1..1: piecewise-constant saccades every ~1.2 s."""
        k = int(t / 1.2)
        rng = np.random.default_rng(self.seed * 1000 + k)
        g = rng.uniform(-0.4, 0.4, 2)
        return float(g[0]), float(g[1])

    # ── as SemanticCode (ARKit 52 + pose) ────────────────────────────────────

    def code(self, i: int) -> SemanticCode:
        t = self.t(i)
        b = np.zeros(52, np.float32)
        x = ARKIT_INDEX
        jaw = self.jaw_open(t)
        b[x["jawOpen"]] = jaw
        b[x["mouthLowerDownLeft"]] = b[x["mouthLowerDownRight"]] = 0.4 * jaw
        b[x["mouthFunnel"]] = 0.3 * max(0.0, math.sin(2 * math.pi * 0.9 * t)) * jaw
        smile = 0.25 + 0.2 * math.sin(2 * math.pi * 0.05 * t)
        b[x["mouthSmileLeft"]] = b[x["mouthSmileRight"]] = smile
        b[x["browInnerUp"]] = 0.3 * max(0.0, math.sin(2 * math.pi * 0.17 * t))
        bl = self.blink(t)
        b[x["eyeBlinkLeft"]] = b[x["eyeBlinkRight"]] = bl
        right, up = self.gaze(t)
        # looking to the subject's right: right eye looks out, left eye looks in
        b[x["eyeLookOutRight"]] = b[x["eyeLookInLeft"]] = max(0.0, right)
        b[x["eyeLookInRight"]] = b[x["eyeLookOutLeft"]] = max(0.0, -right)
        b[x["eyeLookUpLeft"]] = b[x["eyeLookUpRight"]] = max(0.0, up)
        b[x["eyeLookDownLeft"]] = b[x["eyeLookDownRight"]] = max(0.0, -up)
        return SemanticCode(int(round(t * 1000)), self.pose(t), np.clip(b, 0, 1))

    # ── as native FLAME parameters ───────────────────────────────────────────

    def flame(self, i: int) -> dict[str, np.ndarray]:
        """FLAME has no eyelid parameter, so blinks only reach a renderer
        through the SemanticCode path (if the ARKit -> FLAME mapping has them)."""
        t = self.t(i)
        expr = np.zeros(100, np.float32)
        expr[: self.expr_dims] = self.expr_amp * np.sin(2 * math.pi * self._freqs * t + self._phases)
        right, up = self.gaze(t)
        eye = np.array([-up * 0.3, right * 0.3, 0.0], np.float32)
        return {
            "expression": expr,
            "jaw_pose": np.array([_JAW_OPEN_RAD * self.jaw_open(t), 0.0, 0.0], np.float32),
            "global_pose": pose_to_global_axis_angle(self.pose(t)),
            "neck_pose": np.zeros(3, np.float32),
            "eye_pose": np.concatenate([eye, eye]),
        }
