# coding: utf-8
"""Shaping the face in motion, on either side of the wire.

Sender (applied to every code after the neutral calibration, so it travels
in the normal motion stream and everyone, your own preview included, sees the
same face):

  * ExpressionShaper.gain  — "expressiveness": scales the expression channels
    (not the blinks, not the gaze) so a reserved face reads livelier or an
    animated one calmer.
  * ExpressionShaper.eye_contact — gaze stays on the viewer. While you look at
    the screen your eyes sit a little below and beside the camera, and they
    saccade as you read. The neutral calibration removes the offset it saw
    when it was measured; this follows your gaze's own resting point slowly
    (a 6 s average, frozen during blinks), and holds small movements around
    it (a soft dead zone) so your avatar looks at the person you are talking
    to. Deliberate glances away are larger than the dead zone and go through.

Receiver:

  * IdleMotion — a living still for a camera that is off: breathing, blinks
    at irregular intervals and a slow sway, instead of a frozen photo.
  * interpolate — the code between two received ones, for drawing faster
    than the 25–30 codes/s that arrive (smooth motion on a fast GPU).
"""

from __future__ import annotations

import math
import random
import threading
from typing import Optional

import numpy as np

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import SemanticCode

_I = ARKIT_INDEX
BLINK = [_I["eyeBlinkLeft"], _I["eyeBlinkRight"]]
GAZE = [_I[f"eyeLook{d}{s}"] for s in ("Left", "Right") for d in ("Down", "Up", "In", "Out")]
_EXPR = np.ones(52, bool)
_EXPR[BLINK + GAZE] = False
EXPR_IDX = np.flatnonzero(_EXPR)

GAIN_RANGE = (0.5, 1.6)


def _gaze_axes(blend: np.ndarray) -> np.ndarray:
    """Per eye (left, right): vertical (down +) and horizontal (subject's left +)."""
    b = blend
    vl = b[_I["eyeLookDownLeft"]] - b[_I["eyeLookUpLeft"]]
    vr = b[_I["eyeLookDownRight"]] - b[_I["eyeLookUpRight"]]
    hl = b[_I["eyeLookOutLeft"]] - b[_I["eyeLookInLeft"]]       # left eye looks to the subject's left
    hr = b[_I["eyeLookInRight"]] - b[_I["eyeLookOutRight"]]     # right eye too
    return np.array([[vl, hl], [vr, hr]], np.float32)


def _set_gaze(blend: np.ndarray, axes: np.ndarray) -> None:
    (vl, hl), (vr, hr) = axes
    for side, v, h, toward, away in (("Left", vl, hl, "Out", "In"), ("Right", vr, hr, "In", "Out")):
        blend[_I[f"eyeLookDown{side}"]] = max(v, 0.0)
        blend[_I[f"eyeLookUp{side}"]] = max(-v, 0.0)
        blend[_I[f"eyeLook{toward}{side}"]] = max(h, 0.0)
        blend[_I[f"eyeLook{away}{side}"]] = max(-h, 0.0)


def soft_deadzone(x: np.ndarray, dz: float) -> np.ndarray:
    """0 inside ±dz, then rising with slope 1 (continuous, so no jump at the edge)."""
    return np.sign(x) * np.maximum(np.abs(x) - dz, 0.0)


class ExpressionShaper:
    """Sender-side shaping, called on the capture thread for every code with
    a face. Settings may be changed from any thread."""

    def __init__(self, gain: float = 1.0, eye_contact: bool = True, *,
                 gaze_tau_s: float = 6.0, deadzone: float = 0.14):
        self.gain = float(gain)
        self.eye_contact = bool(eye_contact)
        self.gaze_tau_s = gaze_tau_s
        self.deadzone = deadzone
        self._center: Optional[np.ndarray] = None     # (2, 2) gaze resting point
        self._last_t: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.eye_contact or abs(self.gain - 1.0) > 1e-3

    def reset(self):
        with self._lock:
            self._center, self._last_t = None, None

    def __call__(self, code: SemanticCode, t_s: float) -> SemanticCode:
        if code.no_face or not self.active:
            return code
        blend = code.blend.copy()
        g = float(np.clip(self.gain, *GAIN_RANGE))
        if abs(g - 1.0) > 1e-3:
            blend[EXPR_IDX] = np.clip(blend[EXPR_IDX] * g, 0.0, 1.0)
        if self.eye_contact:
            axes = _gaze_axes(blend)
            with self._lock:
                blinking = float(blend[BLINK].max()) > 0.35   # blinks pull the gaze channels down
                if self._center is None:
                    self._center = axes.copy()
                elif not blinking:
                    dt = 0.0 if self._last_t is None else max(0.0, min(0.5, t_s - self._last_t))
                    a = 1.0 - math.exp(-dt / self.gaze_tau_s)
                    self._center += a * (axes - self._center)
                self._last_t = t_s
                center = self._center.copy()
            _set_gaze(blend, soft_deadzone(axes - center, self.deadzone))
        return SemanticCode(code.t_ms, code.pose, blend, code.residual, code.flags)


# ── receiver ─────────────────────────────────────────────────────────────────

def interpolate(a: SemanticCode, b: SemanticCode, alpha: float) -> SemanticCode:
    """The code `alpha` of the way from a to b (0 = a). Blinks are not blended
    across a whole step (a half-closed eye for one frame looks wrong): they
    switch at the midpoint."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blend = a.blend + alpha * (b.blend - a.blend)
    pose = a.pose + alpha * (b.pose - a.pose)
    if abs(float(b.blend[BLINK].mean() - a.blend[BLINK].mean())) > 0.5:
        blend[BLINK] = (a if alpha < 0.5 else b).blend[BLINK]
    return SemanticCode(a.t_ms, pose.astype(np.float32), blend.astype(np.float32), a.residual, a.flags)


class IdleMotion:
    """Gentle motion for a face whose camera is off. `code(t_s)` is
    deterministic for a given seed, so it renders the same on replay."""

    def __init__(self, seed: Optional[int] = None, base: Optional[SemanticCode] = None):
        self.rng = random.Random(seed)
        self.base_blend = np.zeros(52, np.float32)
        self.base_blend[[_I["mouthSmileLeft"], _I["mouthSmileRight"]]] = 0.12   # a slight, friendly rest
        self.phase = [self.rng.uniform(0, 2 * math.pi) for _ in range(6)]
        self._blinks: list = []                    # blink start times (s)
        self._next_blink = None

    def _blink(self, t: float) -> float:
        if self._next_blink is None:
            self._next_blink = t + self.rng.uniform(0.5, 2.0)
        while t >= self._next_blink:
            self._blinks.append(self._next_blink)
            # mostly 2.5–5 s apart, sometimes a quick double blink
            gap = 0.35 if self.rng.random() < 0.15 else self.rng.uniform(2.5, 5.0)
            self._next_blink += gap
        self._blinks = [s for s in self._blinks if t - s < 0.5]
        v = 0.0
        for s in self._blinks:
            d = t - s                              # 0.07 s closing, 0.18 s opening
            if 0 <= d < 0.07:
                v = max(v, d / 0.07)
            elif 0.07 <= d < 0.25:
                v = max(v, 1.0 - (d - 0.07) / 0.18)
        return v

    def offsets(self, t_s: float) -> tuple:
        """(pose offsets, blink 0..1, jaw) at `t_s`: a slow sway and breathing
        to add to a held pose, and the blink and breath to draw with it."""
        p = self.phase
        yaw = 3.0 * math.sin(0.23 * t_s + p[0]) + 1.2 * math.sin(0.61 * t_s + p[1])
        pitch = 1.8 * math.sin(0.19 * t_s + p[2]) + 0.8 * math.sin(0.42 * t_s + p[3])
        roll = 1.2 * math.sin(0.17 * t_s + p[4])
        breath = math.sin(2 * math.pi * t_s / 4.2 + p[5])          # ~14 breaths a minute
        pose = np.array([yaw, pitch, roll, 0.0, 0.004 * breath, 0.0])
        return pose, self._blink(t_s), 0.015 * (1 + breath)        # lips part a touch on the in-breath

    def code(self, t_s: float, t_ms: int = 0) -> SemanticCode:
        pose, blink, jaw = self.offsets(t_s)
        blend = self.base_blend.copy()
        blend[BLINK] = blink
        blend[_I["jawOpen"]] = jaw
        return SemanticCode(int(t_ms) & 0xFFFFFFFF, pose.astype(np.float32), blend)


__all__ = ["ExpressionShaper", "GAIN_RANGE", "IdleMotion", "interpolate", "soft_deadzone"]
