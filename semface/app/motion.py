# coding: utf-8
"""Natural motion: the face a receiver draws always moves like a real head.

What arrives is not smooth. Packets are lost, arrive late and then in a
burst, the sender's tracker loses the face, the camera is turned off. Drawn
as it comes, the head freezes and then jumps to a pose that does not match
the frame before it, and a jump between unmatched frames is what makes a
video look broken. Viewers forgive a face that is a little late, or a little
off for a moment, far more readily.

So with Natural motion on, the renderer never draws a received code
directly. It draws a displayed state that follows the received one:

* Always: each channel follows its target with a critically damped spring
  (SmoothDamp), about 30 ms behind. The receiver looks 30 ms further ahead in
  its jitter buffer (`NaturalMotion.lag_ms`), so lips stay in sync with the
  voice.
* Speed limits: a head turns at most ~360 deg/s and expressions change at a
  human pace. A larger step is spread over frames: the head accelerates and
  settles like a real one. Blinks and eye saccades are allowed their real speed.
* Short gap (no new code): the motion in progress carries on and slows to a
  stop (dead reckoning with friction, ~0.1 s worth), so a head moving up keeps
  moving up and settles instead of freezing.
* Longer gap, face lost, camera off: hold. The last displayed pose stays, and
  it stays alive: breathing, blinks at irregular intervals, a slight sway; the
  mouth relaxes, and moves with the voice if they are still talking. With the
  camera off for longer than a few seconds the head drifts to a rest pose.
* Back: from whatever is displayed, the face glides to the real one at a
  natural speed (a big turn takes a few hundred ms: left, middle, right), then
  follows it closely again. The real face is not shown until the glide reaches
  it: here, flow matters more than showing each frame exactly.

Off: received codes are drawn as they are, with no delay (the previous
behaviour).

`NetworkSimulator` makes the incoming motion look like a bad network (drops,
stalls, bursts) to show the difference in a demo.
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Callable, Optional

import numpy as np

from semface.code.channels import ARKIT_INDEX, MOUTH_ARTICULATION, MOUTH_EMOTION
from semface.code.semantic_code import SemanticCode

from .expression import BLINK, GAZE, IdleMotion

_I = ARKIT_INDEX
NP = 6                                  # pose: yaw, pitch, roll (deg), tx, ty, s
N = NP + 52
ROT = np.arange(0, 3)
BLINK_V = np.array(BLINK) + NP
GAZE_V = np.array(GAZE) + NP
# channels that open the mouth: closed when the face is held and silent
_MOUTH_OPEN = ["jawOpen", "mouthFunnel", "mouthPucker", "mouthLowerDownLeft", "mouthLowerDownRight",
               "mouthUpperUpLeft", "mouthUpperUpRight", "mouthStretchLeft", "mouthStretchRight"]
MOUTH_OPEN_V = np.array([_I[k] for k in _MOUTH_OPEN]) + NP
JAW_V = _I["jawOpen"] + NP

MASK = 0xFFFFFFFF


def _params(rot, trans, scale, expr, blink, gaze) -> np.ndarray:
    p = np.empty(N, np.float64)
    p[0:3], p[3:5], p[5] = rot, trans, scale
    p[NP:] = expr
    p[BLINK_V] = blink
    p[GAZE_V] = gaze
    return p


class Regime:
    """Per-channel spring time (s), top speed and acceleration (per s, s^2)."""

    def __init__(self, t, v, a):
        self.t, self.v, self.a = t, v, a
        self.omega = 2.0 / np.maximum(t, 1e-4)


_FREE = 1e9
# Following live motion: ~30 ms behind, as fast as heads and faces really move.
LIVE = Regime(_params(0.030, 0.030, 0.030, 0.030, 0.012, 0.015),
              _params(360.0, 2.0, 1.0, 10.0, 40.0, 25.0),
              _params(4000.0, 30.0, 15.0, 300.0, _FREE, 3000.0))
# The mouth follows faster: speech moves it at 3-8 Hz, and a 30 ms spring takes ~18 % off a 5 Hz movement (11 Dec).
_SPEECH = np.array([_I[k] for k in (*MOUTH_ARTICULATION, *MOUTH_EMOTION)]) + NP
LIVE.t[_SPEECH], LIVE.v[_SPEECH], LIVE.a[_SPEECH] = 0.015, 20.0, 1200.0
LIVE.omega = 2.0 / LIVE.t
# Gliding back to the real face, or held: unhurried, easing in and out
# (a 60 deg turn takes ~0.6 s, the speed rising and falling like a real one).
GLIDE = Regime(_params(0.090, 0.090, 0.090, 0.070, 0.012, 0.040),
               _params(150.0, 0.6, 0.4, 3.0, 40.0, 6.0),
               _params(900.0, 6.0, 3.0, 40.0, _FREE, 400.0))
STEP_S = 0.004                          # integration step (stable for the 12 ms blink spring)


def follow(x: np.ndarray, v: np.ndarray, goal: np.ndarray, reg: Regime, dt: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """Critically damped spring from (x, v) towards `goal` for `dt` seconds,
    with the regime's speed and acceleration limits. It lags a steady ramp by
    the spring time, and a big step becomes a smooth ease-in, cruise, ease-out."""
    n = max(1, int(math.ceil(dt / STEP_S)))
    h = dt / n
    x, v = x.copy(), v.copy()
    w = reg.omega
    for _ in range(n):
        a = np.clip(w * w * (goal - x) - 2.0 * w * v, -reg.a, reg.a)
        v = np.clip(v + a * h, -reg.v, reg.v)
        x = x + v * h
    return x, v


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _vec(code: SemanticCode) -> np.ndarray:
    return np.concatenate([np.asarray(code.pose, np.float64), np.asarray(code.blend, np.float64)])


class NaturalMotion:
    """The displayed face of one participant. Call `update` once per drawn
    frame, from one thread (the render loop)."""

    lag_ms = 30.0                       # how far behind the received motion the display runs
    gap_after_s = 0.10                  # no new code for this long: carry the motion on
    hold_after_s = 0.35                 # ...and for this long: hold, alive
    carry_tau_s = 0.10                  # how long the carried-on motion takes to slow down
    carry_max_deg = 12.0
    rest_after_s = 5.0                  # camera off this long: drift to a rest pose
    rest_over_s = 4.0

    def __init__(self, seed: Optional[int] = None):
        self.idle = IdleMotion(seed=seed)
        self.reset()

    def reset(self):
        self.x: Optional[np.ndarray] = None          # displayed state
        self.v = np.zeros(N)
        self.mode = "live"                            # live | carry | hold | glide
        self._t: Optional[float] = None
        self._fresh_t: Optional[float] = None         # when the last new code arrived
        self._raw: Optional[np.ndarray] = None        # the last new code
        self._raw_t_ms: Optional[int] = None
        self._raw_vel = np.zeros(N)                   # its velocity, from the codes' own stamps
        self._residual = None
        self._t_ms = 0
        self._anchor: Optional[np.ndarray] = None
        self._hold_t = 0.0
        self._gap_start: Optional[float] = None
        self.gaps = 0                                  # gaps bridged (carry or hold)
        self.longest_gap_s = 0.0
        self.last_gap_s = 0.0

    @property
    def has_state(self) -> bool:
        return self.x is not None

    @property
    def holding_s(self) -> float:
        return (self._t - self._hold_t) if (self.mode == "hold" and self._t is not None) else 0.0

    # ── one frame ────────────────────────────────────────────────────────────

    def update(self, target: Optional[SemanticCode], now: float, *, fresh: bool = False,
               raw: Optional[SemanticCode] = None, cam_off: bool = False,
               voice: float = 0.0) -> Optional[SemanticCode]:
        """The code to draw at `now` (seconds, monotonic).

        `target`: what the received stream says to draw now (None, or a
        no-face code, when there is nothing). `fresh`: a new code arrived since
        the last call; `raw` is that code as received (before any in-between
        interpolation), for the velocity of the motion. `voice`: 0..1 loudness
        of their voice right now (drives the mouth while the face is held)."""
        valid = target is not None and not target.no_face and not cam_off
        dt = 0.0 if self._t is None else min(0.25, max(0.0, now - self._t))
        self._t = now
        if valid:
            self._t_ms = int(target.t_ms) & MASK
            if target.residual is not None:
                self._residual = target.residual
        if valid and fresh:
            self._note_fresh(raw if raw is not None and not raw.no_face else target, now)
        if self.x is None:
            if not valid:
                return None
            self.x = _vec(target)                     # the first face: shown as it is
            self.v[:] = 0.0
            self._fresh_t = now
            return self._code()

        stale = (now - self._fresh_t) if self._fresh_t is not None else 1e9
        if not valid or stale > self.hold_after_s:
            goal, reg = self._hold_goal(now, cam_off, voice)
        elif stale > self.gap_after_s:
            goal, reg = self._carry_goal(target, now, stale, voice)
        else:
            self._end_gap(now)
            goal = _vec(target)
            if self.mode != "live":
                self.mode = "glide"
                err = np.abs(goal - self.x)
                if err[ROT].max() < 1.5 and err[NP:].max() < 0.04:
                    self.mode = "live"
            reg = LIVE if self.mode == "live" else GLIDE
        if dt > 0.0:
            self.x, self.v = follow(self.x, self.v, goal, reg, dt)
            out = (self.x[NP:] < 0.0) | (self.x[NP:] > 1.0)
            if out.any():                              # blendshapes stop at their range
                self.x[NP:] = np.clip(self.x[NP:], 0.0, 1.0)
                self.v[NP:][out] = 0.0
        return self._code()

    def _note_fresh(self, code: SemanticCode, now: float):
        vec = _vec(code)
        t_ms = int(code.t_ms) & MASK
        if self._raw is not None and self._raw_t_ms is not None:
            d = ((t_ms - self._raw_t_ms + 0x80000000) & MASK) - 0x80000000
            if 0 < d <= 200:
                inst = (vec - self._raw) / (d / 1000.0)
                inst[BLINK_V] = 0.0                    # blinks and saccades are not carried on
                inst[GAZE_V] = 0.0
                self._raw_vel = 0.5 * self._raw_vel + 0.5 * inst
            elif d > 200:
                self._raw_vel[:] = 0.0
        self._raw, self._raw_t_ms = vec, t_ms
        self._fresh_t = now

    def _start_gap(self, now: float):
        if self._gap_start is None:
            self._gap_start = now
            self.gaps += 1

    def _end_gap(self, now: float):
        if self._gap_start is not None:
            self.last_gap_s = now - self._gap_start + self.gap_after_s
            self.longest_gap_s = max(self.longest_gap_s, self.last_gap_s)
            self._gap_start = None

    def _carry_goal(self, target: SemanticCode, now: float, stale: float, voice: float):
        """No new code for a moment: the motion in progress carries on, slowing down."""
        self._start_gap(now)
        if self.mode != "carry":
            self.mode = "carry"
        base = self._raw if self._raw is not None else _vec(target)
        s = stale - self.gap_after_s / 2
        reach = self.carry_tau_s * (1.0 - math.exp(-max(0.0, s) / self.carry_tau_s))
        goal = base + self._raw_vel * reach
        goal[ROT] = np.clip(goal[ROT], base[ROT] - self.carry_max_deg, base[ROT] + self.carry_max_deg)
        goal[NP:] = np.clip(goal[NP:], 0.0, 1.0)
        self._voice_mouth(goal, voice)
        return goal, LIVE

    def _hold_goal(self, now: float, cam_off: bool, voice: float):
        """No face to follow: keep the displayed pose, alive."""
        self._start_gap(now)
        if self.mode != "hold":
            self.mode = "hold"
            self._anchor = self.x.copy()
            self._hold_t = now
        h = now - self._hold_t
        a = self._anchor
        goal = a.copy()
        pose_off, blink, breath_jaw = self.idle.offsets(now)
        ramp = _smoothstep(h / 0.8)                   # sway and breathing fade in
        goal[:NP] += 0.6 * ramp * pose_off
        if cam_off and h > self.rest_after_s:
            w = _smoothstep((h - self.rest_after_s) / self.rest_over_s)
            goal[ROT] = (1 - w) * goal[ROT] + w * (0.6 * ramp * pose_off[:3])
        # the expression relaxes: the mouth closes, the rest eases to a third
        relax = math.exp(-h / 0.6)
        goal[NP:] = a[NP:] * (0.35 + 0.65 * relax)
        goal[MOUTH_OPEN_V] = a[MOUTH_OPEN_V] * relax
        goal[GAZE_V] = a[GAZE_V] * (0.6 + 0.4 * relax)
        goal[BLINK_V] = blink
        goal[JAW_V] = max(goal[JAW_V], breath_jaw * ramp)
        self._voice_mouth(goal, voice)
        return goal, GLIDE

    @staticmethod
    def _voice_mouth(goal: np.ndarray, voice: float):
        if voice > 0.05:
            goal[JAW_V] = max(goal[JAW_V], 0.06 + 0.42 * min(1.0, voice))

    def _code(self) -> SemanticCode:
        pose = self.x[:NP].astype(np.float32)
        blend = np.clip(self.x[NP:], 0.0, 1.0).astype(np.float32)
        if self._residual is not None:
            return SemanticCode(self._t_ms, pose, blend, self._residual)
        return SemanticCode(self._t_ms, pose, blend)

    def stats_text(self) -> str:
        if self.mode == "hold":
            now = "holding the face " + f"{self.holding_s:.1f} s"
        elif self.mode in ("carry", "glide"):
            now = "bridging a gap" if self.mode == "carry" else "gliding back"
        else:
            now = "following"
        tail = f", {self.gaps} gaps bridged (longest {self.longest_gap_s * 1000:.0f} ms)" if self.gaps else ""
        return f"natural motion: {now}{tail}"


def changed(a: Optional[SemanticCode], b: Optional[SemanticCode]) -> bool:
    """Worth drawing again? (a visible change from the last drawn code)"""
    if a is None or b is None:
        return True
    dp = np.abs(np.asarray(a.pose) - np.asarray(b.pose))
    return bool(dp[:3].max() > 0.05 or dp[3:].max() > 1e-4
                or np.abs(np.asarray(a.blend) - np.asarray(b.blend)).max() > 0.002)


# ── the bad network, for demos ───────────────────────────────────────────────

class NetworkSimulator:
    """Makes one incoming motion stream look like a bad network: drops a
    share of the messages, and every few seconds holds everything for a
    moment and then lets it through at once (a stall, then a burst).

    `push(message)` returns the messages to deliver now; `poll()` the ones a
    finished stall releases (call it every frame or so). Thread-safe."""

    def __init__(self, drop: float = 0.2, stall_every_s: tuple = (2.5, 5.0),
                 stall_s: tuple = (0.3, 0.6), seed: Optional[int] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.drop = drop
        self.stall_every_s = stall_every_s
        self.stall_s = stall_s
        self.rng = random.Random(seed)
        self.clock = clock
        self._lock = threading.Lock()
        self._held: list = []
        now = clock()
        self._stall_at = now + self.rng.uniform(*stall_every_s)
        self._stall_end = 0.0
        self.dropped = self.stalls = 0

    def _advance(self, now: float):
        if now >= self._stall_at and now >= self._stall_end:
            self._stall_end = self._stall_at + self.rng.uniform(*self.stall_s)
            self._stall_at = self._stall_end + self.rng.uniform(*self.stall_every_s)
            self.stalls += 1

    def push(self, message) -> list:
        with self._lock:
            now = self.clock()
            self._advance(now)
            if self.rng.random() < self.drop:
                self.dropped += 1
                return self._release(now)
            if now < self._stall_end:
                self._held.append(message)
                return []
            return self._release(now) + [message]

    def poll(self) -> list:
        with self._lock:
            now = self.clock()
            self._advance(now)
            return self._release(now)

    def flush(self) -> list:
        with self._lock:
            out, self._held = self._held, []
            return out

    def _release(self, now: float) -> list:
        if self._held and now >= self._stall_end:
            out, self._held = self._held, []
            return out
        return []


__all__ = ["GLIDE", "LIVE", "NaturalMotion", "NetworkSimulator", "Regime", "changed", "follow"]
