"""One-Euro filter (Casiez et al., CHI 2012), vectorised over channels.

A low-pass filter whose cutoff rises with speed: still faces are smoothed
hard (less jitter, fewer bits), fast motion (blinks, mouth) passes with little
lag. Per channel:
    cutoff = min_cutoff + beta * |smoothed derivative|
"""
from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff: np.ndarray, dt: float) -> np.ndarray:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff: float = 1.0) -> None:
        """min_cutoff (Hz) and beta may be scalars or per-channel arrays."""
        self.min_cutoff = np.asarray(min_cutoff, np.float64)
        self.beta = np.asarray(beta, np.float64)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x: np.ndarray, t_s: float) -> np.ndarray:
        """Filter one sample `x` taken at time `t_s` (seconds)."""
        x = np.asarray(x, np.float64)
        if self._x is None or self._t is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t_s
            return x.copy()
        dt = t_s - self._t
        if dt <= 0:                       # repeated / out-of-order stamp
            dt = 1e-3
        dx = (x - self._x) / dt
        a_d = _alpha(np.asarray(self.d_cutoff), dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = _alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t_s
        return self._x.copy()
