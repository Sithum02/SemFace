# coding: utf-8
"""Studio backgrounds, made procedurally: nothing to download or ship, and
only a name goes over the wire. The sender picks one ('state' message, "bg")
and every receiver draws that face over it, so it costs no bandwidth.

Each is a soft portrait-studio backdrop: a lit centre falling off to the
edges, a vignette, a little film grain against banding, and for some a few
out-of-focus lights.
"""

from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np

# name -> (label, centre colour, edge colour, bokeh colours)
BACKGROUNDS = {
    "none": ("Black (as rendered)", None, None, ()),
    "studio": ("Studio grey", (96, 100, 108), (28, 30, 36), ()),
    "blue": ("Deep blue", (52, 92, 150), (10, 20, 44), ()),
    "warm": ("Warm sunset", (214, 140, 92), (64, 28, 34), ((255, 200, 140), (255, 160, 110))),
    "evening": ("Evening lights", (60, 52, 84), (14, 12, 26), ((255, 196, 120), (140, 180, 255), (255, 140, 170))),
    "forest": ("Forest", (88, 120, 84), (16, 30, 22), ((220, 240, 170), (170, 220, 150))),
    "white": ("Bright white", (238, 238, 236), (176, 178, 182), ()),
}


def names() -> list:
    return list(BACKGROUNDS)


def label(name: str) -> str:
    return BACKGROUNDS.get(name, BACKGROUNDS["none"])[0]


@lru_cache(maxsize=16)
def _make(name: str, size: int) -> np.ndarray:
    _, centre, edge, bokeh = BACKGROUNDS[name]
    s = size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / (s - 1)
    # light from above the head's shoulder line, falling off outward
    r = np.sqrt(((xx - 0.5) / 0.75) ** 2 + ((yy - 0.38) / 0.85) ** 2)
    t = np.clip(r, 0, 1) ** 1.6
    c0, c1 = np.array(centre, np.float32), np.array(edge, np.float32)
    img = c0[None, None] * (1 - t[..., None]) + c1[None, None] * t[..., None]
    rng = np.random.default_rng(zlib.crc32(name.encode()))   # the same on every machine
    for _ in range(14 if bokeh else 0):
        col = np.array(bokeh[rng.integers(len(bokeh))], np.float32)
        cx, cy = rng.uniform(0.0, 1.0), rng.uniform(0.0, 0.75)
        if 0.25 < cx < 0.75 and cy > 0.2:                # keep the lights off the head
            cx = cx - 0.3 if cx < 0.5 else cx + 0.3
        rad = rng.uniform(0.03, 0.08)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rad
        disk = np.clip(1.2 - d, 0, 1) ** 1.5 * rng.uniform(0.18, 0.4)
        img = img + disk[..., None] * (col[None, None] - img) * 0.9
    vignette = 1.0 - 0.35 * np.clip(np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.71, 0, 1) ** 2
    img = img * vignette[..., None]
    img = img + rng.normal(0, 1.2, img.shape).astype(np.float32)   # grain: no banding on gradients
    return np.clip(img, 0, 255).astype(np.uint8)


def make(name: str, size: int = 512):
    """RGB uint8 (size x size), or None for "none" / an unknown name."""
    if name not in BACKGROUNDS or BACKGROUNDS[name][1] is None:
        return None
    img = _make(name, int(size))
    img.flags.writeable = False
    return img


__all__ = ["BACKGROUNDS", "label", "make", "names"]
