"""A renderer that needs no model: the reference frame, moved by the head pose,
with a debug overlay (pose numbers and axes, jawOpen and blink bars, a cartoon
mouth). Lets the tracker, codec, server and app run end to end today.

numpy only; Pillow (if installed) adds text and the pose axes.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping

import numpy as np

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import SemanticCode

from .base import (Avatar, as_rgb_uint8, axis_angle_to_matrix, center_square,
                   euler_deg_to_matrix, matrix_to_euler_deg, normalize_flame_params,
                   resize_rgb)

try:
    from PIL import Image, ImageDraw
except ImportError:  # overlay falls back to plain bars
    Image = ImageDraw = None  # type: ignore

_JAW_OPEN_RAD = 0.35      # same scale as base.fallback_arkit_to_flame
_BG = np.array([40, 40, 48], np.uint8)


class StubRenderer:
    """Renderer protocol: build(reference_frames) -> Avatar, render(avatar, code)."""

    name = "stub"

    def __init__(self, size: int = 512, overlay: bool = True, with_alpha: bool = False,
                 move_scale: float = 0.12) -> None:
        self.size = int(size)
        self.overlay = overlay
        self.with_alpha = with_alpha
        self.move_scale = move_scale      # pose -> pixel shift, as a fraction of size

    # ── Renderer protocol ────────────────────────────────────────────────────

    def build(self, reference_frames: list[np.ndarray]) -> Avatar:
        if not reference_frames:
            raise ValueError("no reference frames")
        t0 = time.perf_counter()
        ref = resize_rgb(center_square(as_rgb_uint8(reference_frames[0])), self.size)
        s = self.size
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        state = {"xx": xx - s / 2, "yy": yy - s / 2, "last": None}
        return Avatar(self.name, s, ref, state, time.perf_counter() - t0,
                      meta={"n_reference": len(reference_frames)})

    def render(self, avatar: Avatar, code: SemanticCode) -> np.ndarray:
        b = code.blend
        info = {
            "yaw": float(code.pose[0]), "pitch": float(code.pose[1]), "roll": float(code.pose[2]),
            "tx": float(code.pose[3]), "ty": float(code.pose[4]), "s": float(code.pose[5]),
            "jaw": float(b[ARKIT_INDEX["jawOpen"]]),
            "blink_l": float(b[ARKIT_INDEX["eyeBlinkLeft"]]),
            "blink_r": float(b[ARKIT_INDEX["eyeBlinkRight"]]),
            "smile": float(b[ARKIT_INDEX["mouthSmileLeft"]] + b[ARKIT_INDEX["mouthSmileRight"]]) / 2,
            "t_ms": int(code.t_ms), "no_face": code.no_face, "src": "code",
        }
        return self._draw(avatar, info)

    def set_background(self, avatar: Avatar, rgb) -> None:
        """Fill what the moved reference leaves uncovered with `rgb` (or grey)."""
        avatar.state["background"] = (None if rgb is None else
                                      resize_rgb(center_square(as_rgb_uint8(rgb)), avatar.size))

    # ── FLAME path (same signature as the model adapters) ────────────────────

    def render_flame(self, avatar: Avatar, flame_params: Mapping[str, Any]) -> np.ndarray:
        p = normalize_flame_params(flame_params)
        rot = axis_angle_to_matrix(p["global_pose"]) @ axis_angle_to_matrix(p["neck_pose"])
        yaw, pitch, roll = matrix_to_euler_deg(rot)
        info = {
            "yaw": yaw, "pitch": pitch, "roll": roll, "tx": 0.0, "ty": 0.0, "s": 0.0,
            "jaw": float(np.clip(p["jaw_pose"][0] / _JAW_OPEN_RAD, 0, 1)),
            "blink_l": 0.0, "blink_r": 0.0, "smile": 0.0,
            "t_ms": -1, "no_face": False, "src": "flame",
        }
        return self._draw(avatar, info)

    # ── drawing ──────────────────────────────────────────────────────────────

    def _draw(self, avatar: Avatar, info: dict[str, Any]) -> np.ndarray:
        s = avatar.size
        if info["no_face"] and avatar.state.get("last") is not None:
            img = avatar.state["last"].copy()            # hold the last good frame
        else:
            img = self._warp(avatar, info)
            if self.overlay:
                self._cartoon(img, info)
            avatar.state["last"] = img.copy()
        if self.overlay:
            img = self._overlay(img, info)
        if self.with_alpha:
            img = np.concatenate([img, np.full((s, s, 1), 255, np.uint8)], axis=2)
        return img

    def _warp(self, avatar: Avatar, info: dict[str, Any]) -> np.ndarray:
        """Inverse-map a 2D similarity: roll rotates, yaw/pitch and tx/ty shift."""
        s = avatar.size
        k = self.move_scale * s
        dx = k * (math.sin(math.radians(info["yaw"])) * 1.5 + info["tx"])
        dy = k * (math.sin(math.radians(info["pitch"])) * 1.5 + info["ty"])
        c, sn = math.cos(math.radians(info["roll"])), math.sin(math.radians(info["roll"]))
        xx = avatar.state["xx"] - dx
        yy = avatar.state["yy"] - dy
        src_x = (c * xx + sn * yy + s / 2).astype(np.int32)
        src_y = (-sn * xx + c * yy + s / 2).astype(np.int32)
        inside = (src_x >= 0) & (src_x < s) & (src_y >= 0) & (src_y < s)
        out = avatar.reference[np.clip(src_y, 0, s - 1), np.clip(src_x, 0, s - 1)]
        bg = avatar.state.get("background")
        out[~inside] = _BG if bg is None else bg[~inside]
        return out

    def _cartoon(self, img: np.ndarray, info: dict[str, Any]) -> None:
        """A translucent mouth ellipse that opens with jawOpen, so A/V sync
        and the translated-speech mouth are visible without a model."""
        s = img.shape[0]
        k = self.move_scale * s
        cx = s * 0.5 + k * (math.sin(math.radians(info["yaw"])) * 1.5 + info["tx"])
        cy = s * 0.74 + k * (math.sin(math.radians(info["pitch"])) * 1.5 + info["ty"])
        ry = 2 + info["jaw"] * s * 0.09
        rx = s * 0.10 * (1.0 + 0.4 * info["smile"])
        y0, y1 = int(max(0, cy - ry)), int(min(s, cy + ry + 1))
        x0, x1 = int(max(0, cx - rx)), int(min(s, cx + rx + 1))
        if y1 <= y0 or x1 <= x0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        patch = img[y0:y1, x0:x1]
        patch[m] = (0.4 * patch[m] + 0.6 * np.array([120, 20, 30])).astype(np.uint8)

    def _overlay(self, img: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        s = img.shape[0]
        img = img.copy()
        # bars along the right edge: jawOpen (tall), blink L / R (short)
        bar_w = max(6, s // 40)
        x = s - 3 * bar_w - 8
        for j, (val, colour, h) in enumerate(((info["jaw"], (230, 80, 80), 0.5),
                                              (info["blink_l"], (80, 160, 230), 0.2),
                                              (info["blink_r"], (80, 160, 230), 0.2))):
            x0 = x + j * (bar_w + 2)
            y_bot = int(s * 0.95)
            y_top = int(y_bot - h * s)
            img[y_top:y_bot, x0:x0 + bar_w] = (30, 30, 30)
            fill = int((y_bot - y_top) * float(np.clip(val, 0, 1)))
            if fill > 0:
                img[y_bot - fill:y_bot, x0:x0 + bar_w] = colour
        if ImageDraw is None:
            return img
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        # head-pose axes at the image centre (x red, y green, z blue)
        r = euler_deg_to_matrix(info["yaw"], info["pitch"], info["roll"])
        c = np.array([s * 0.5, s * 0.45])
        L = s * 0.12
        for axis, colour in ((0, (255, 60, 60)), (1, (60, 255, 60)), (2, (60, 120, 255))):
            v = r[:, axis]
            end = c + L * np.array([v[0], -v[1]])        # image y points down
            d.line([tuple(c), tuple(end)], fill=colour, width=max(2, s // 170))
        lines = [
            f"{self.name} [{info['src']}]  t={info['t_ms']} ms",
            f"yaw {info['yaw']:+6.1f}  pitch {info['pitch']:+6.1f}  roll {info['roll']:+6.1f}",
            f"tx {info['tx']:+.2f} ty {info['ty']:+.2f} s {info['s']:+.2f}",
            f"jawOpen {info['jaw']:.2f}  blink {info['blink_l']:.2f}/{info['blink_r']:.2f}",
        ]
        if info["no_face"]:
            lines.append("NO FACE (holding last frame)")
        y = 6
        for line in lines:
            d.rectangle([4, y - 1, 8 + 6 * len(line), y + 11], fill=(0, 0, 0))
            d.text((6, y), line, fill=(255, 255, 255))
            y += 14
        return np.asarray(pil)
