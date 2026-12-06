"""The receiver renderer interface, shared by every renderer in SemFace.

A renderer turns one participant's reference frames into an ``Avatar`` once
(``build``), then draws a frame per ``SemanticCode`` (``render``). Model-based
renderers also offer ``render_flame`` that takes FLAME parameters directly, so
they can be benchmarked without the ARKit -> FLAME mapping.

This module only needs numpy, so the app and tests can import it anywhere.
"""
from __future__ import annotations

import logging
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, runtime_checkable

import numpy as np

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import SemanticCode

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"
CACHE_DIR = REPO_ROOT / "outputs" / "cache"


class RendererUnavailable(RuntimeError):
    """Raised when a model-based renderer cannot load (repo, weights or a
    CUDA extension missing). The message says what to install."""


# ── the interface ────────────────────────────────────────────────────────────

@dataclass
class Avatar:
    """One participant's identity, built once from their reference frames.

    ``state`` holds the renderer's own data (cached Gaussians, shape code,
    camera ...); other modules must treat it as opaque.
    """
    renderer: str                       # name of the renderer that built it
    size: int                           # output side in pixels (outputs are square)
    reference: np.ndarray               # the cropped reference actually used, RGB uint8 HxWx3
    state: dict[str, Any] = field(default_factory=dict)
    build_s: float = 0.0                # wall time of build(), seconds
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Renderer(Protocol):
    name: str

    def build(self, reference_frames: list[np.ndarray]) -> Avatar:
        """RGB uint8 HxWx3 frames -> Avatar. Done once per participant."""
        ...

    def render(self, avatar: Avatar, code: SemanticCode) -> np.ndarray:
        """-> RGB uint8 HxWx3 (or RGBA HxWx4) at the renderer's resolution."""
        ...


# ── FLAME parameters (the input of render_flame) ─────────────────────────────

# Canonical keys and sizes. All rotations are axis-angle in radians, FLAME
# convention (x right, y up, z towards the camera).
FLAME_SIZES: dict[str, int] = {
    "expression": 100,   # FLAME expression PCA coefficients (fewer -> zero padded)
    "jaw_pose": 3,       # jaw joint rotation; x component > 0 opens the mouth
    "global_pose": 3,    # head rotation relative to the camera
    "neck_pose": 3,      # extra neck rotation (LAM uses it; GAGAvatar folds it into global)
    "eye_pose": 6,       # left eye (3) + right eye (3)
    "translation": 3,    # LAM only; None/zeros -> use the reference's translation
}

_ALIASES: dict[str, str] = {
    "exp": "expression", "expr": "expression", "expcode": "expression",
    "jaw": "jaw_pose", "jawpose": "jaw_pose",
    "global": "global_pose", "global_rot": "global_pose", "globalpose": "global_pose",
    "rotation": "global_pose", "head_pose": "global_pose", "root_pose": "global_pose",
    "neck": "neck_pose",
    "eye": "eye_pose", "eyes": "eye_pose", "eyes_pose": "eye_pose", "eyecode": "eye_pose",
    "trans": "translation", "transl": "translation",
}


def normalize_flame_params(params: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Accept the key spellings used by different FLAME tools and return
    float32 arrays of the canonical sizes. Missing keys become zeros, except
    'translation', which is left out so the renderer can use its default."""
    out: dict[str, np.ndarray] = {}
    for key, value in params.items():
        if value is None:
            continue
        name = _ALIASES.get(key, key)
        if name not in FLAME_SIZES:
            continue                      # e.g. 'eyelids', 'shape': ignored here
        arr = np.asarray(_to_numpy(value), np.float32).reshape(-1)
        n = FLAME_SIZES[name]
        if arr.size < n:                  # pad (e.g. 50 SMIRK expressions -> 100)
            arr = np.concatenate([arr, np.zeros(n - arr.size, np.float32)])
        out[name] = arr[:n]
    for name, n in FLAME_SIZES.items():
        if name not in out and name != "translation":
            out[name] = np.zeros(n, np.float32)
    return out


def _to_numpy(x: Any) -> Any:
    """torch tensors -> numpy without importing torch."""
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return x


# ── rotations (numpy, no scipy needed) ───────────────────────────────────────

# Sign of (yaw, pitch, roll) when turning SemanticCode.pose into a FLAME head
# rotation. Check visually once the tracker and a renderer both run
# (bench --drive code) and flip a sign here if the head turns the wrong way.
POSE_SIGN = np.array([1.0, 1.0, 1.0], np.float32)


def euler_deg_to_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Ry(yaw) @ Rx(pitch) @ Rz(roll), angles in degrees."""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return (ry @ rx @ rz).astype(np.float64)


def matrix_to_euler_deg(r: np.ndarray) -> tuple[float, float, float]:
    """Inverse of euler_deg_to_matrix -> (yaw, pitch, roll) in degrees."""
    pitch = math.asin(float(np.clip(-r[1, 2], -1.0, 1.0)))
    yaw = math.atan2(r[0, 2], r[2, 2])
    roll = math.atan2(r[1, 0], r[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues' formula."""
    aa = np.asarray(aa, np.float64).reshape(3)
    theta = float(np.linalg.norm(aa))
    if theta < 1e-12:
        return np.eye(3)
    k = aa / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * (kx @ kx)


def matrix_to_axis_angle(r: np.ndarray) -> np.ndarray:
    """Log map of a rotation matrix (robust near 0 and near pi)."""
    r = np.asarray(r, np.float64)
    cos = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    theta = math.acos(cos)
    if theta < 1e-8:
        return np.zeros(3, np.float32)
    if math.pi - theta < 1e-4:            # near 180 degrees: use the diagonal
        axis = np.sqrt(np.maximum((np.diag(r) + 1.0) / 2.0, 0.0))
        # fix the signs from the off-diagonal terms
        if r[0, 1] < 0: axis[1] = -axis[1]
        if r[0, 2] < 0: axis[2] = -axis[2]
        return (axis / max(np.linalg.norm(axis), 1e-12) * theta).astype(np.float32)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return (w / (2.0 * math.sin(theta)) * theta).astype(np.float32)


def pose_to_global_axis_angle(pose6: np.ndarray) -> np.ndarray:
    """SemanticCode.pose (yaw, pitch, roll in degrees, ...) -> FLAME global
    head rotation as axis-angle (radians)."""
    yaw, pitch, roll = (np.asarray(pose6, np.float32)[:3] * POSE_SIGN).tolist()
    return matrix_to_axis_angle(euler_deg_to_matrix(yaw, pitch, roll))


def head_rotation(params: Mapping[str, np.ndarray]) -> np.ndarray:
    """global_pose combined with neck_pose into one axis-angle (for renderers
    that only have one head rotation, like GAGAvatar)."""
    g = axis_angle_to_matrix(params["global_pose"])
    n = axis_angle_to_matrix(params.get("neck_pose", np.zeros(3)))
    return matrix_to_axis_angle(g @ n)


# ── SemanticCode -> FLAME ────────────────────────────────────────────────────

ArkitToFlameFn = Callable[[np.ndarray, np.ndarray], Mapping[str, Any]]

_JAW_OPEN_RAD = 0.35      # jawOpen = 1 -> about 20 degrees of jaw rotation
_GAZE_RAD = 0.35          # eyeLook* = 1 -> about 20 degrees of gaze


def fallback_arkit_to_flame(blend52: np.ndarray, pose6: np.ndarray) -> dict[str, np.ndarray]:
    """A crude stand-in used only while semface/code/arkit_to_flame.py is
    missing: jaw, gaze and head pose only, expression left at zero."""
    b = np.asarray(blend52, np.float32).reshape(52)
    i = ARKIT_INDEX
    jaw = np.array([_JAW_OPEN_RAD * b[i["jawOpen"]],
                    0.1 * (b[i["jawLeft"]] - b[i["jawRight"]]), 0.0], np.float32)

    def gaze(side: str) -> np.ndarray:
        # 'In' for the left eye looks right, so left/right signs differ
        sgn = 1.0 if side == "Left" else -1.0
        yaw = sgn * (b[i[f"eyeLookIn{side}"]] - b[i[f"eyeLookOut{side}"]])
        pitch = b[i[f"eyeLookDown{side}"]] - b[i[f"eyeLookUp{side}"]]
        return np.array([pitch, yaw, 0.0], np.float32) * _GAZE_RAD

    return {
        "expression": np.zeros(100, np.float32),
        "jaw_pose": jaw,
        "global_pose": pose_to_global_axis_angle(pose6),
        "neck_pose": np.zeros(3, np.float32),
        "eye_pose": np.concatenate([gaze("Left"), gaze("Right")]),
    }


def load_arkit_to_flame(map_path: str | Path | None = None) -> tuple[ArkitToFlameFn, str]:
    """Return (mapping, source). Uses semface.code.arkit_to_flame.ArkitToFlame:
    ``.load(map_path)`` for a fitted map (map_path, or the env var
    SEMFACE_ARKIT2FLAME), else its hand-made ``.default()`` (jaw + eyes).
    If that module cannot be used, the crude fallback above."""
    import os
    path = map_path or os.environ.get("SEMFACE_ARKIT2FLAME")
    try:
        from semface.code.arkit_to_flame import ArkitToFlame  # type: ignore
        if path:
            return ArkitToFlame.load(path), f"ArkitToFlame.load({path})"
        return ArkitToFlame.default(), "ArkitToFlame.default"
    except Exception as exc:  # module missing, or the map file missing/bad
        log.warning("ArkitToFlame unavailable (%s); using the crude fallback mapping", exc)
        return fallback_arkit_to_flame, "fallback"


def code_to_flame(code: SemanticCode, mapping: ArkitToFlameFn) -> dict[str, np.ndarray]:
    """SemanticCode -> canonical FLAME dict, through the given mapping."""
    raw = dict(mapping(code.blend, code.pose))
    params = normalize_flame_params(raw)
    if not any(k in raw for k in ("global_pose", "rotation", "global", "head_pose", "neck_pose")):
        params["global_pose"] = pose_to_global_axis_angle(code.pose)
    return params


# ── small image helpers ──────────────────────────────────────────────────────

def as_rgb_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img[..., :3])


def load_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as RGB uint8 HxWx3 (needs Pillow)."""
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def center_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def resize_rgb(img: np.ndarray, size: int) -> np.ndarray:
    """Square resize; Pillow if present, else nearest neighbour."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    except ImportError:
        idx_y = (np.arange(size) * img.shape[0] / size).astype(int)
        idx_x = (np.arange(size) * img.shape[1] / size).astype(int)
        return img[idx_y][:, idx_x]


# ── helpers for adapters that import third-party repos ───────────────────────

def add_to_sys_path(path: Path) -> None:
    p = str(Path(path).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)


@contextmanager
def working_dir(path: Path) -> Iterator[None]:
    """Some upstream code opens files relative to its repo root."""
    import os
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def s(self) -> float:
        return time.perf_counter() - self.t0
