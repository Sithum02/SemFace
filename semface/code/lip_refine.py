"""The sender's lip correction (train/map/lip_refine.py): mouth values that put the drawn lips where the real ones are."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .pose_utils import euler_to_matrix

# the 68-point lips (48-59 outer, 60-67 inner) and the chin on MediaPipe's mesh; the eye corners and the nose bridge
MP_LIPS = [61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87, 152]
MP_EYES = [33, 133, 362, 263]
MP_NOSE = 168
DEFAULT = Path(__file__).resolve().parents[2] / "weights" / "lip_refine.npz"


def lip_points(landmarks: np.ndarray, euler_deg: np.ndarray, width: float, height: float) -> np.ndarray:
    """(21, 2) lip points and chin of one face, turned to face the camera, in a frame fixed by the eye corners and the
    nose bridge; y down, unit = eye distance. `landmarks`: MediaPipe's (478, 3), `euler_deg`: yaw, pitch, roll."""
    p = np.asarray(landmarks, np.float64)[MP_LIPS + MP_EYES + [MP_NOSE]] * (width, height, width)
    p = (p - p[-1]) * (1, -1, -1)                        # x right, y up, z to the camera
    p = p @ euler_to_matrix(*euler_deg)                  # R.T on the left: undo the head's turn
    q = np.stack([p[:, 0], -p[:, 1]], 1)
    e = q[21:25]
    e0, e1 = (e[0] + e[1]) / 2, (e[2] + e[3]) / 2
    x = e1 - e0
    s = np.linalg.norm(x)
    x = x / s
    o = (e.sum(0) + q[25]) / 5
    return (q[:21] - o) @ np.array([[x[0], -x[1]], [x[1], x[0]]]) / s


def lip_offsets(landmarks, pose, t_ms, face, rest, width, height) -> np.ndarray:
    """(T, 21, 2): a recorded clip's lip points minus their median over the frames `rest`, smoothed as the live sender
    does (the filter restarts when the face is lost)."""
    from ..tracker.smoothing import lip_filter
    pts = np.zeros((len(landmarks), len(MP_LIPS), 2))
    for i in np.flatnonzero(face):
        pts[i] = lip_points(landmarks[i], pose[i, :3], width, height)
    rest = np.asarray(rest)[np.asarray(face)[rest]]
    off = pts - np.median(pts[rest], 0)
    f, had, out = lip_filter(), True, np.zeros_like(off)
    for i, t in enumerate(np.asarray(t_ms)):
        if not face[i]:
            had = False
            continue
        if not had:
            f, had = lip_filter(), True
        out[i] = f(off[i].ravel(), float(t) / 1000.0).reshape(-1, 2)
    return out


class LipRefiner:
    """Calibrated blendshapes + the lip points' distance from rest -> blendshapes with corrected mouth values."""

    def __init__(self, channels, layers):
        self.channels = np.asarray(channels, int)
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]

    @classmethod
    def default(cls) -> "LipRefiner | None":
        """The one the app uses, if its file is here."""
        return cls.load(DEFAULT) if DEFAULT.is_file() else None

    @classmethod
    def load(cls, path: str | Path) -> "LipRefiner":
        with np.load(path) as z:
            n = int(z["n_layers"])
            return cls(z["channels"], [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)])

    def save(self, path: str | Path) -> None:
        d = {"channels": self.channels, "n_layers": len(self.layers)}
        for i, (w, b) in enumerate(self.layers):
            d |= {f"w{i}": w, f"b{i}": b}
        np.savez_compressed(path, **d)

    def __call__(self, blend: np.ndarray, off_rest: np.ndarray) -> np.ndarray:
        """blend (..., 52), off_rest (..., 21, 2) -> blend (..., 52)."""
        v = np.concatenate([blend, 8 * off_rest.reshape(*off_rest.shape[:-2], 42)], -1).astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            v = v @ w.T + b
            if i < len(self.layers) - 1:
                v = np.tanh(v)
        out = np.array(blend, np.float32)
        out[..., self.channels] = np.clip(out[..., self.channels] + v, 0, 1)
        return out
