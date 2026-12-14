"""A person's ARKit->FLAME map as bytes, to send once with their reference set (like the personal refiner).

A personal map (train/personal/real_face.py) is fitted on a video of one person, so the receiver must draw that
person through it, not through its own map: the sender ships it next to avatar.pt and refiner.pt, and the
receiver attaches it to that avatar (GAGAvatarRenderer.attach_mapping).

    b"SFMP" | version u8 | .npz (W, b, curves, n_exp, use_pose, head_rotation, meta as JSON bytes)

Read with allow_pickle=False, so a peer cannot ship code in it; sizes are checked. About 25 KB.
"""
from __future__ import annotations

import io
import json

import numpy as np

from .arkit_to_flame import ArkitToFlame

MAP_MAGIC = b"SFMP"
MAP_VERSION = 1
MAX_MAP_BYTES = 1_000_000


def is_map_item(data: bytes) -> bool:
    return bytes(data[:4]) == MAP_MAGIC


def to_bytes(m: ArkitToFlame) -> bytes:
    arrays = {"W": np.asarray(m.W, np.float32), "b": np.asarray(m.b, np.float32),
              "n_exp": np.int64(m.n_exp), "use_pose": np.bool_(m.use_pose),
              "head_rotation": np.frombuffer(m.head_rotation.encode(), np.uint8),
              "meta": np.frombuffer(json.dumps(m.meta, default=str).encode(), np.uint8)}
    if m.curve_x is not None:
        arrays["curve_x"], arrays["curve_y"] = np.asarray(m.curve_x, np.float32), np.asarray(m.curve_y, np.float32)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return MAP_MAGIC + bytes([MAP_VERSION]) + buf.getvalue()


def from_bytes(data: bytes) -> ArkitToFlame:
    """Bytes from to_bytes -> ArkitToFlame. ValueError on anything else."""
    data = bytes(data)
    if not is_map_item(data) or len(data) < 6:
        raise ValueError("not a SemFace map item")
    if data[4] != MAP_VERSION:
        raise ValueError(f"map item version {data[4]}, expected {MAP_VERSION}")
    if len(data) > MAX_MAP_BYTES:
        raise ValueError(f"map item too large ({len(data)} bytes)")
    try:
        z = np.load(io.BytesIO(data[5:]), allow_pickle=False)
        W, b = np.asarray(z["W"], np.float32), np.asarray(z["b"], np.float32)
        n_exp, use_pose = int(z["n_exp"]), bool(z["use_pose"])
        head = bytes(z["head_rotation"]).decode()
        meta = json.loads(bytes(z["meta"]).decode() or "{}")
        cx = np.asarray(z["curve_x"], np.float32) if "curve_x" in z.files else None
        cy = np.asarray(z["curve_y"], np.float32) if "curve_y" in z.files else None
    except Exception as exc:                        # BadZipFile, KeyError, OSError, ValueError, ...  # noqa: BLE001
        raise ValueError(f"bad map item: {exc}") from exc
    if not (np.isfinite(W).all() and np.isfinite(b).all()):
        raise ValueError("map item has non-finite weights")
    return ArkitToFlame(W, b, n_exp, use_pose=use_pose, head_rotation=head, meta=meta, curve_x=cx, curve_y=cy)


__all__ = ["MAP_MAGIC", "MAP_VERSION", "is_map_item", "to_bytes", "from_bytes"]
