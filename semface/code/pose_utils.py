"""Head-pose conventions and rotation helpers shared by the tracker and the
ARKit -> FLAME adapter (numpy only).

Coordinate frame (same as MediaPipe's metric space, OpenGL and FLAME):
    x = to the right of the (un-mirrored) image = the subject's LEFT
    y = up
    z = out of the screen, towards the camera (a frontal face looks along +z)

SemanticCode.pose angles are degrees, with R = Ry(yaw) @ Rx(pitch) @ Rz(roll):
    yaw   > 0 : the nose turns towards image-right (the subject turns to their own left)
    pitch > 0 : the nose turns down (looking down)
    roll  > 0 : the head tilts counter-clockwise as seen in the un-mirrored image

R maps face (canonical/FLAME) coordinates into camera coordinates, so a
frontal, upright face has R = I and yaw = pitch = roll = 0.
"""
from __future__ import annotations

import numpy as np


def _rx(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def _ry(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rz(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def euler_to_matrix(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """Rotation matrix (..., 3, 3) from SemFace yaw/pitch/roll in degrees."""
    y, p, r = (np.deg2rad(np.asarray(v, np.float64)) for v in (yaw_deg, pitch_deg, roll_deg))
    return _ry(y) @ _rx(p) @ _rz(r)


def matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """(..., 3) yaw, pitch, roll in degrees from a rotation matrix (..., 3, 3).

    Inverse of euler_to_matrix for |pitch| < 90 degrees."""
    R = np.asarray(R, np.float64)
    pitch = np.arcsin(np.clip(-R[..., 1, 2], -1.0, 1.0))
    yaw = np.arctan2(R[..., 0, 2], R[..., 2, 2])
    roll = np.arctan2(R[..., 1, 0], R[..., 1, 1])
    return np.rad2deg(np.stack([yaw, pitch, roll], -1))


def orthonormalize(M: np.ndarray) -> np.ndarray:
    """Nearest proper rotation to a 3x3 matrix (removes scale and noise; SVD)."""
    U, _, Vt = np.linalg.svd(np.asarray(M, np.float64)[..., :3, :3])
    d = np.sign(np.linalg.det(U @ Vt))
    U = U.copy()
    U[..., :, 2] *= d[..., None]
    return U @ Vt


def matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector (..., 3) in radians from rotation matrices (..., 3, 3).

    Goes through a quaternion, so it is stable near 0 and near 180 degrees."""
    R = np.asarray(R, np.float64)
    shp = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    q = np.empty((R.shape[0], 4))                   # w, x, y, z
    tr = np.trace(R, axis1=1, axis2=2)
    for i in range(R.shape[0]):
        m = R[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)          # keep w >= 0 (angle <= pi)
    v = q[:, 1:]
    n = np.linalg.norm(v, axis=1)
    angle = 2.0 * np.arctan2(n, q[:, 0])
    scale = np.where(n > 1e-12, angle / np.maximum(n, 1e-12), 2.0)   # small-angle limit
    return (v * scale[:, None]).reshape(*shp, 3)


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from axis-angle vectors (..., 3) (Rodrigues)."""
    aa = np.asarray(aa, np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-12)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([np.stack([z, -kz, ky], -1), np.stack([kz, z, -kx], -1), np.stack([-ky, kx, z], -1)], -2)
    t = theta[..., None]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def euler_to_axis_angle(yaw_deg, pitch_deg, roll_deg) -> np.ndarray:
    """Axis-angle (..., 3) radians, e.g. for FLAME global/neck pose."""
    return matrix_to_axis_angle(euler_to_matrix(yaw_deg, pitch_deg, roll_deg))


# PyTorch3D cameras use +x left, +y up, +z into the screen. Converting a rotation
# from our (OpenGL/FLAME) frame is conjugation by F = diag(-1, 1, -1), which for
# an axis-angle vector just negates its x and z parts. GAGAvatar_track does the
# same thing (`emoca_base_rotation[:, [0, 2]] *= -1`).
_F = np.diag([-1.0, 1.0, -1.0])


def opengl_to_pytorch3d_rotation(R: np.ndarray) -> np.ndarray:
    """F @ R @ F, F = diag(-1, 1, -1)."""
    return _F @ np.asarray(R, np.float64) @ _F
