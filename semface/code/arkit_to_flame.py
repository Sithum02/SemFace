"""ARKit-52 blendshapes + SemFace head pose -> FLAME parameters, for renderers
driven by FLAME (GAGAvatar, LAM).

What exists publicly (checked 6 Dec 2026):

* PeizhiYan/mediapipe-blendshapes-to-flame (github; no licence file, README
  says research/education only). Linear maps fitted on real video: MediaPipe
  52 scores (MediaPipe order, `_neutral` first) -> FLAME **2020** 100
  expression (bs2exp.npy 52x100), jaw pose (bs2jaw.npy 52x3) and eye pose
  (bs2eye.npy 52x6). Targets came from flame-head-tracker v4.1 fits of the
  same frames. Load with ArkitToFlame.from_mp2flame(dir). This is the closest
  match to our sender (MediaPipe), so it is the recommended first map.
* EMAGE (CVPR'24) mat_final.npy (Google Drive folder
  1ukbifhHc85qWTzspEgvAxCXwn9mK4ifr): a 51x103 matrix, rows = ARKit
  channels without tongueOut in alphabetical order (as B2F uses it), columns =
  100 FLAME expression + 3 jaw axis-angle. Fitted geometrically from
  hand-made ARKit-style blendshapes built on the FLAME mesh (Blender/Faceit),
  for BEAT's iPhone ARKit data. No eye pose. Load with from_emage(path).
* LAM / LAM_Audio2Expression / OpenAvatarChat do NOT map ARKit to FLAME
  coefficients: LAM's flame_arkit.py replaces FLAME's expression basis with
  52 hand-made ARKit vertex blendshapes on the FLAME topology (the "ARKit"
  export for OpenAvatarChat), while jaw/neck/eyes stay FLAME joint rotations.
  LAM's own Python renderer is driven by FLAME 2023 (flame2023.pkl), 100 expr.

Expression size the renderers expect:
* GAGAvatar: FLAMEModel(n_shape=300, n_exp=100) built from FLAME_with_eye.pt;
  driving code = expcode[100], posecode[6] = (global 3 = 0, jaw 3),
  eyecode[6], and the head pose as a 3x4 camera transform_matrix (PyTorch3D
  axes). Its tracker (GAGAvatar_track) takes expcode/jaw from EMICA, i.e. the
  FLAME 2020 expression space (likely; not verified).
* LAM: FLAME 2023, 300 shape, 100 expr, + rotation/neck/jaw/eyes/translation.
* SMIRK teacher: 50 expression + 2 eyelid + 3 jaw (FLAME 2020).
A map fitted for one FLAME version is not valid for another (the expression
bases differ); truncating 100 -> 50 within one version is fine (PCA order).

The best map for a given renderer is one fitted on paired data from that
renderer's own tracker: run MediaPipe and GAGAvatar_track (or SMIRK, VHAP for
LAM) on the same frames, then fit_linear_map(...).

Output dict of ArkitToFlame(blend52, pose6):
    expression  (n_exp,)   FLAME expression coefficients
    jaw_pose    (3,)       axis-angle, radians
    eye_pose    (6,)       left eye (3) then right eye (3), axis-angle (smplx
                           FLAME joint order leye, reye; subject's left = +x)
    global_pose (3,)       head rotation, axis-angle (if head_rotation="global")
    neck_pose   (3,)       head rotation, axis-angle (if head_rotation="neck")
    head_rotmat (3, 3)     the head rotation as a matrix, always filled
Frames: x = subject's left (image right), y = up, z = towards the camera
(OpenGL/FLAME; see pose_utils.py). For PyTorch3D cameras (GAGAvatar) use
pose_utils.opengl_to_pytorch3d_rotation. Batched inputs (T, 52)/(T, 6) give
batched outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .channels import ARKIT_INDEX
from .mediapipe_order import ALPHABETICAL_51, MEDIAPIPE_52, rows_to_arkit
from .pose_utils import euler_to_matrix, matrix_to_axis_angle

N_EXP_DEFAULT = 100
N_EXTRA = 9                                   # jaw 3 + eyes 6
HEAD_ROTATION_MODES = ("global", "neck", "none")

# Hand-made default gains (radians at blend weight 1.0).
JAW_OPEN_RAD = 0.35                           # about 20 degrees, a wide-open mouth
JAW_SIDE_RAD = 0.10
GAZE_RAD = 0.40                               # about 23 degrees of eye rotation


class ArkitToFlame:
    """Linear map  y = curve(x) @ W + b,  x = blend52 (ARKit order) [+ yaw,
    pitch, roll in radians if use_pose],  y = [expression | jaw_pose | eye_pose].
    The head rotation is not learned: it is converted exactly from pose6.

    curve (optional): one monotone piecewise-linear input curve per channel,
    knots curve_x / curve_y (52, K) on 0..1, applied before W. It undoes the
    renderer's non-linear response, e.g. a jaw that barely moves for small
    openings and overshoots for large ones (tools/fit_map_curves.py). Without
    curves, or for identity rows, the map is exactly linear."""

    def __init__(self, W: np.ndarray, b: np.ndarray | None = None, n_exp: int = N_EXP_DEFAULT, *,
                 use_pose: bool = False, head_rotation: str = "global", meta: dict | None = None,
                 curve_x: np.ndarray | None = None, curve_y: np.ndarray | None = None):
        W = np.asarray(W, np.float32)
        n_in = 52 + (3 if use_pose else 0)
        if W.shape != (n_in, n_exp + N_EXTRA):
            raise ValueError(f"W must be {(n_in, n_exp + N_EXTRA)}, got {W.shape}")
        if head_rotation not in HEAD_ROTATION_MODES:
            raise ValueError(f"head_rotation must be one of {HEAD_ROTATION_MODES}")
        self.W = W
        self.b = np.zeros(n_exp + N_EXTRA, np.float32) if b is None else np.asarray(b, np.float32).reshape(-1)
        self.n_exp = int(n_exp)
        self.use_pose = bool(use_pose)
        self.head_rotation = head_rotation
        self.meta = dict(meta or {})
        self.curve_x = self.curve_y = None
        self._curved: np.ndarray = np.zeros(0, np.int64)
        if (curve_x is None) != (curve_y is None):
            raise ValueError("give both curve_x and curve_y, or neither")
        if curve_x is not None:
            self.set_curves(curve_x, curve_y)

    def set_curves(self, curve_x: np.ndarray, curve_y: np.ndarray) -> None:
        cx = np.asarray(curve_x, np.float32)
        cy = np.asarray(curve_y, np.float32)
        if cx.ndim != 2 or cx.shape[0] != 52 or cx.shape != cy.shape or cx.shape[1] < 2:
            raise ValueError(f"curve_x/curve_y must both be (52, K>=2), got {cx.shape} and {cy.shape}")
        if not (np.all(np.diff(cx, axis=1) > 0) and np.all(np.diff(cy, axis=1) >= 0)):
            raise ValueError("curves must be increasing (x strictly, y monotone)")
        if not np.all(np.isfinite(cx)) or not np.all(np.isfinite(cy)):
            raise ValueError("curves must be finite")
        self.curve_x, self.curve_y = cx, cy
        self._curved = np.flatnonzero(np.abs(cy - cx).max(axis=1) > 1e-6)

    def apply_curves(self, blend: np.ndarray) -> np.ndarray:
        """(..., 52) -> (..., 52): each curved channel through its curve.
        Past the last knot the curve continues with slope 1."""
        if not len(self._curved):
            return blend
        out = np.array(blend, np.float32, copy=True)
        for c in self._curved:
            x, kx, ky = out[..., c], self.curve_x[c], self.curve_y[c]
            y = np.interp(x, kx, ky)
            out[..., c] = np.where(x > kx[-1], ky[-1] + (x - kx[-1]), np.where(x < kx[0], ky[0] + (x - kx[0]), y))
        return out

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def default(cls, n_exp: int = N_EXP_DEFAULT, head_rotation: str = "global", *,
                jaw_open_rad: float = JAW_OPEN_RAD, jaw_side_rad: float = JAW_SIDE_RAD,
                gaze_rad: float = GAZE_RAD) -> "ArkitToFlame":
        """Crude hand-made map: jaw and eyes only, expression left at zero.
        Enough to see the head turn, the mouth open and the eyes move before a
        fitted map exists (no blinks or smiles)."""
        W = np.zeros((52, n_exp + N_EXTRA), np.float32)
        W[:, n_exp:] = default_extra_rows(jaw_open_rad, jaw_side_rad, gaze_rad)
        return cls(W, None, n_exp, head_rotation=head_rotation, meta={"source": "hand-made default"})

    @classmethod
    def from_mp2flame(cls, mappings_dir: str | Path, n_exp: int | None = None,
                      head_rotation: str = "global") -> "ArkitToFlame":
        """PeizhiYan/mediapipe-blendshapes-to-flame `mappings/` folder
        (bs2exp.npy, bs2jaw.npy, bs2eye.npy; MediaPipe order, FLAME 2020).
        The `_neutral` row is dropped (MediaPipe's _neutral score is ~0)."""
        d = Path(mappings_dir)
        exp = np.load(d / "bs2exp.npy")
        jaw = np.load(d / "bs2jaw.npy")
        eye = np.load(d / "bs2eye.npy") if (d / "bs2eye.npy").exists() else None
        if jaw.shape[1] == 6:                       # an older release stored [global 3 | jaw 3]
            jaw = jaw[:, 3:]
        exp_a = rows_to_arkit(exp, MEDIAPIPE_52)
        jaw_a = rows_to_arkit(jaw, MEDIAPIPE_52)
        eye_a = rows_to_arkit(eye, MEDIAPIPE_52) if eye is not None else default_extra_rows()[:, 3:]
        m = cls._assemble(exp_a, jaw_a, eye_a, n_exp, head_rotation)
        m.meta.update(source=f"mp2flame:{d}", flame_version="2020")
        return m

    @classmethod
    def from_emage(cls, mat_path: str | Path, n_exp: int | None = None,
                   head_rotation: str = "global") -> "ArkitToFlame":
        """EMAGE's mat_final.npy (51 x 103: 100 expression + 3 jaw; rows in
        alphabetical ARKit order without tongueOut). Eyes use the default."""
        M = np.load(mat_path)
        if M.shape[0] != 51 and M.shape[1] == 51:
            M = M.T
        if M.shape[0] != 51 or M.shape[1] < 103:
            raise ValueError(f"unexpected mat_final shape {M.shape}")
        rows = rows_to_arkit(M, ALPHABETICAL_51)
        m = cls._assemble(rows[:, :100], rows[:, 100:103], default_extra_rows()[:, 3:], n_exp, head_rotation)
        m.meta.update(source=f"emage:{mat_path}", flame_version="2020 (SMPL-X head; unverified)")
        return m

    @classmethod
    def _assemble(cls, exp: np.ndarray, jaw: np.ndarray, eye: np.ndarray, n_exp: int | None,
                  head_rotation: str) -> "ArkitToFlame":
        n_src = exp.shape[1]
        n_exp = n_src if n_exp is None else n_exp
        exp = _fit_width(exp, n_exp)
        W = np.concatenate([exp, jaw, eye], axis=1).astype(np.float32)
        return cls(W, None, n_exp, head_rotation=head_rotation, meta={"n_exp_source": n_src})

    @classmethod
    def load(cls, path: str | Path, **kw) -> "ArkitToFlame":
        """Our .npz (from save/fit_linear_map), an mp2flame mappings folder,
        or EMAGE's mat_final.npy."""
        p = Path(path)
        if p.is_dir():
            return cls.from_mp2flame(p, **kw)
        if p.suffix == ".npy":
            return cls.from_emage(p, **kw)
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
            curves = (z["curve_x"], z["curve_y"]) if "curve_x" in z.files else (None, None)
            m = cls(z["W"], z["b"], int(z["n_exp"]), use_pose=bool(z["use_pose"]),
                    head_rotation=str(z["head_rotation"]), meta=meta, curve_x=curves[0], curve_y=curves[1])
        n_exp = kw.get("n_exp")
        return m.with_n_exp(n_exp) if n_exp else m

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.curve_x is None else {"curve_x": self.curve_x, "curve_y": self.curve_y}
        np.savez(p, W=self.W, b=self.b, n_exp=np.int64(self.n_exp), use_pose=np.bool_(self.use_pose),
                 head_rotation=np.str_(self.head_rotation), meta=np.str_(json.dumps(self.meta)), **extra)
        return p

    def with_n_exp(self, n_exp: int) -> "ArkitToFlame":
        """Truncate or zero-pad the expression part (same FLAME version only)."""
        W = np.concatenate([_fit_width(self.W[:, :self.n_exp], n_exp), self.W[:, self.n_exp:]], axis=1)
        b = np.concatenate([_fit_width(self.b[None, :self.n_exp], n_exp)[0], self.b[self.n_exp:]])
        return ArkitToFlame(W, b, n_exp, use_pose=self.use_pose, head_rotation=self.head_rotation, meta=self.meta,
                            curve_x=self.curve_x, curve_y=self.curve_y)

    # ── apply ────────────────────────────────────────────────────────────────

    def features(self, blend: np.ndarray, pose: np.ndarray | None) -> np.ndarray:
        blend = np.asarray(blend, np.float32)
        if not self.use_pose:
            return blend
        ang = np.deg2rad(np.asarray(pose, np.float32)[..., :3])
        return np.concatenate([blend, ang], axis=-1)

    def __call__(self, blend52: np.ndarray, pose6: np.ndarray | None = None) -> dict[str, np.ndarray]:
        blend = np.asarray(blend52, np.float32)
        single = blend.ndim == 1
        blend = blend.reshape(-1, 52)
        pose = np.zeros((blend.shape[0], 6), np.float32) if pose6 is None else \
            np.asarray(pose6, np.float32).reshape(-1, 6)
        y = self.features(self.apply_curves(blend), pose) @ self.W + self.b
        R = euler_to_matrix(pose[:, 0], pose[:, 1], pose[:, 2]).astype(np.float32)
        aa = matrix_to_axis_angle(R).astype(np.float32)
        zero3 = np.zeros_like(aa)
        out = {
            "expression": y[:, :self.n_exp],
            "jaw_pose": y[:, self.n_exp:self.n_exp + 3],
            "eye_pose": y[:, self.n_exp + 3:self.n_exp + 9],
            "global_pose": aa if self.head_rotation == "global" else zero3,
            "neck_pose": aa if self.head_rotation == "neck" else zero3.copy(),
            "head_rotmat": R,
        }
        if single:
            out = {k: v[0] for k, v in out.items()}
        return out

    def __repr__(self) -> str:
        return (f"ArkitToFlame(n_exp={self.n_exp}, use_pose={self.use_pose}, "
                f"head_rotation={self.head_rotation!r}, source={self.meta.get('source')!r})")


def default_extra_rows(jaw_open_rad: float = JAW_OPEN_RAD, jaw_side_rad: float = JAW_SIDE_RAD,
                       gaze_rad: float = GAZE_RAD) -> np.ndarray:
    """(52, 9) hand-made rows for [jaw 3 | left eye 3 | right eye 3].

    Signs, in the FLAME frame (x = subject's left, y = up, z = forward):
      jawOpen   -> +x rotation (chin goes down)
      jawLeft   -> +y rotation (chin moves to the subject's left), jawRight -> -y
      look down -> +x eye rotation, look up -> -x
      gaze to the subject's left (+x) -> +y eye rotation:
        left eye: eyeLookOutLeft; right eye: eyeLookInRight
    """
    E = np.zeros((52, 9), np.float32)
    i = ARKIT_INDEX
    E[i["jawOpen"], 0] = jaw_open_rad
    E[i["jawLeft"], 1] = jaw_side_rad
    E[i["jawRight"], 1] = -jaw_side_rad
    for off, side, toward_left, toward_right in ((3, "Left", "eyeLookOutLeft", "eyeLookInLeft"),
                                                 (6, "Right", "eyeLookInRight", "eyeLookOutRight")):
        E[i[f"eyeLookDown{side}"], off + 0] = gaze_rad
        E[i[f"eyeLookUp{side}"], off + 0] = -gaze_rad
        E[i[toward_left], off + 1] = gaze_rad
        E[i[toward_right], off + 1] = -gaze_rad
    return E


def _fit_width(M: np.ndarray, n: int) -> np.ndarray:
    """Truncate or zero-pad the columns of M to n."""
    M = np.asarray(M, np.float32)
    if M.shape[1] >= n:
        return M[:, :n]
    return np.concatenate([M, np.zeros((M.shape[0], n - M.shape[1]), np.float32)], axis=1)


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Ridge regression with an unpenalised bias: returns W (d, k), b (k,)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    A = Xc.T @ Xc + lam * len(X) * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return W, ym - xm @ W


def _r2(Y: np.ndarray, P: np.ndarray) -> float:
    ss_res = float(((Y - P) ** 2).sum())
    ss_tot = float(((Y - Y.mean(0)) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def fit_linear_map(blend: np.ndarray, pose: np.ndarray | None, flame_targets: dict[str, np.ndarray],
                   ridge: float = 1e-3, *, use_pose: bool = False, mask: np.ndarray | None = None,
                   head_rotation: str = "global", base: ArkitToFlame | None = None) -> ArkitToFlame:
    """Fit ArkitToFlame from paired frames.

    blend (T, 52) ARKit-order codes and pose (T, 6) from our tracker;
    flame_targets: 'expression' (T, n_exp) required, 'jaw_pose' (T, 3) and
    'eye_pose' (T, 6) optional, from a FLAME tracker run on the same frames.
    Groups that are missing keep the rows of `base` (default: hand-made).
    `ridge` is per-frame (scaled by T). `mask` (T,) bool selects usable
    frames (e.g. face found by both trackers). meta['r2'] holds the fit R^2
    per group on the training frames.
    """
    blend = np.asarray(blend, np.float64).reshape(-1, 52)
    T = len(blend)
    pose = np.zeros((T, 6)) if pose is None else np.asarray(pose, np.float64).reshape(T, 6)
    sel = np.ones(T, bool) if mask is None else np.asarray(mask, bool)
    exp_t = np.asarray(flame_targets["expression"], np.float64).reshape(T, -1)
    n_exp = exp_t.shape[1]
    base = base or ArkitToFlame.default(n_exp)
    if base.n_exp != n_exp:
        base = base.with_n_exp(n_exp)
    X = blend if not use_pose else np.concatenate([blend, np.deg2rad(pose[:, :3])], axis=1)
    X = X[sel]
    n_in = X.shape[1]
    W = np.zeros((n_in, n_exp + N_EXTRA))
    b = np.zeros(n_exp + N_EXTRA)
    W[:52, n_exp:] = base.W[:52, base.n_exp:]       # defaults for jaw/eyes
    b[n_exp:] = base.b[base.n_exp:]
    groups = {"expression": slice(0, n_exp), "jaw_pose": slice(n_exp, n_exp + 3),
              "eye_pose": slice(n_exp + 3, n_exp + 9)}
    r2 = {}
    for name, sl in groups.items():
        if name not in flame_targets:
            continue
        Y = np.asarray(flame_targets[name], np.float64).reshape(T, -1)[sel]
        Wg, bg = _ridge(X, Y, ridge)
        W[:, sl], b[sl] = Wg, bg
        r2[name] = _r2(Y, X @ Wg + bg)
    meta = {"source": "fit_linear_map", "frames": int(sel.sum()), "ridge": ridge, "r2": r2}
    return ArkitToFlame(W, b, n_exp, use_pose=use_pose, head_rotation=head_rotation, meta=meta)


__all__ = ["ArkitToFlame", "fit_linear_map", "default_extra_rows", "N_EXP_DEFAULT"]
