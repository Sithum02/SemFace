"""ARKit -> FLAME adapter and the pose helpers. Numpy only.

Run:  python -m tests.test_code_arkit_to_flame
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code import pose_utils as PU  # noqa: E402
from semface.code.arkit_to_flame import ArkitToFlame, fit_linear_map  # noqa: E402
from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.mediapipe_order import ALPHABETICAL_51, MEDIAPIPE_52  # noqa: E402


def test_euler_round_trip():
    rng = np.random.default_rng(0)
    ang = np.stack([rng.uniform(-170, 170, 500), rng.uniform(-85, 85, 500), rng.uniform(-170, 170, 500)], 1)
    R = PU.euler_to_matrix(ang[:, 0], ang[:, 1], ang[:, 2])
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-9)
    assert np.allclose(PU.matrix_to_euler(R), ang, atol=1e-6)


def test_euler_signs():
    # yaw > 0: the nose (+z) turns towards +x (image right = subject's left)
    nose = PU.euler_to_matrix(30, 0, 0) @ np.array([0, 0, 1.0])
    assert nose[0] > 0.4
    # pitch > 0: the nose goes down
    assert (PU.euler_to_matrix(0, 30, 0) @ np.array([0, 0, 1.0]))[1] < -0.4
    # roll > 0: +x (right of the image) goes up -> counter-clockwise
    assert (PU.euler_to_matrix(0, 0, 30) @ np.array([1.0, 0, 0]))[1] > 0.4


def test_axis_angle_round_trip():
    rng = np.random.default_rng(1)
    aa = rng.normal(0, 1, (300, 3))
    aa *= (np.minimum(np.linalg.norm(aa, axis=1), 3.1) / np.linalg.norm(aa, axis=1))[:, None]
    R = PU.axis_angle_to_matrix(aa)
    assert np.allclose(PU.matrix_to_axis_angle(R), aa, atol=1e-6)
    assert np.allclose(PU.matrix_to_axis_angle(np.eye(3)), 0)
    assert np.allclose(PU.euler_to_axis_angle(90, 0, 0), [0, np.pi / 2, 0], atol=1e-9)
    R = PU.euler_to_matrix(20, -10, 5)
    noisy = 1.3 * R + 1e-4
    assert np.allclose(PU.orthonormalize(noisy), R, atol=1e-3)
    # pytorch3d conversion = negate x and z of the axis-angle
    aa1 = PU.euler_to_axis_angle(20, -10, 5)
    aa2 = PU.matrix_to_axis_angle(PU.opengl_to_pytorch3d_rotation(R))
    assert np.allclose(aa2, aa1 * [-1, 1, -1], atol=1e-9)


def _blend(**kw) -> np.ndarray:
    b = np.zeros(52, np.float32)
    for k, v in kw.items():
        b[ARKIT_INDEX[k]] = v
    return b


def test_default_map():
    m = ArkitToFlame.default()
    out = m(_blend(jawOpen=1.0), [30, 0, 0, 0, 0, 0])
    assert out["expression"].shape == (100,) and not out["expression"].any()
    assert np.allclose(out["jaw_pose"], [0.35, 0, 0])
    assert np.allclose(out["global_pose"], [0, np.deg2rad(30), 0], atol=1e-6)
    assert not out["neck_pose"].any()
    assert np.allclose(out["head_rotmat"], PU.euler_to_matrix(30, 0, 0), atol=1e-6)
    # jaw sideways
    assert m(_blend(jawLeft=1.0))["jaw_pose"][1] > 0 and m(_blend(jawRight=1.0))["jaw_pose"][1] < 0
    # gaze to the subject's left: both eyes rotate +y
    e = m(_blend(eyeLookOutLeft=1.0, eyeLookInRight=1.0))["eye_pose"]
    assert e[1] > 0 and e[4] > 0
    e = m(_blend(eyeLookDownLeft=1.0, eyeLookDownRight=1.0))["eye_pose"]
    assert e[0] > 0 and e[3] > 0
    # head rotation routing
    n = ArkitToFlame.default(head_rotation="neck")(_blend(), [0, 10, 0, 0, 0, 0])
    assert n["neck_pose"][0] > 0 and not n["global_pose"].any()
    z = ArkitToFlame.default(head_rotation="none")(_blend(), [0, 10, 0, 0, 0, 0])
    assert not z["neck_pose"].any() and not z["global_pose"].any() and not np.allclose(z["head_rotmat"], np.eye(3))
    # batches
    b = m(np.zeros((7, 52)), np.zeros((7, 6)))
    assert b["expression"].shape == (7, 100) and b["eye_pose"].shape == (7, 6) and b["head_rotmat"].shape == (7, 3, 3)
    assert m(_blend())["expression"].shape == (100,)                 # pose may be omitted
    assert ArkitToFlame.default(50)(_blend())["expression"].shape == (50,)


def test_fit_recovers_a_linear_map():
    rng = np.random.default_rng(2)
    T, n_exp = 3000, 100
    X = rng.uniform(0, 1, (T, 52))
    W = rng.normal(0, 0.5, (52, n_exp + 9))
    b = rng.normal(0, 0.1, n_exp + 9)
    Y = X @ W + b + rng.normal(0, 1e-3, (T, n_exp + 9))
    targets = {"expression": Y[:, :n_exp], "jaw_pose": Y[:, n_exp:n_exp + 3], "eye_pose": Y[:, n_exp + 3:]}
    m = fit_linear_map(X, None, targets, ridge=1e-8)
    assert np.abs(m.W - W).max() < 1e-2 and np.abs(m.b - b).max() < 1e-2
    assert min(m.meta["r2"].values()) > 0.999
    out = m(X[:5])
    assert np.allclose(out["expression"], Y[:5, :n_exp], atol=1e-2)
    # mask: corrupt frames outside the mask must not matter
    Y2 = {k: v.copy() for k, v in targets.items()}
    Y2["expression"][:500] = 99.0
    mask = np.ones(T, bool)
    mask[:500] = False
    m2 = fit_linear_map(X, None, Y2, ridge=1e-8, mask=mask)
    assert np.abs(m2.W[:, :n_exp] - W[:, :n_exp]).max() < 1e-2


def test_fit_partial_targets_and_pose_features():
    rng = np.random.default_rng(3)
    T = 1000
    X = rng.uniform(0, 1, (T, 52))
    pose = np.concatenate([rng.uniform(-30, 30, (T, 3)), np.zeros((T, 3))], 1)
    exp = X[:, :50] * 2.0 + np.deg2rad(pose[:, :1]) * 0.5             # a pose leak into expression
    m = fit_linear_map(X, pose, {"expression": exp}, ridge=1e-8, use_pose=True)
    assert m.n_exp == 50 and m.use_pose and m.W.shape == (55, 59)
    d = ArkitToFlame.default(50)
    assert np.allclose(m.W[:52, 50:], d.W[:, 50:])                     # jaw/eyes kept from the default
    out = m(X[:3], pose[:3])
    assert np.allclose(out["expression"], exp[:3], atol=1e-3)


def test_save_load_and_resize():
    rng = np.random.default_rng(4)
    m = ArkitToFlame(rng.normal(size=(52, 109)), rng.normal(size=109), 100, head_rotation="neck",
                     meta={"source": "test"})
    with tempfile.TemporaryDirectory() as d:
        p = m.save(Path(d) / "map.npz")
        m2 = ArkitToFlame.load(p)
        assert np.allclose(m2.W, m.W) and np.allclose(m2.b, m.b) and m2.head_rotation == "neck"
        assert m2.meta["source"] == "test"
        m3 = ArkitToFlame.load(p, n_exp=50)
        assert m3.n_exp == 50 and np.allclose(m3.W[:, :50], m.W[:, :50]) and np.allclose(m3.W[:, 50:], m.W[:, 100:])
    m4 = m.with_n_exp(120)
    assert m4.W.shape == (52, 129) and not m4.W[:, 100:120].any()


def test_mp2flame_loader_reorders_rows():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rows = np.arange(52, dtype=np.float32)[:, None]               # row value = MediaPipe index
        np.save(d / "bs2exp.npy", np.repeat(rows, 100, 1))
        np.save(d / "bs2jaw.npy", np.repeat(rows, 3, 1))
        np.save(d / "bs2eye.npy", np.repeat(rows, 6, 1))
        m = ArkitToFlame.from_mp2flame(d)
        for name in ("jawOpen", "eyeBlinkLeft", "mouthSmileRight", "noseSneerLeft"):
            assert np.all(m.W[ARKIT_INDEX[name]] == MEDIAPIPE_52.index(name)), name
        assert not m.W[ARKIT_INDEX["tongueOut"]].any()
        np.save(d / "bs2jaw.npy", np.repeat(rows, 6, 1) * [0, 0, 0, 1, 1, 1])   # old 52x6 layout
        m = ArkitToFlame.from_mp2flame(d, n_exp=50)
        assert m.n_exp == 50 and m.W.shape == (52, 59)
        assert np.all(m.W[ARKIT_INDEX["jawOpen"], 50:53] == 25)
        assert ArkitToFlame.load(d).n_exp == 100


def test_emage_loader_reorders_rows():
    M = np.repeat(np.arange(51, dtype=np.float32)[:, None], 103, 1)    # row value = alphabetical index
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "mat_final.npy"
        np.save(p, M)
        m = ArkitToFlame.load(p)
    for name in ("browDownLeft", "jawOpen", "mouthClose", "noseSneerRight"):
        j = ALPHABETICAL_51.index(name)
        assert np.all(m.W[ARKIT_INDEX[name], :103] == j), name
    assert not m.W[ARKIT_INDEX["tongueOut"]].any()
    # eyes come from the default
    assert np.allclose(m.W[:, 103:], ArkitToFlame.default().W[:, 103:])


def _run(ns: dict) -> int:
    fails = 0
    for name, fn in list(ns.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                fails += 1
                traceback.print_exc()
                print(f"FAIL {name}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run(globals()) else 0)
