"""Renderer helpers: FLAME-param normalising, rotations, the pytorch3d shim,
and the model adapters' behaviour when their repos are missing."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from semface.code.channels import ARKIT_INDEX
from semface.code.semantic_code import SemanticCode
from semface.render import RendererUnavailable, get_renderer
from semface.render.base import (axis_angle_to_matrix, code_to_flame, euler_deg_to_matrix,
                                 fallback_arkit_to_flame, head_rotation, matrix_to_axis_angle,
                                 matrix_to_euler_deg, normalize_flame_params,
                                 pose_to_global_axis_angle)


def test_normalize_flame_params_aliases_and_padding():
    p = normalize_flame_params({"exp": np.ones(50), "jaw": [0.2, 0, 0], "rotation": [0, 0.1, 0],
                                "eyes_pose": np.zeros(6), "eyelids": [1, 1]})
    assert p["expression"].shape == (100,) and p["expression"][49] == 1 and p["expression"][50] == 0
    assert p["jaw_pose"][0] == pytest.approx(0.2)
    assert p["global_pose"][1] == pytest.approx(0.1)
    assert p["neck_pose"].shape == (3,) and "translation" not in p
    assert all(v.dtype == np.float32 for v in p.values())


def test_rotation_round_trips():
    rng = np.random.default_rng(1)
    for _ in range(50):
        yaw, pitch, roll = rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(-30, 30)
        r = euler_deg_to_matrix(yaw, pitch, roll)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.allclose(matrix_to_euler_deg(r), (yaw, pitch, roll), atol=1e-6)
        aa = matrix_to_axis_angle(r)
        assert np.allclose(axis_angle_to_matrix(aa), r, atol=1e-5)
    assert np.allclose(matrix_to_axis_angle(np.eye(3)), 0)
    r180 = axis_angle_to_matrix([0, math.pi, 0])
    assert np.allclose(axis_angle_to_matrix(matrix_to_axis_angle(r180)), r180, atol=1e-5)


def test_rotations_match_scipy():
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    aa = np.array([0.3, -0.2, 0.5])
    assert np.allclose(axis_angle_to_matrix(aa), Rotation.from_rotvec(aa).as_matrix(), atol=1e-9)
    r = euler_deg_to_matrix(20, -10, 5)
    # Ry(yaw) Rx(pitch) Rz(roll) == intrinsic 'YXZ'
    assert np.allclose(r, Rotation.from_euler("YXZ", [20, -10, 5], degrees=True).as_matrix(), atol=1e-9)


def test_yaw_only_pose_is_a_y_rotation():
    aa = pose_to_global_axis_angle(np.array([25, 0, 0, 0, 0, 0], np.float32))
    assert aa[1] == pytest.approx(math.radians(25), abs=1e-5) and abs(aa[0]) < 1e-6


def test_head_rotation_combines_global_and_neck():
    p = normalize_flame_params({"global_pose": [0, 0.2, 0], "neck_pose": [0, 0.1, 0]})
    assert np.allclose(head_rotation(p), [0, 0.3, 0], atol=1e-6)


def test_fallback_mapping_and_code_to_flame():
    b = np.zeros(52, np.float32)
    b[ARKIT_INDEX["jawOpen"]] = 1.0
    b[ARKIT_INDEX["eyeLookUpLeft"]] = 1.0
    f = fallback_arkit_to_flame(b, np.array([10, 0, 0, 0, 0, 0], np.float32))
    assert f["jaw_pose"][0] > 0.3 and f["eye_pose"][0] < 0          # looking up: negative pitch
    code = SemanticCode(0, [10, 0, 0, 0, 0, 0], b)
    # a mapping that leaves out the head pose gets it filled in from code.pose
    p = code_to_flame(code, lambda blend, pose: {"expression": np.zeros(100), "jaw_pose": [0.1, 0, 0]})
    assert p["global_pose"][1] == pytest.approx(math.radians(10), abs=1e-5)


def test_p3d_shim_harmonic_embedding_and_rotation():
    torch = pytest.importorskip("torch")
    from semface.render._p3d_shim import HarmonicEmbedding, axis_angle_to_matrix as aa2m
    he = HarmonicEmbedding(4)
    x = torch.tensor([[0.1, -0.5, 2.0]])
    y = he(x)
    assert y.shape == (1, 4 * 2 * 3 + 3)                  # GAGAvatar's direnc_dim = 27
    f = 2.0 ** torch.arange(4)
    expect = torch.cat([torch.sin(x[0, :, None] * f).reshape(-1),
                        torch.cos(x[0, :, None] * f).reshape(-1), x[0]])
    assert torch.allclose(y[0], expect, atol=1e-6)
    aa = torch.tensor([[0.3, -0.2, 0.5], [0.0, 0.0, 0.0]])
    m = aa2m(aa)
    assert torch.allclose(m[0], torch.tensor(axis_angle_to_matrix(aa[0].numpy()), dtype=torch.float32), atol=1e-6)
    assert torch.allclose(m[1], torch.eye(3))
    try:                                                    # compare with the real thing if present
        from pytorch3d.renderer.implicit.harmonic_embedding import HarmonicEmbedding as Real
        if not getattr(__import__("pytorch3d"), "SEMFACE_SHIM", False):
            assert torch.allclose(Real(4)(x), y, atol=1e-6)
    except ImportError:
        pass


def test_p3d_shim_modules_import_like_pytorch3d():
    pytest.importorskip("torch")
    import importlib
    import sys
    from semface.render import _p3d_shim
    saved = {k: v for k, v in sys.modules.items() if k == "pytorch3d" or k.startswith("pytorch3d.")}
    try:
        _p3d_shim.install()
        from pytorch3d.renderer import MeshRenderer, PerspectiveCameras  # noqa: F401  (placeholders)
        from pytorch3d.renderer.implicit.harmonic_embedding import HarmonicEmbedding  # noqa: F401
        from pytorch3d.transforms import axis_angle_to_matrix  # noqa: F401
        from pytorch3d.io import load_obj
        with pytest.raises(ImportError):
            load_obj("x.obj")
        assert importlib.import_module("pytorch3d").SEMFACE_SHIM
    finally:
        for k in [k for k in sys.modules if k == "pytorch3d" or k.startswith("pytorch3d.")]:
            del sys.modules[k]
        sys.modules.update(saved)


@pytest.mark.parametrize("name", ["gagavatar", "lam"])
def test_model_adapters_fail_clearly_without_repo(name: str, tmp_path: Path):
    r = get_renderer(name, repo_dir=tmp_path / "missing")
    assert r.name == name
    with pytest.raises(RendererUnavailable, match="setup/renderer.md"):
        r.load()
