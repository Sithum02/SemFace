"""Runs the GAGAvatar adapter against a tiny *fake* upstream package with the
same module paths and call signatures, so the glue code (lazy import, the
pytorch3d shim, build_from_tracked, render_flame, render) is tested without
the real repo, weights or CUDA extension. Needs torch + a CUDA GPU."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

FAKE = {
    "gagavatar/__init__.py": "",
    "gagavatar/models/__init__.py": "",
    "gagavatar/models/GAGAvatar/__init__.py": "",
    "gagavatar/models/GAGAvatar/models.py": """
        import torch, torch.nn as nn
        from pytorch3d.renderer.implicit.harmonic_embedding import HarmonicEmbedding
        class FacePerceptualLoss(nn.Module):
            def __init__(self, *a, **k):
                raise RuntimeError("perceptual loss must not be built at inference")
        class GAGAvatar(nn.Module):
            def __init__(self):
                super().__init__()
                self.harmo_encoder = HarmonicEmbedding(4)
                self.dino = torch.hub.load('fake/dino', 'vitb14', pretrained=True)
                self.percep_loss = FacePerceptualLoss()
                self.cam_params = {'focal_x': 12.0, 'focal_y': 12.0, 'size': [64, 64]}
                self.upsampler = nn.Conv2d(32, 3, 1)
            def forward_gaussians(self, batch):
                if not hasattr(self, '_gs_params'):
                    assert batch['f_image'].shape == (1, 3, 518, 518)
                    d = self.harmo_encoder(batch['f_planes']['plane_dirs'])
                    assert d.shape == (1, 27)
                    n = 5023 + 2 * batch['f_planes']['plane_points'].shape[1]
                    dev = batch['f_image'].device
                    self._gs_params = {'xyz': torch.zeros(1, n, 3, device=dev),
                                       'colors': torch.rand(1, n, 32, device=dev),
                                       'opacities': torch.rand(1, n, 1, device=dev),
                                       'scales': torch.rand(1, n, 3, device=dev),
                                       'rotations': torch.rand(1, n, 4, device=dev)}
                return self._gs_params
    """,
    "gagavatar/libs/__init__.py": "",
    "gagavatar/libs/flame_model/__init__.py": """
        import torch, torch.nn as nn
        from pytorch3d.renderer import MeshRenderer, PerspectiveCameras  # like renderer_utils
        FOREHEAD_VERTEX_INDICES = [1, 2, 3]
        class FLAMEModel(nn.Module):
            def __init__(self, n_shape, n_exp, scale=1.0, no_lmks=False, model_path=None):
                super().__init__()
                assert torch.load(model_path)['ok']
                self.register_buffer('basis', torch.randn(5023, 3, n_shape + n_exp + 6 + 6) * 0.01)
            def forward(self, shape_params, expression_params, pose_params, eye_pose_params):
                assert shape_params.shape == (1, 300) and expression_params.shape == (1, 100)
                assert pose_params.shape == (1, 6) and eye_pose_params.shape == (1, 6)
                assert torch.all(pose_params[:, :3] == 0)          # head rotation goes to the camera
                x = torch.cat([shape_params, expression_params, pose_params, eye_pose_params], -1)
                return torch.einsum('vck,bk->bvc', self.basis, x)
    """,
    "gagavatar/libs/utils_renderer.py": """
        import torch
        def render_gaussian(gs_params, cam_matrix, cam_params=None):
            assert cam_matrix.shape == (1, 3, 4)
            h, w = cam_params['size']
            s = gs_params['xyz'].mean() + gs_params['colors'].mean()
            return {'images': torch.ones(1, 32, h, w, device=cam_matrix.device) * s}
    """,
    "gagavatar/runtime.py": """
        import torch
        from pytorch3d.transforms import axis_angle_to_matrix
        def build_points_planes(plane_size, transforms):
            return {'plane_points': torch.zeros(10 * 10, 3), 'plane_dirs': torch.tensor([0., 0., 1.])}
        def transform_emoca_to_p3d(rot):
            m = axis_angle_to_matrix(rot)
            return torch.cat([m, torch.zeros(rot.shape[0], 3, 1, device=rot.device)], -1)
    """,
    "diff_gaussian_rasterization_32d/__init__.py": "",
}


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for rel, src in FAKE.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    (tmp_path / "assets").mkdir()
    torch.save({"model": {"upsampler.weight": torch.zeros(3, 32, 1, 1), "upsampler.bias": torch.ones(3) * 0.5,
                          "base_model.dino_model.w": torch.zeros(1)}}, tmp_path / "assets" / "GAGAvatar.pt")
    torch.save({"ok": True}, tmp_path / "assets" / "FLAME_with_eye.pt")
    monkeypatch.syspath_prepend(str(tmp_path))
    seen = {}

    def fake_hub_load(*a, **k):
        seen["pretrained"] = k.get("pretrained")
        return torch.nn.Identity()
    monkeypatch.setattr(torch.hub, "load", fake_hub_load)
    before = set(sys.modules)
    yield tmp_path, seen
    for k in set(sys.modules) - before:            # drop the fake + shim modules
        if k.startswith(("gagavatar", "pytorch3d", "diff_gaussian")):
            del sys.modules[k]
    if str(tmp_path) in sys.path:
        sys.path.remove(str(tmp_path))


def test_gagavatar_adapter_glue(fake_repo, tmp_path):
    repo, seen = fake_repo
    from semface.code.semantic_code import FLAG_NO_FACE, SemanticCode
    from semface.render import get_renderer
    from semface.render.synthetic import SyntheticDriver
    r = get_renderer("gagavatar", repo_dir=repo, fp16=True, track_cache=None)
    r.load()
    assert seen["pretrained"] is False                # DINO weights come from the checkpoint
    assert r.p3d_mode in ("shim", "real")
    tracked = {"image": np.random.rand(3, 512, 512).astype(np.float32),
               "shapecode": np.zeros(300, np.float32),
               "transform_matrix": np.concatenate([np.eye(3), [[0], [0], [9.3]]], 1).astype(np.float32)}
    av = r.build_from_tracked(tracked)
    assert av.reference.shape == (512, 512, 3) and av.meta["n_gaussians_total"] == 5023 + 200
    assert 5023 <= av.meta["n_gaussians"] <= 5023 + 200    # never-drawn ones pruned (prune_invisible)
    d = SyntheticDriver()
    out = r.render_flame(av, d.flame(3))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    out2 = r.render(av, d.code(4))                    # SemanticCode path (fallback or real mapping)
    assert out2.shape == (64, 64, 3)
    held = r.render(av, SemanticCode(0, np.zeros(6), np.zeros(52), flags=FLAG_NO_FACE))
    assert np.array_equal(held, out2)
    assert not hasattr(r.model, "_gs_params")         # cache lives in the avatar, not the model


def test_fp16_overflow_frames_are_redone_in_fp32():
    """The teacher refiner overflows fp16 on a few strong expressions: those
    samples (only those) must come back finite, recomputed in fp32."""
    from types import SimpleNamespace
    from semface.render.gagavatar import GAGAvatarRenderer

    def upsampler(x):                      # NaN for sample 1, but only under autocast
        y = x[:, :3] * 1.0
        if torch.is_autocast_enabled("cuda"):
            y = y.clone()
            y[x[:, 0, 0, 0] > 0.5] = float("nan")
        return y

    r = GAGAvatarRenderer(fp16=True)
    r._loaded, r.torch, r.student, r.model = True, torch, None, SimpleNamespace(upsampler=upsampler)
    raw = torch.zeros(3, 32, 8, 8, device="cuda")
    raw[1, 0] = 0.9
    out = r.refine(raw)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[1].float(), raw[1, :3])
    assert r.fp16_fallbacks == 1
    r.refine(torch.zeros(2, 32, 8, 8, device="cuda"))   # all finite: no fallback
    assert r.fp16_fallbacks == 1


def test_prune_invisible_drops_only_gaussians_that_cannot_be_drawn():
    torch = pytest.importorskip("torch")
    from semface.render.gagavatar import ALPHA_SKIP, prune_invisible
    n_flame, n = 4, 10
    op = torch.tensor([0.0, 0.001, 0.5, 0.0,                 # FLAME block: kept whatever the opacity
                       0.0, ALPHA_SKIP * 0.999, ALPHA_SKIP, 0.3, 0.001, 0.9]).reshape(1, n, 1)
    gs = {"xyz": torch.arange(n * 3, dtype=torch.float32).reshape(1, n, 3), "opacities": op,
          "colors": torch.randn(1, n, 32)}
    out = prune_invisible(gs, keep_first=n_flame)
    kept = [0, 1, 2, 3, 6, 7, 9]                             # order unchanged
    assert torch.equal(out["xyz"], gs["xyz"][:, kept]) and torch.equal(out["colors"], gs["colors"][:, kept])
    assert out["xyz"].is_contiguous()
    everything = {k: v[:, kept] for k, v in gs.items()}
    assert prune_invisible(everything, keep_first=n_flame) is everything   # nothing to drop: same dict
