"""A minimal stand-in for pytorch3d, for GAGAvatar's *render* path only.

GAGAvatar's renderer needs just two small pure-torch pieces of pytorch3d:
``HarmonicEmbedding`` (models.py) and ``axis_angle_to_matrix`` (runtime.py).
Its FLAME package also *imports* pytorch3d's mesh renderer (for a debug
visualiser we never call). Building pytorch3d on Windows is slow, so when it
is not installed we register this shim instead. The source-image tracker
(GAGAvatar_track) does need the real pytorch3d.

Environment: SEMFACE_P3D_SHIM=1 forces the shim, =0 forbids it.
"""
from __future__ import annotations

import logging
import os
import sys
import types
from typing import Optional

import torch

log = logging.getLogger(__name__)


class HarmonicEmbedding(torch.nn.Module):
    """Same maths and output layout as pytorch3d's HarmonicEmbedding:
    [sin(f_k * x_d) for d, k], [cos(f_k * x_d) for d, k], x."""

    def __init__(self, n_harmonic_functions: int = 6, omega_0: float = 1.0,
                 logspace: bool = True, append_input: bool = True) -> None:
        super().__init__()
        if logspace:
            freqs = 2.0 ** torch.arange(n_harmonic_functions, dtype=torch.float32)
        else:
            freqs = torch.linspace(1.0, 2.0 ** (n_harmonic_functions - 1),
                                   n_harmonic_functions, dtype=torch.float32)
        self.register_buffer("_frequencies", freqs * omega_0, persistent=False)
        self.register_buffer("_zero_half_pi", torch.tensor([0.0, 0.5 * torch.pi]), persistent=False)
        self.append_input = append_input

    def forward(self, x: torch.Tensor, diag_cov: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        embed = x[..., None] * self._frequencies                     # [..., dim, n]
        embed = embed[..., None, :, :] + self._zero_half_pi[..., None, None]  # [..., 2, dim, n]
        embed = embed.sin()                                          # sin and cos in one call
        if diag_cov is not None:
            x_var = diag_cov[..., None] * torch.pow(self._frequencies, 2)
            embed = embed * torch.exp(-0.5 * x_var)[..., None, :, :]
        embed = embed.reshape(*x.shape[:-1], -1)
        return torch.cat([embed, x], dim=-1) if self.append_input else embed


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula, batched over leading dims: (..., 3) -> (..., 3, 3)."""
    theta = axis_angle.norm(dim=-1, keepdim=True)[..., None]          # (..., 1, 1)
    k = axis_angle / theta[..., 0].clamp_min(1e-12)
    zero = torch.zeros_like(k[..., 0])
    kx = torch.stack([zero, -k[..., 2], k[..., 1],
                      k[..., 2], zero, -k[..., 0],
                      -k[..., 1], k[..., 0], zero], dim=-1).reshape(*k.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device).expand_as(kx)
    return eye + torch.sin(theta) * kx + (1 - torch.cos(theta)) * (kx @ kx)


def _missing(qualname: str) -> type:
    """A placeholder class that fails clearly if anything actually uses it."""
    def _fail(*_a, **_k):
        raise ImportError(
            f"pytorch3d.{qualname} is not available: SemFace is using its minimal "
            "pytorch3d shim. Install pytorch3d (setup/renderer.md) for the tracker "
            "and mesh visualiser.")
    return type(qualname.split(".")[-1], (), {"__init__": _fail, "__call__": _fail})


def _module(name: str, attrs: dict | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []                       # mark as a package
    mod.__dict__.update(attrs or {})
    short = name.split(".", 1)[1] if "." in name else name

    def __getattr__(attr: str):             # PEP 562: any other name -> placeholder
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _missing(f"{short}.{attr}")
    mod.__getattr__ = __getattr__  # type: ignore[attr-defined]
    return mod


def install() -> None:
    """Register the shim modules in sys.modules."""
    for key in [k for k in sys.modules if k == "pytorch3d" or k.startswith("pytorch3d.")]:
        del sys.modules[key]
    mods = {
        "pytorch3d": _module("pytorch3d", {"__version__": "0.0.0+semface-shim", "SEMFACE_SHIM": True}),
        "pytorch3d.transforms": _module("pytorch3d.transforms",
                                        {"axis_angle_to_matrix": axis_angle_to_matrix}),
        "pytorch3d.renderer": _module("pytorch3d.renderer"),
        "pytorch3d.renderer.cameras": _module("pytorch3d.renderer.cameras"),
        "pytorch3d.renderer.implicit": _module("pytorch3d.renderer.implicit",
                                               {"HarmonicEmbedding": HarmonicEmbedding}),
        "pytorch3d.renderer.implicit.harmonic_embedding": _module(
            "pytorch3d.renderer.implicit.harmonic_embedding", {"HarmonicEmbedding": HarmonicEmbedding}),
        "pytorch3d.io": _module("pytorch3d.io"),
        "pytorch3d.structures": _module("pytorch3d.structures"),
        "pytorch3d.ops": _module("pytorch3d.ops"),
    }
    for name, mod in mods.items():
        sys.modules[name] = mod
    # parents expose children as attributes, like a real package
    for name, mod in mods.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(mods[parent], child, mod)


def ensure_pytorch3d() -> str:
    """Use the real pytorch3d if it imports; otherwise install the shim.
    Returns 'real' or 'shim'."""
    flag = os.environ.get("SEMFACE_P3D_SHIM", "")
    if flag != "1":
        try:
            import pytorch3d.transforms  # noqa: F401
            import pytorch3d.renderer.implicit.harmonic_embedding  # noqa: F401
            if not getattr(sys.modules["pytorch3d"], "SEMFACE_SHIM", False):
                return "real"
            return "shim"
        except Exception as exc:
            if flag == "0":
                raise
            log.info("pytorch3d not usable (%s); installing the SemFace shim", exc)
    install()
    return "shim"
