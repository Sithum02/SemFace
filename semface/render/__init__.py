"""Receiver renderers. See docs/DESIGN.md (Renderer) and setup/renderer.md.

    from semface.render import get_renderer
    r = get_renderer("stub")              # or "gagavatar", "lam"
    avatar = r.build([reference_rgb])
    frame = r.render(avatar, code)        # RGB uint8 at r.size

Model renderers import their upstream repos lazily, so importing this package
needs only numpy.
"""
from __future__ import annotations

from typing import Any

from .base import Avatar, Renderer, RendererUnavailable, normalize_flame_params

RENDERERS = ("stub", "gagavatar", "lam")


def get_renderer(name: str, **kwargs: Any) -> Renderer:
    """Create a renderer by name; kwargs go to its constructor / config."""
    if name == "stub":
        from .stub import StubRenderer
        return StubRenderer(**kwargs)
    if name == "gagavatar":
        from .gagavatar import GAGAvatarRenderer
        return GAGAvatarRenderer(**kwargs)
    if name == "lam":
        from .lam import LAMRenderer
        return LAMRenderer(**kwargs)
    raise ValueError(f"unknown renderer {name!r}; choose from {RENDERERS}")


__all__ = ["Avatar", "Renderer", "RendererUnavailable", "RENDERERS", "get_renderer",
           "normalize_flame_params"]
