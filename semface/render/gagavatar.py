"""GAGAvatar (NeurIPS'24, github.com/xg-chu/GAGAvatar) as a SemFace renderer.

Pipeline (upstream code, imported lazily from ``third_party/GAGAvatar``):
  build:  reference RGB -> GAGAvatar_track (VGGHead crop to 512, StyleMatte
          matting to a black background, EMICA FLAME codes, 300 Adam steps of
          camera fitting) -> shape code (300) + camera (3x4) + 512 crop
          -> DINOv2 + Gaussian generators -> cached Gaussians (5023 FLAME-bound
          + 2 x 296^2 plane Gaussians, 32-channel features). Done once.
  render: FLAME(shape, expression 100, jaw 3, eye 6) -> 5023 vertices; head
          rotation goes into the camera (as upstream's runtime.py does);
          32-channel Gaussian splat at 512 (render_features) -> refiner
          (refine) -> RGB 512. The refiner is upstream's StyleUNet (48.7 M
          params, 78 ms on the RTX 2050), or with ``refiner_ckpt`` our
          distilled FastRefiner (semface/render/fast_refiner.py, train/refiner).

Output: RGB uint8 512x512, black background, no alpha channel.
Needs: diff_gaussian_rasterization_32d (CUDA extension; build it, see
setup/renderer.md). pytorch3d is only needed for the tracker; if it is missing
the render path uses semface/render/_p3d_shim.py.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import numpy as np

from semface.code.semantic_code import SemanticCode

from .base import (CACHE_DIR, THIRD_PARTY, Avatar, RendererUnavailable, add_to_sys_path,
                   as_rgb_uint8, code_to_flame, head_rotation, load_arkit_to_flame,
                   matrix_to_axis_angle, normalize_flame_params)
from .wardrobe import follow_map, still_layer

log = logging.getLogger(__name__)

N_FLAME_VERTS = 5023
FOCAL = 12.0                 # GAGAvatar's normalised focal length
PLANE_SIZE = 296             # plane Gaussians per side (runtime default)
FLAME_SCALE = 5.0
# still_body: where the neck bends, as fractions of the resting mesh height from
# its lowest point. Below the first the Gaussians stay, above the second they
# follow the head, in between they turn part of the way.
NECK_BLEND = (0.05, 0.30)
# Most the head turns (pitch, yaw, roll; radians) in a wide-framed outfit: its
# clothes do not move, and a neck stretched further than this looks like rubber.
# Small motions pass almost unchanged, larger ones ease up to the limit.
WIDE_TURN = np.array([0.35, 0.55, 0.28], np.float32)
NECK_TO_HEAD = 1.0          # from the neck pivot up to the middle of the head, in mesh units
# A wide-framed avatar (tracked "zoom" below 1, wardrobe.zoom_out) has too small
# a head for the refiner, which turns an open mouth to mush, and clothes that
# come out soft. So the head is splatted at WIDE_SIZE, where it has its usual
# size, the refiner is given that splat's top-centre 512x512, and the clothes,
# which do not move, are taken straight from the reference image.
WIDE_SIZE = 640


@dataclass
class GAGAvatarConfig:
    repo_dir: Path = THIRD_PARTY / "GAGAvatar"
    model_path: Optional[Path] = None          # default <repo>/assets/GAGAvatar.pt
    flame_path: Optional[Path] = None          # default <repo>/assets/FLAME_with_eye.pt
    device: str = "cuda"
    fp16: bool = False                         # StyleUNet refiner under fp16 autocast
    channels_last: bool = False                # refiner in channels_last memory format
    compile: bool = False                      # torch.compile the refiner (needs Triton)
    track_cache: Optional[Path] = CACHE_DIR / "gagavatar_track.pt"   # None = no cache
    matting: bool = True                       # matte the reference (upstream default)
    keep_tracker: bool = False                 # False frees the tracker's VRAM after build
    forehead_smoothing: float = 0.0            # upstream ARTalk runtime uses 0.98 (EMA)
    skip_perceptual_loss: bool = True          # don't build training-only VGG-Face/AlexNet
    arkit_map: Optional[Path] = None           # fitted ARKit->FLAME map (ArkitToFlame.load)
    # Distilled fast refiner (train/refiner -> weights/refiner/student.pt). None
    # keeps GAGAvatar's own StyleUNet. The student always runs in fp16: it was
    # sized for fp16 and the target is a TensorRT fp16 engine.
    refiner_ckpt: Optional[Path] = None
    # Replay the student refiner as a CUDA graph (removes per-kernel launch
    # overhead; the splat cannot be captured, its buffers vary per frame).
    refiner_cuda_graph: bool = False
    # Drop the avatar's Gaussians that can never reach a pixel (opacity below
    # the rasterizer's 1/255 alpha cut-off) once, at build time. Exact: the
    # image does not change. 50-59 % of GAGAvatar's ~180k Gaussians; the
    # splat goes from 15.8 to 11.5 ms on the RTX 2050 (8 Dec 2026).
    prune_invisible: bool = True
    # Keep the torso still and turn only the head. Upstream turns the camera, so
    # the shoulders swing with every head movement. On unless SEMFACE_STILL_BODY=0
    # (upstream's behaviour). It applies to every face this machine draws.
    still_body: bool = field(default_factory=lambda: os.environ.get("SEMFACE_STILL_BODY") != "0")
    extra: dict[str, Any] = field(default_factory=dict)


class GAGAvatarRenderer:
    name = "gagavatar"
    size = 512

    def __init__(self, config: Optional[GAGAvatarConfig] = None, **kwargs: Any) -> None:
        self.cfg = config or GAGAvatarConfig(**kwargs)
        self.cfg.repo_dir = Path(self.cfg.repo_dir)
        self._loaded = False
        self._tracker = None
        self._mapping = None
        self.student = None                    # FastRefiner when cfg.refiner_ckpt is set
        self._graph = None                     # (CUDAGraph, static input, static output)
        self._front = None                     # still_body's frontal camera rotation
        self.fp16_fallbacks = 0                # teacher frames redone in fp32 (fp16 overflow)
        self.p3d_mode = "?"

    # ── loading (lazy) ───────────────────────────────────────────────────────

    def load(self) -> None:
        """Import the upstream repo, build the network and load weights."""
        if self._loaded:
            return
        repo = self.cfg.repo_dir
        if not (repo / "gagavatar" / "models").is_dir():
            raise RendererUnavailable(
                f"GAGAvatar repo not found at {repo}. Clone it with submodules "
                "(setup/renderer.md, section 2).")
        model_path = Path(self.cfg.model_path or repo / "assets" / "GAGAvatar.pt")
        flame_path = Path(self.cfg.flame_path or repo / "assets" / "FLAME_with_eye.pt")
        for p in (model_path, flame_path):
            if not p.is_file():
                raise RendererUnavailable(f"missing {p}; download the GAGAvatar assets "
                                          "(setup/renderer.md, section 3).")
        try:
            import torch
        except ImportError as exc:
            raise RendererUnavailable("PyTorch is not installed") from exc
        try:
            import diff_gaussian_rasterization_32d  # noqa: F401
        except ImportError as exc:
            raise RendererUnavailable(
                "diff_gaussian_rasterization_32d is not built; build xg-chu/"
                "diff-gaussian-rasterization (setup/renderer.md, section 2)") from exc

        add_to_sys_path(repo)
        from ._p3d_shim import ensure_pytorch3d
        self.p3d_mode = ensure_pytorch3d()
        # importlib, not "import a.b.c as gm": upstream's models/__init__.py binds
        # the name GAGAvatar to the class, which shadows the GAGAvatar subpackage.
        import importlib
        gm = importlib.import_module("gagavatar.models.GAGAvatar.models")
        from gagavatar.libs.flame_model import FLAMEModel, FOREHEAD_VERTEX_INDICES
        from gagavatar.libs.utils_renderer import render_gaussian
        from gagavatar.runtime import build_points_planes, transform_emoca_to_p3d

        self.torch = torch
        self.device = torch.device(self.cfg.device if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise RendererUnavailable("GAGAvatar's Gaussian rasterizer needs a CUDA GPU")
        self._render_gaussian = render_gaussian
        self._build_points_planes = build_points_planes
        self._emoca_to_p3d = transform_emoca_to_p3d
        self._forehead = FOREHEAD_VERTEX_INDICES

        t0 = time.perf_counter()
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        state = {k: v for k, v in state.items() if "percep_loss" not in k}
        has_dino = any(k.startswith("base_model.dino_model.") for k in state)
        # The checkpoint holds the (frozen) DINOv2 weights, so skip torch.hub's
        # separate 330 MB weight download; torch.hub still fetches the code once.
        with _patched(gm, "FacePerceptualLoss", _NoLoss, self.cfg.skip_perceptual_loss), \
                _hub_without_weights(has_dino):
            model = gm.GAGAvatar()
        missing, _unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if "percep_loss" not in k]
        if missing:
            log.warning("GAGAvatar: %d weights missing from checkpoint, e.g. %s", len(missing), missing[:3])
        del ckpt, state
        model = model.to(self.device).eval()
        if self.cfg.channels_last:
            model.upsampler = model.upsampler.to(memory_format=torch.channels_last)
        if self.cfg.compile:
            model.upsampler = torch.compile(model.upsampler, mode="max-autotune")
        self.model = model
        self.flame = FLAMEModel(n_shape=300, n_exp=100, scale=FLAME_SCALE, no_lmks=True,
                                model_path=str(flame_path)).to(self.device)
        if self.cfg.refiner_ckpt is not None:
            from .fast_refiner import load_student
            ckpt = Path(self.cfg.refiner_ckpt)
            if not ckpt.is_file():
                raise RendererUnavailable(f"refiner checkpoint not found: {ckpt}")
            self.student = load_student(ckpt, device=self.device, half=True)
            log.info("GAGAvatar: using the distilled refiner %s", ckpt)
        self.load_s = time.perf_counter() - t0
        self._mapping, self.mapping_source = load_arkit_to_flame(self.cfg.arkit_map or _default_map())
        self._loaded = True
        log.info("GAGAvatar loaded in %.1f s (pytorch3d: %s)", self.load_s, self.p3d_mode)

    # ── build ────────────────────────────────────────────────────────────────

    def build(self, reference_frames: list[np.ndarray]) -> Avatar:
        """Stage 1 uses the first reference frame only (multi-frame enrolment
        is a stage-2 fine-tune)."""
        if not reference_frames:
            raise ValueError("no reference frames")
        self.load()
        t0 = time.perf_counter()
        rgb = as_rgb_uint8(reference_frames[0])
        tracked, track_s, cached = self.track(rgb)
        avatar = self.build_from_tracked(tracked)
        avatar.build_s = time.perf_counter() - t0
        avatar.meta.update(track_s=track_s, track_cached=cached, n_reference=len(reference_frames))
        return avatar

    def track(self, rgb: np.ndarray) -> tuple[dict, float, bool]:
        """Run GAGAvatar_track on one RGB image (cached by image hash).
        Returns (tracked dict, seconds, came_from_cache)."""
        key = track_cache_key(rgb)
        cache = self._read_cache()
        if key in cache:
            return cache[key], 0.0, True
        torch = self.torch
        t0 = time.perf_counter()
        if self._tracker is None:
            from ._win_patches import apply_all
            apply_all()
            try:
                from gagavatar.libs.GAGAvatar_track.engines import CoreEngine
            except Exception as exc:
                raise RendererUnavailable(
                    "GAGAvatar_track could not be imported (needs the git submodule, its "
                    "track_resources and the real pytorch3d; setup/renderer.md). You can "
                    f"also pass a pre-tracked dict to build_from_tracked(). Cause: {exc!r}") from exc
            self._tracker = CoreEngine(focal_length=FOCAL, device=str(self.device))
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().to(self.device)  # 0..255
        result = self._tracker.track_image([image], ["ref"], if_matting=self.cfg.matting)
        if not result:
            raise ValueError("GAGAvatar_track found no face in the reference frame")
        tracked = {k: np.asarray(v) for k, v in result["ref"].items() if k != "vis_image"}
        if not self.cfg.keep_tracker:
            self._tracker = None
            torch.cuda.empty_cache()
        cache[key] = tracked
        self._write_cache(cache)
        return tracked, time.perf_counter() - t0, False

    def build_from_tracked(self, tracked: Mapping[str, Any]) -> Avatar:
        """Build from a GAGAvatar_track result: needs 'image' (3x512x512 in
        0..1), 'shapecode' (300) and 'transform_matrix' (3x4). Lets tracking
        run elsewhere (e.g. on the server) and be sent in the lobby."""
        self.load()
        torch = self.torch
        F = torch.nn.functional
        t0 = time.perf_counter()
        image = torch.as_tensor(np.asarray(tracked["image"]), dtype=torch.float32)
        if image.shape[0] != 3:                      # accept HxWx3 too
            image = image.permute(2, 0, 1)
        if image.max() > 1.5:
            image = image / 255.0
        transform = torch.as_tensor(np.asarray(tracked["transform_matrix"]), dtype=torch.float32)
        shape = torch.as_tensor(np.asarray(tracked["shapecode"]), dtype=torch.float32).reshape(1, 300)
        planes = self._build_points_planes(PLANE_SIZE, transform)
        batch = {
            "f_image": F.interpolate(image[None], size=(518, 518), mode="bilinear",
                                     align_corners=False, antialias=True).to(self.device),
            "f_planes": {"plane_points": planes["plane_points"][None].to(self.device),
                         "plane_dirs": planes["plane_dirs"][None].to(self.device)},
            "t_points": torch.zeros(1, N_FLAME_VERTS, 3, device=self.device),
        }
        model = self.model
        if hasattr(model, "_gs_params"):
            del model._gs_params
        with torch.no_grad():
            model.forward_gaussians(batch)           # fills model._gs_params
        gs = model._gs_params
        del model._gs_params                         # keep per-avatar, not on the model
        ref = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        gs = {k: v[:1].contiguous() for k, v in gs.items()}
        n_total = int(gs["xyz"].shape[1])
        if self.cfg.prune_invisible:
            gs = prune_invisible(gs)
        state = {
            "gs": gs,
            "shape": shape.to(self.device),
            "base_transform": transform[None].to(self.device),
            "upper": None, "last": None,
            "ref": ref,                     # still_body reads head and clothes off it
            "zoom": float(tracked.get("zoom", 1.0)),
        }
        n_gs = int(gs["xyz"].shape[1])
        return Avatar(self.name, self.size, ref, state, time.perf_counter() - t0,
                      meta={"n_gaussians": n_gs, "n_gaussians_total": n_total, "pytorch3d": self.p3d_mode})

    # ── render ───────────────────────────────────────────────────────────────

    def render(self, avatar: Avatar, code: SemanticCode) -> np.ndarray:
        if code.no_face and avatar.state.get("last") is not None:
            return avatar.state["last"]
        self.load()
        return self.render_flame(avatar, code_to_flame(code, avatar.state.get("mapping") or self._mapping))

    def attach_mapping(self, avatar: Avatar, mapping) -> None:
        """Drive this avatar through its own ARKit->FLAME map (a person's map fitted on a video of them,
        train/personal/real_face.py): an ArkitToFlame, a .npz path, or semface.code.map_wire bytes.
        None goes back to the renderer's map."""
        if mapping is not None and not callable(mapping):
            from semface.code.arkit_to_flame import ArkitToFlame
            if isinstance(mapping, (bytes, bytearray, memoryview)):
                from semface.code.map_wire import from_bytes
                mapping = from_bytes(bytes(mapping))
            else:
                mapping = ArkitToFlame.load(mapping)
        avatar.state["mapping"] = mapping
        avatar.meta["personal_map"] = mapping is not None

    def render_flame(self, avatar: Avatar, flame_params: Mapping[str, Any]) -> np.ndarray:
        img = self.render_flame_tensor(avatar, flame_params)
        out = img.permute(1, 2, 0).mul(255).round().to(self.torch.uint8).cpu().numpy()
        avatar.state["last"] = out
        return out

    def render_flame_tensor(self, avatar: Avatar, flame_params: Mapping[str, Any]):
        """-> float tensor 3x512x512 in 0..1 on the GPU (no host copy)."""
        base = avatar.state.get("base_transform")
        if base is not None and self.cfg.still_body and avatar.state.get("zoom", 1.0) < 1.0:
            img = self._render_wide(avatar, flame_params)
        else:
            raw = self.render_features(avatar, flame_params)
            img = self.refine(raw, avatar.state.get("student")).float().clamp(0, 1)[0]
        bg = avatar.state.get("background")
        return img if bg is None else self._composite(avatar, img, bg)

    def _render_wide(self, avatar: Avatar, flame_params: Mapping[str, Any]):
        """-> 3x512x512 for a wide-framed avatar: the head and neck refined live,
        laid over the clothes of the reference image (see WIDE_SIZE)."""
        torch = self.torch
        F = torch.nn.functional
        st = avatar.state
        side = round(self.size * self.size / WIDE_SIZE)          # the region's size in the output
        raw = self.render_features(avatar, flame_params, size=WIDE_SIZE)
        # the region, centred on the head, in steps that are whole pixels in both sizes
        spare = WIDE_SIZE - self.size
        middle = (st.get("head_x", 0.0) + 1) * WIDE_SIZE / 2
        x0 = min(max(round((middle - self.size / 2) / 5) * 5, 0), spare)
        left = x0 * self.size // WIDE_SIZE
        raw = raw[..., :self.size, x0:x0 + self.size]
        head = self.refine(raw.contiguous(), st.get("student")).float().clamp(0, 1)
        head = F.interpolate(head, size=(side, side), mode="bilinear", align_corners=False, antialias=True)[0]
        if "still" not in st:                   # once per avatar: the clothes, over black
            matte = still_layer(st["ref"])
            if matte is None:                   # no segmentation model
                st["still"] = None
            else:
                matte = torch.from_numpy(matte).to(head.device)
                ref = torch.from_numpy(st["ref"].copy()).to(head.device).permute(2, 0, 1).float() / 255
                st["still"] = (ref * matte, matte)
        cover = self._head_cover(st)[:side, left:left + side]
        ramp = torch.arange(side, device=head.device, dtype=torch.float32)
        cover = cover * (torch.minimum(ramp, side - 1 - ramp) / 8).clamp(0, 1)
        cover = cover * ((side - 1 - ramp) / 12).clamp(0, 1)[:, None]      # no edge at the collar
        if st["still"] is None:
            img = head.new_zeros(3, self.size, self.size)
            img[:, :side, left:left + side] = head * (cover > 0)
            return img
        layer, matte = st["still"]
        img = layer.clone()
        region = img[:, :side, left:left + side]
        img[:, :side, left:left + side] = region + (head - region) * cover
        # for the background: where the picture is opaque without the splat's help
        full = torch.zeros_like(matte)
        full[:side, left:left + side] = cover
        st["_opaque"] = (matte, full)
        return img

    def _head_cover(self, st: dict):
        """-> 512x512 in 0..1: the pixels the moving Gaussians of the last splat
        cover, with a soft margin."""
        torch = self.torch
        F = torch.nn.functional
        gs = dict(st["_last_gs"])
        colors = torch.zeros_like(gs["colors"])
        colors[..., :3] = st["neck"][0]                 # each one's share of the head's motion
        gs["colors"] = colors
        cam_params = dict(self.model.cam_params, size=[self.MATTE_SIZE, self.MATTE_SIZE])
        with torch.no_grad():
            cover = self._render_gaussian(gs_params=gs, cam_matrix=st["_last_cam"],
                                          cam_params=cam_params)["images"][:, :1].float()
            cover = (cover * 2).clamp(0, 1)
            cover = F.max_pool2d(cover, 3, stride=1, padding=1)
            cover = F.avg_pool2d(cover, 3, stride=1, padding=1, count_include_pad=False)
            return F.interpolate(cover, size=(self.size, self.size), mode="bilinear", align_corners=False)[0, 0]

    # ── backgrounds ──────────────────────────────────────────────────────────

    def set_background(self, avatar: Avatar, rgb: Optional[np.ndarray]) -> None:
        """Draw this avatar over `rgb` (HxWx3 uint8, any size; centre-cropped)
        instead of black, or on black again with None."""
        if rgb is None:
            avatar.state.pop("background", None)
            return
        self.load()
        from .base import as_rgb_uint8, center_square, resize_rgb
        img = resize_rgb(center_square(as_rgb_uint8(rgb)), self.size)
        avatar.state["background"] = (self.torch.from_numpy(np.array(img, np.uint8)).permute(2, 0, 1)
                                      .float().div(255).to(self.device))

    MATTE_SIZE = 256                       # the coverage pass's resolution (512: 2x the cost, same look)

    def _composite(self, avatar: Avatar, img, bg):
        """The refined head (drawn over black, i.e. premultiplied) over `bg`.

        The matte is the splat's coverage: the same Gaussians rasterised once
        more with every colour channel set to 1, which gives each pixel's
        accumulated opacity. A colour key cannot tell dark hair from the black
        background; coverage can. Rasterised at half size (4-5 ms instead of
        8-12 ms on the RTX 2050, no visible difference once upsampled). Faint
        low-opacity Gaussians the refiner leaves black (a bar along the top of
        some avatars) are gated out by the refined image's own brightness.
        Checked on public faces (dark and light hair): no dark rim on white."""
        torch = self.torch
        F = torch.nn.functional
        st = avatar.state
        gs = dict(st["_last_gs"])
        ones = st.get("ones_buf")
        if ones is None or ones.shape != gs["colors"].shape:
            ones = st["ones_buf"] = torch.ones_like(gs["colors"])
        gs["colors"] = ones
        cam_params = dict(self.model.cam_params)
        cam_params["size"] = [self.MATTE_SIZE, self.MATTE_SIZE]
        with torch.no_grad():
            cov = self._render_gaussian(gs_params=gs, cam_matrix=st["_last_cam"],
                                        cam_params=cam_params)["images"][:, :1].float().clamp(0, 1)
            cov = F.interpolate(cov, size=img.shape[-2:], mode="bilinear", align_corners=False)[0]
            a = cov * (img.amax(0, keepdim=True) / 0.02).clamp(0, 1)
            if st.get("zoom", 1.0) < 1.0 and "_opaque" in st:       # clothes have their own matte
                still, head = st["_opaque"]
                a = head * a + (1 - head) * still
            return (img + (1 - a) * bg).clamp(0, 1)

    def render_features(self, avatar: Avatar, flame_params: Mapping[str, Any], size: Optional[int] = None):
        """FLAME + Gaussian splat -> the refiner's input: float32
        (1, 32, 512, 512) on the GPU. Channels 0-2 are a coarse RGB in 0..1
        (black background), 3-31 learned features. Also the student's input
        when distilling (train/refiner)."""
        self.load()
        torch = self.torch
        dev = self.device
        p = normalize_flame_params(flame_params)
        st = avatar.state
        with torch.no_grad():
            exp = torch.from_numpy(p["expression"])[None].to(dev)
            jaw = torch.from_numpy(p["jaw_pose"])[None].to(dev)
            eye = torch.from_numpy(p["eye_pose"])[None].to(dev)
            # The head rotation goes into the camera. Its 3x3 is built on the CPU:
            # on the GPU, axis-angle -> matrix -> inverse of one 3x3 was ~20 tiny
            # kernels and cost ~5 ms a frame on the RTX 2050 (sinc 3.4 ms,
            # inverse 1.4 ms; profiled 8 Dec 2026). Only the 3x4 is copied over.
            turn = np.ascontiguousarray(head_rotation(p), np.float32)
            if st.get("zoom", 1.0) < 1.0:
                turn = WIDE_TURN * np.tanh(turn / WIDE_TURN)
            rot = torch.from_numpy(turn)[None]
            cam = st["base_transform"].clone()
            cam[:, :3, :3] = self._emoca_to_p3d(rot)[:, :3, :3].to(dev)
            # global rotation stays 0 in FLAME; it goes into the camera instead
            pose = torch.cat([torch.zeros_like(jaw), jaw], dim=-1)
            pts = self.flame(shape_params=st["shape"], pose_params=pose,
                             expression_params=exp, eye_pose_params=eye).float()
            a = self.cfg.forehead_smoothing
            if a > 0:
                fh = pts[:, self._forehead]
                st["upper"] = fh if st["upper"] is None else a * st["upper"] + (1 - a) * fh
                pts[:, self._forehead] = st["upper"]
            gs = dict(st["gs"])
            # One xyz buffer per avatar, overwritten in place each frame, instead
            # of cloning all ~180k positions; the plane Gaussians never move.
            # Safe because the rasterizer reads it on the same stream.
            xyz = st.get("xyz_buf")
            if xyz is None:
                xyz = st["xyz_buf"] = gs["xyz"].clone()
            xyz[:, :N_FLAME_VERTS] = pts
            gs["xyz"] = xyz
            if self.cfg.still_body:
                gs, cam = self._turn_head_only(st, gs, rot)
            st["_last_gs"], st["_last_cam"] = gs, cam      # the background's coverage pass reuses them
            cam_params = self.model.cam_params if size is None else dict(self.model.cam_params, size=[size, size])
            return self._render_gaussian(gs_params=gs, cam_matrix=cam, cam_params=cam_params)["images"]

    def _turn_head_only(self, st: dict, gs: dict, rot):
        """-> (gs, cam) with the camera frontal and the head rotation `rot`
        (CPU, 1x3 axis-angle) applied to the head's Gaussians about the neck,
        so the torso stays where it is. At rest the result equals upstream's."""
        torch = self.torch
        if self._front is None:                # the frontal camera never changes
            self._front = self._emoca_to_p3d(torch.zeros_like(rot))[0, :3, :3].numpy()
        front = self._front
        turned = self._emoca_to_p3d(rot)[0, :3, :3].numpy()
        # the camera uses row vectors, so the head's own rotation is front @ turned^T
        aa = matrix_to_axis_angle(front @ turned.T)
        angle = float(np.linalg.norm(aa))
        if "neck" not in st:                   # once per avatar
            st["neck"] = self._neck_weights(st, gs["xyz"][0])
        weight, pivot, length, cam = st["neck"]
        if angle < 1e-6:
            st.pop("head_x", None)
            return gs, cam
        # Linear blend between staying put and the full turn. The matrices are
        # built on the CPU and copied once, to keep the GPU operations few.
        step = turned @ front.T - np.eye(3)                 # (R - I), for row vectors
        if st.get("zoom", 1.0) < 1.0:       # _render_wide follows the head sideways
            st["head_x"] = self._head_x(st, pivot, step)
        w = np.cos(angle / 2)
        x, y, z = aa / angle * np.sin(angle / 2)
        m = np.zeros((8, 4), np.float32)
        m[:3, :3], m[3, :3] = step, -pivot @ step
        m[4:] = [[w, x, y, z], [-x, w, z, -y], [-y, -z, w, x], [-z, y, -x, w]]   # q * r, for row vectors
        m = torch.from_numpy(m).to(self.device)
        xyz = torch.addcmul(gs["xyz"][0], torch.addmm(m[3:4, :3], gs["xyz"][0], m[:3, :3]), weight)
        rotations = gs["rotations"][0]                      # each Gaussian's orientation turns too
        rotations = torch.lerp(rotations, rotations @ m[4:], weight)
        # the blend shortens the quaternions; give each its own length back (not
        # all are 1, and the rasterizer uses them as they are)
        rotations = torch.nn.functional.normalize(rotations, dim=-1) * length
        return dict(gs, xyz=xyz[None], rotations=rotations[None]), cam

    def _head_x(self, st: dict, pivot, step) -> float:
        """Where the middle of the turned head lands across the image, -1..1."""
        if "camera" not in st:
            st["camera"] = st["base_transform"][0].cpu().numpy()
        camera = st["camera"]
        head = pivot + np.array([0.0, NECK_TO_HEAD, 0.0])
        view = (head + (head - pivot) @ step) @ camera[:, :3] + camera[:, 3]
        return float(-FOCAL * view[0] / view[2])

    def _neck_weights(self, st: dict, xyz):
        """Per avatar, for _turn_head_only: each Gaussian's share of the head
        rotation (N, 1), the neck pivot (numpy), each quaternion's length (N, 1)
        and the frontal camera."""
        torch = self.torch
        zero = torch.zeros(1, 100, device=self.device)
        rest = self.flame(shape_params=st["shape"], pose_params=torch.zeros(1, 6, device=self.device),
                          expression_params=zero, eye_pose_params=zero[:, :6]).float()[0]
        low, high = rest[:, 1].min(), rest[:, 1].max()
        y0, y1 = (low + f * (high - low) for f in NECK_BLEND)
        pos = xyz.clone()
        pos[:N_FLAME_VERTS] = rest
        follow = follow_map(st["ref"])
        if follow is None:                  # no segmentation model: by height only
            t = ((pos[:, 1] - y0) / (y1 - y0)).clamp(0, 1)
            weight = t * t * (3 - 2 * t)
        else:                               # by where the Gaussian is in the reference image
            weight = self._sample_image(follow, pos, st["base_transform"][0])
        cam = st["base_transform"].clone()
        cam[:, :3, :3] = torch.from_numpy(self._front).to(self.device)
        return (weight[:, None], rest[rest[:, 1] < y1].mean(0).cpu().numpy(),
                st["gs"]["rotations"][0].norm(dim=-1, keepdim=True), cam)

    def _sample_image(self, image: np.ndarray, xyz, transform):
        """`image` (HxW float32, in the reference's frame) at the pixel each
        point of `xyz` (N, 3) projects to through the reference camera."""
        torch = self.torch
        view = xyz @ transform[:, :3] + transform[:, 3]     # as render_gaussian's camera
        grid = -FOCAL * view[:, :2] / view[:, 2:]           # -1..1 across the image
        image = torch.from_numpy(image).to(xyz.device)[None, None]
        return torch.nn.functional.grid_sample(image, grid[None, None].to(image.dtype), padding_mode="border",
                                               align_corners=False)[0, 0, 0]

    def attach_student(self, avatar: Avatar, student) -> None:
        """Render this avatar with its own refiner: a personal student
        fine-tuned on this face (train/refiner/personalize.py), as a
        FastRefiner, an inference checkpoint path, or fast_refiner.to_bytes()
        bytes (what a peer sends). None detaches it."""
        self.load()
        if student is not None and not isinstance(student, self.torch.nn.Module):
            from . import fast_refiner as FR
            if isinstance(student, (bytes, bytearray, memoryview)):
                student = FR.from_bytes(bytes(student), device=self.device, half=True)
            else:
                student = FR.load_student(student, device=self.device, half=True)
        elif student is not None:
            student = student.to(self.device).half().eval()
        avatar.state["student"] = student
        avatar.meta["personal_refiner"] = student is not None

    def refine(self, raw, student=None):
        """Feature image (B, 32, 512, 512) -> RGB (B, 3, 512, 512), about 0..1
        (not clamped). `student` (an avatar's personal refiner) when given,
        else the distilled student when one is loaded, else GAGAvatar's
        StyleUNet (fp16 autocast if cfg.fp16)."""
        self.load()
        torch = self.torch
        with torch.no_grad():
            if student is not None:
                return student(raw.half())
            if self.student is not None:
                if self.cfg.refiner_cuda_graph and raw.shape[0] == 1:
                    return self._refine_graph(raw)
                return self.student(raw.half())
            if self.cfg.channels_last:
                raw = raw.contiguous(memory_format=torch.channels_last)
            if not self.cfg.fp16:
                return self.model.upsampler(raw)
            with torch.autocast("cuda", dtype=torch.float16):
                out = self.model.upsampler(raw)
            # The StyleUNet overflows fp16 on ~2-3 % of strong expressions (NaN/inf
            # frames; found while distilling, 7 Dec). Redo only those samples in fp32.
            ok = torch.isfinite(out).flatten(1).all(1)
            if bool(ok.all()):
                return out
            bad = (~ok).nonzero().flatten()
            out = out.float()
            out[bad] = self.model.upsampler(raw[bad])
            self.fp16_fallbacks += int(bad.numel())
            return out

    def _refine_graph(self, raw):
        """The student replayed as a CUDA graph on a static input buffer.
        Captured on first use; the output buffer is reused, so copy it out
        before the next call (render_flame does, via .float())."""
        torch = self.torch
        if self._graph is None:
            static_in = raw.half().clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):          # warm up cuDNN outside the capture
                for _ in range(3):
                    self.student(static_in)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self.student(static_in)
            self._graph = (graph, static_in, static_out)
        graph, static_in, static_out = self._graph
        static_in.copy_(raw)
        graph.replay()
        return static_out

    # ── tracking cache ───────────────────────────────────────────────────────

    def _read_cache(self) -> dict:
        path = self.cfg.track_cache
        if path is None or not Path(path).is_file():
            return {}
        try:
            return self.torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            log.warning("ignoring unreadable track cache %s (%s)", path, exc)
            return {}

    def _write_cache(self, cache: dict) -> None:
        path = self.cfg.track_cache
        if path is None:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.torch.save(cache, path)


# ── helpers ──────────────────────────────────────────────────────────────────

# diff-gaussian-rasterization-32d, forward.cu: alpha = min(0.99, opacity * exp(power))
# with power <= 0, and a Gaussian is skipped wherever alpha < 1/255. So one
# whose opacity is below 1/255 never adds to any pixel, from any view.
ALPHA_SKIP = 1.0 / 255.0


def prune_invisible(gs: dict, keep_first: int = N_FLAME_VERTS) -> dict:
    """The avatar's Gaussians without the ones that can never be drawn
    (opacity < ALPHA_SKIP). The first `keep_first` (the FLAME vertices, whose
    positions render_features overwrites by index each frame) are always kept,
    and the order is unchanged, so the rendered image is identical."""
    keep = gs["opacities"][0, :, 0] >= ALPHA_SKIP
    keep[:keep_first] = True
    if bool(keep.all()):
        return gs
    idx = keep.nonzero().flatten()
    return {k: v[:, idx].contiguous() for k, v in gs.items()}


def track_cache_key(rgb: np.ndarray) -> str:
    """Key of a reference image in the tracking cache (outputs/cache). Shared
    with train/refiner so it can reuse avatars tracked by the app or tools."""
    rgb = np.ascontiguousarray(rgb)
    return hashlib.sha1(rgb.tobytes() + str(rgb.shape).encode()).hexdigest()


OWN_MAP = THIRD_PARTY.parent / "weights" / "arkit_to_flame" / "gagavatar_synth.npz"


def _default_map() -> Optional[Path]:
    """The ARKit->FLAME map used when none is given:
    1. our own, fitted on GAGAvatar renders (tools/fit_map_synth.py), if present;
    2. else PeizhiYan's MediaPipe->FLAME 2020 maps, if cloned (setup/README.md §6).
       Right directions, but the mouth gain is far too low on this renderer.
    A round trip (render, then re-track with MediaPipe) confirmed the pose
    signs and left/right on 6 Dec 2026. Env var SEMFACE_ARKIT2FLAME or
    arkit_map overrides this."""
    import os
    if os.environ.get("SEMFACE_ARKIT2FLAME"):
        return None
    if OWN_MAP.is_file():
        return OWN_MAP
    p = THIRD_PARTY / "mediapipe-blendshapes-to-flame" / "mappings"
    return p if (p / "bs2exp.npy").is_file() else None


class _NoLoss:
    """Replaces GAGAvatar's training-only perceptual loss (which would download
    VGG-Face from robots.ox.ac.uk and AlexNet at construction time)."""

    def __new__(cls, *args: Any, **kwargs: Any):
        import torch
        return torch.nn.Identity()


@contextmanager
def _patched(module: Any, name: str, value: Any, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


@contextmanager
def _hub_without_weights(enabled: bool) -> Iterator[None]:
    import torch
    if not enabled:
        yield
        return
    original = torch.hub.load

    def load(*args: Any, **kwargs: Any):
        kwargs["pretrained"] = False
        return original(*args, **kwargs)

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = original
