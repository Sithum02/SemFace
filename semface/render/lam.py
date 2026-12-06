"""LAM (SIGGRAPH'25, github.com/aigc3d/LAM) as a SemFace renderer (backup).

Pipeline (upstream code, imported lazily from ``third_party/LAM``):
  build:  reference RGB -> FlameTrackingSingleImage (VGGHead crop, StyleMatte
          matting, FaceBoxes + STAR 68 landmarks, VHAP landmark fitting with
          nvdiffrast, export) -> canonical_flame_param.npz (shape 300) +
          transforms.json (camera) -> preprocess_image (mask, crop, 512)
          -> DINOv2 ViT-L + 10-layer transformer -> about 20k canonical
          Gaussians bound to a once-subdivided FLAME 2023 mesh. Done once.
  render: FLAME 2023 LBS of the Gaussians (expr 100, rotation, neck, jaw,
          eyes 6, translation) -> 3D Gaussian splat (no neural refiner).

Output: RGB 512 (+ alpha from the rasterizer if ``output_alpha``).
Upstream uses relative paths, so tracker and model are created with the LAM
repo as the working directory. The big encoder is moved to the CPU after
build, because per-frame rendering only needs the Gaussians and FLAME.

Future: OpenAvatarChat drives LAM with ARKit-52 directly (morph targets on the
FLAME mesh, skin.glb in the avatar zip), which would skip ARKit -> FLAME.
"""
from __future__ import annotations

import json
import logging
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from semface.code.semantic_code import SemanticCode

from .base import (CACHE_DIR, THIRD_PARTY, Avatar, RendererUnavailable, add_to_sys_path,
                   as_rgb_uint8, code_to_flame, load_arkit_to_flame, normalize_flame_params,
                   working_dir)

log = logging.getLogger(__name__)


@dataclass
class LAMConfig:
    repo_dir: Path = THIRD_PARTY / "LAM"
    model_dir: str = "model_zoo/lam_models/releases/lam/lam-20k/step_045500"  # relative to repo
    config_path: str = "configs/inference/lam-20k-8gpu.yaml"
    device: str = "cuda"
    fp16: bool = False                 # run the build-time encoder under fp16 autocast
    render_size: int = 512
    bg_color: float = 1.0              # LAM renders on white by default; 0 = black
    output_alpha: bool = False         # return RGBA (alpha from the rasterizer)
    offload_after_build: bool = True   # move encoder + transformer to CPU after build
    tracking_dir: Path = CACHE_DIR / "lam_tracking"
    arkit_map: Optional[Path] = None           # fitted ARKit->FLAME map (ArkitToFlame.load)
    extra: dict[str, Any] = field(default_factory=dict)


class LAMRenderer:
    name = "lam"

    def __init__(self, config: Optional[LAMConfig] = None, **kwargs: Any) -> None:
        self.cfg = config or LAMConfig(**kwargs)
        self.cfg.repo_dir = Path(self.cfg.repo_dir)
        self.size = self.cfg.render_size
        self._loaded = False
        self._tracker = None
        self._mapping = None

    # ── loading (lazy) ───────────────────────────────────────────────────────

    def load(self) -> None:
        if self._loaded:
            return
        repo = self.cfg.repo_dir.resolve()
        if not (repo / "lam" / "models" / "modeling_lam.py").is_file():
            raise RendererUnavailable(f"LAM repo not found at {repo} (setup/renderer.md, section 5).")
        weights = repo / self.cfg.model_dir / "model.safetensors"
        if not weights.is_file():
            raise RendererUnavailable(f"missing {weights}; download 3DAIGC/LAM-20K (setup/renderer.md).")
        try:
            import torch
            from omegaconf import OmegaConf
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RendererUnavailable(f"LAM needs torch, omegaconf and safetensors: {exc}") from exc
        add_to_sys_path(repo)
        self.torch = torch
        self.device = torch.device(self.cfg.device)
        t0 = time.perf_counter()
        with working_dir(repo):
            try:
                from lam.models.modeling_lam import ModelLAM
            except Exception as exc:
                raise RendererUnavailable(
                    "LAM could not be imported (needs pytorch3d, diff_gaussian_rasterization "
                    f"(ashawkey), nvdiffrast, simple-knn ...; setup/renderer.md). Cause: {exc!r}") from exc
            cfg = OmegaConf.load(self.cfg.config_path)
            self.src_size = int(cfg.dataset.source_image_res)
            model = ModelLAM(**cfg.model)
            ckpt = load_file(str(weights), device="cpu")
            own = model.state_dict()
            skipped = 0
            for k, v in ckpt.items():                    # same rule as upstream _build_model
                if k in own and own[k].shape == v.shape:
                    own[k].copy_(v)
                else:
                    skipped += 1
            if skipped:
                log.warning("LAM: %d checkpoint tensors skipped (name/shape mismatch)", skipped)
            del ckpt
        self.model = model.to(self.device).eval()
        self.load_s = time.perf_counter() - t0
        self._mapping, self.mapping_source = load_arkit_to_flame(self.cfg.arkit_map)
        self._loaded = True

    def _get_tracker(self):
        if self._tracker is None:
            repo = self.cfg.repo_dir.resolve()
            with working_dir(repo):
                from tools.flame_tracking_single_image import FlameTrackingSingleImage
                out = Path(self.cfg.tracking_dir).resolve()
                out.mkdir(parents=True, exist_ok=True)
                m = "./model_zoo/flame_tracking_models"
                # Upstream splits paths on '/', so hand it forward slashes.
                self._tracker = FlameTrackingSingleImage(
                    output_dir=out.as_posix(),
                    alignment_model_path=f"{m}/68_keypoints_model.pkl",
                    vgghead_model_path=f"{m}/vgghead/vgg_heads_l.trcd",
                    human_matting_path=f"{m}/matting/stylematte_synth.pt",
                    facebox_model_path=f"{m}/FaceBoxesV2.pth",
                    detect_iris_landmarks=False)
        return self._tracker

    # ── build ────────────────────────────────────────────────────────────────

    def build(self, reference_frames: list[np.ndarray]) -> Avatar:
        if not reference_frames:
            raise ValueError("no reference frames")
        self.load()
        t0 = time.perf_counter()
        rgb = as_rgb_uint8(reference_frames[0])
        export_dir, track_s = self.track(rgb)
        avatar = self.build_from_export(export_dir)
        avatar.build_s = time.perf_counter() - t0
        avatar.meta.update(track_s=track_s, n_reference=len(reference_frames))
        return avatar

    def track(self, rgb: np.ndarray) -> tuple[Path, float]:
        """Run LAM's single-image FLAME tracker; returns its export folder."""
        from PIL import Image
        t0 = time.perf_counter()
        tracker = self._get_tracker()
        src = Path(self.cfg.tracking_dir).resolve() / "ref.png"
        Image.fromarray(rgb).save(src)
        with working_dir(self.cfg.repo_dir.resolve()):
            if tracker.preprocess(src.as_posix()) != 0:
                raise ValueError("LAM tracker: preprocess failed (no face?)")
            if tracker.optimize() != 0:
                raise ValueError("LAM tracker: optimisation failed")
            code, out = tracker.export()
            if code != 0:
                raise ValueError("LAM tracker: export failed")
        self.torch.cuda.empty_cache()
        return Path(out).resolve(), time.perf_counter() - t0

    def build_from_export(self, export_dir: Path) -> Avatar:
        """Build from a tracker export folder (images/00000_00.png,
        fg_masks/00000_00.png, canonical_flame_param.npz, transforms.json)."""
        self.load()
        torch = self.torch
        t0 = time.perf_counter()
        export_dir = Path(export_dir).resolve()
        with working_dir(self.cfg.repo_dir.resolve()):
            from lam.runners.infer.head_utils import preprocess_image
            image, _, _, shape = preprocess_image(
                str(export_dir / "images" / "00000_00.png"),
                mask_path=str(export_dir / "fg_masks" / "00000_00.png"),
                intr=None, pad_ratio=0, bg_color=1.0, max_tgt_size=None, aspect_standard=1.0,
                enlarge_ratio=[1.0, 1.0], render_tgt_size=self.src_size, multiply=14,
                need_mask=True, get_shape_param=True)
        cam = _read_camera(export_dir, self.cfg.render_size)
        model, dev = self.model, self.device
        if self.cfg.offload_after_build:
            model.to(dev)                                 # back on the GPU for this build
        image = image.to(dev)                             # [1, 3, H, W]
        betas = shape[None].to(dev)                       # [1, 300]
        amp = torch.autocast("cuda", dtype=torch.float16) if self.cfg.fp16 else nullcontext()
        with torch.no_grad(), amp:
            fd = {"betas": betas}
            qp, fd = model.renderer.get_query_points(fd, device=dev)
            latent, feats = model.forward_latent_points(image, camera=None, query_points=qp)
            side = int(math.sqrt(feats.shape[1]))
            feats_bchw = feats.transpose(1, 2).reshape(feats.shape[0], feats.shape[2], side, side)
            gs_list, qp, _, _ = model.renderer.forward_gs(
                gs_hidden_features=latent, query_points=qp, flame_data=fd,
                additional_features={"image_feats": feats, "image": image,
                                     "image_feats_bchw": feats_bchw})
        if self.cfg.offload_after_build:
            for part in ("encoder", "transformer"):
                if hasattr(model, part):
                    getattr(model, part).to("cpu")
            torch.cuda.empty_cache()
        ref = (image[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        state = {
            "gs": gs_list, "query_points": qp, "betas": betas,
            "c2w": cam["c2w"].to(dev), "intr": cam["intr"].to(dev),
            "src_translation": cam["translation"], "last": None,
        }
        return Avatar(self.name, self.cfg.render_size, ref, state, time.perf_counter() - t0,
                      meta={"n_gaussians": int(gs_list[0].xyz.shape[0])})

    # ── render ───────────────────────────────────────────────────────────────

    def render(self, avatar: Avatar, code: SemanticCode) -> np.ndarray:
        if code.no_face and avatar.state.get("last") is not None:
            return avatar.state["last"]
        self.load()
        return self.render_flame(avatar, code_to_flame(code, self._mapping))

    def render_flame(self, avatar: Avatar, flame_params: Mapping[str, Any]) -> np.ndarray:
        rgb, alpha = self.render_flame_tensor(avatar, flame_params)
        img = self.torch.cat([rgb, alpha], dim=0) if self.cfg.output_alpha else rgb
        out = img.permute(1, 2, 0).mul(255).round().to(self.torch.uint8).cpu().numpy()
        avatar.state["last"] = out
        return out

    def render_flame_tensor(self, avatar: Avatar, flame_params: Mapping[str, Any]):
        """-> (rgb 3xHxW, alpha 1xHxW) float tensors in 0..1 on the GPU."""
        self.load()
        torch = self.torch
        dev = self.device
        st = avatar.state
        p = normalize_flame_params(flame_params)
        trans = p.get("translation")
        if trans is None or not np.any(trans):
            trans = st["src_translation"]

        def t(x: np.ndarray) -> Any:            # -> [1, 1, D]
            return torch.as_tensor(np.asarray(x, np.float32), device=dev).reshape(1, 1, -1)

        fd = {"betas": st["betas"], "expr": t(p["expression"]), "rotation": t(p["global_pose"]),
              "neck_pose": t(p["neck_pose"]), "jaw_pose": t(p["jaw_pose"]),
              "eyes_pose": t(p["eye_pose"]), "translation": t(trans)}
        size = self.cfg.render_size
        bg = torch.full((1, 1, 3), float(self.cfg.bg_color), device=dev)
        r = self.model.renderer
        with torch.no_grad():
            res = r.forward_animate_gs(st["gs"], st["query_points"], r.get_single_view_smpl_data(fd, 0),
                                       st["c2w"], st["intr"], size, size, bg)
        rgb = res["comp_rgb"][0, 0].float().clamp(0, 1)       # [3, H, W]
        alpha = res["comp_mask"][0, 0].float().clamp(0, 1)    # [1, H, W]
        return rgb, alpha


def _read_camera(export_dir: Path, render_size: int) -> dict[str, Any]:
    """Camera (and the head translation) of the tracked reference, from the
    tracker's NeRF-style transforms.json, converted like LAM's _load_pose."""
    import torch
    meta = json.loads((export_dir / "transforms.json").read_text())
    frame = sorted(meta["frames"], key=lambda f: f.get("flame_param_path", ""))[0]
    get = lambda k: float(frame.get(k, meta.get(k)))  # noqa: E731  (per-frame or global keys)
    c2w = np.array(frame["transform_matrix"], np.float32)
    c2w[:3, 1:3] *= -1                                    # OpenGL -> OpenCV, as upstream
    width = float(frame.get("w", meta.get("w", 2 * get("cx"))))
    s = render_size / width
    intr = np.eye(4, dtype=np.float32)
    intr[0, 0], intr[1, 1] = get("fl_x") * s, get("fl_y") * s
    intr[0, 2] = intr[1, 2] = render_size / 2
    translation = np.zeros(3, np.float32)
    fpp = frame.get("flame_param_path")
    if fpp and (export_dir / fpp).is_file():
        fp = np.load(export_dir / fpp, allow_pickle=True)
        if "translation" in fp:
            translation = np.asarray(fp["translation"], np.float32).reshape(-1)[:3]
    return {"c2w": torch.from_numpy(c2w)[None, None], "intr": torch.from_numpy(intr)[None, None],
            "translation": translation}
