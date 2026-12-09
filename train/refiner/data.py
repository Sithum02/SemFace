"""On-the-fly distillation data for the fast refiner (plan job T2).

One sample is (feature image, teacher RGB):
  avatar  <- one of the reference images, built once with GAGAvatar;
  FLAME   <- expression / jaw / eyes from the analysis-by-synthesis pairs
             (weights/arkit_to_flame/gagavatar_synth_pairs.npz: codes that
             our ARKit->FLAME map really produces), lightly perturbed, plus a
             random head pose (yaw +-30, pitch +-15, roll +-8 degrees);
  input   <- frozen GAGAvatar up to the splat: (32, 512, 512);
  target  <- frozen StyleUNet refiner on that input: (3, 512, 512).

Nothing is stored on disk except each reference's tracking result: avatars x
codes x poses give unlimited pairs, and making one costs one splat (14 ms)
plus one teacher pass (78 ms) on the RTX 2050, a few times less on the server.

Why the codes come from the pairs file: the student only has to be good on
the feature images the live system produces, and those come from codes our
map outputs. A held-out slice of the pairs (fixed split) is kept for
evaluation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Union

import numpy as np
import torch

from semface.render.base import (CACHE_DIR, REPO_ROOT, Avatar, euler_deg_to_matrix, load_rgb,
                                 matrix_to_axis_angle)

log = logging.getLogger(__name__)

PAIRS_DEFAULT = REPO_ROOT / "weights" / "arkit_to_flame" / "gagavatar_synth_pairs.npz"
TRACKED_DIR = REPO_ROOT / "outputs" / "refiner" / "tracked"
SHARED_TRACK_CACHE = CACHE_DIR / "gagavatar_track.pt"
USER_CLIP = REPO_ROOT / "06.12.2026" / "me" / "WIN_20261206_18_17_50_Pro.mp4"
# Laptop defaults. Missing files are skipped, so on the server or Kaggle pass
# --refs / --ref-dir instead. The user's clip is local only: never upload it.
DEFAULT_REFS: tuple[str, ...] = ("D:/FYP/FOMM/img/s7.jpg", "D:/FYP/FOMM/img/s42.jpg", f"{USER_CLIP}#13")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
N_EXP = 100


# ── references ────────────────────────────────────────────────────────────────

def _split_frame_spec(spec: str) -> tuple[str, Optional[int]]:
    """'clip.mp4#13' -> ('clip.mp4', 13); anything else -> (spec, None)."""
    if "#" in spec:
        path, n = spec.rsplit("#", 1)
        if n.isdigit():
            return path, int(n)
    return spec, None


def reference_exists(spec: str) -> bool:
    if spec.startswith(TRACKED_PREFIX):
        return Path(spec[len(TRACKED_PREFIX):]).is_file()
    return Path(_split_frame_spec(spec)[0]).is_file()


def load_reference(spec: str) -> np.ndarray:
    """An image path, or 'video.mp4#N' for frame N of a clip -> RGB uint8.
    Decodes frames the same way as tools/fit_map_synth.py (OpenCV), so the
    pixels, and so the tracking-cache keys, match the avatars it tracked."""
    path, n = _split_frame_spec(spec)
    if n is None:
        return load_rgb(path)
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        for _ in range(n + 1):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"{path} has no frame {n}")
    finally:
        cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


TRACKED_PREFIX = "tracked:"


def expand_refs(refs: Optional[Sequence[str]], ref_dir: Optional[str] = None,
                max_refs: int = 0, seed: int = 0,
                tracked_from: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None) -> list[str]:
    """--refs plus every image under --ref-dir (recursive), missing files
    dropped with a warning. max_refs > 0 keeps a seeded random subset of the
    directory images (the explicit --refs are always kept).

    tracked_from: also use every tracking result (*.pt) in that folder (or
    folders) as a reference ("tracked:<file>"), without the original image or the tracker.
    That is how Kaggle runs: track on the server, upload the folder."""
    out: list[str] = []
    for spec in refs if refs is not None else DEFAULT_REFS:
        if reference_exists(spec):
            out.append(spec)
        else:
            log.warning("reference not found, skipped: %s", spec)
    if ref_dir:
        files = sorted(str(p) for p in Path(ref_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if max_refs and len(files) > max_refs:
            idx = np.random.default_rng(seed).choice(len(files), max_refs, replace=False)
            files = [files[i] for i in sorted(idx)]
        out.extend(files)
    if tracked_from:
        folders = [tracked_from] if isinstance(tracked_from, (str, Path)) else list(tracked_from)
        for folder in folders:
            out.extend(TRACKED_PREFIX + str(p) for p in sorted(Path(folder).glob("*.pt")))
    return list(dict.fromkeys(out))                       # de-duplicate, keep order


# ── FLAME codes ───────────────────────────────────────────────────────────────

def flame_rows_from_codes(files: Sequence[str], map_path: Optional[Path] = None) -> dict[str, np.ndarray]:
    """Real webcam codes (outputs/codes/*.npz) -> FLAME rows through the
    renderer's default ARKit->FLAME map, each clip calibrated to its own
    neutral first, as the live sender does. These are the feature images
    the receiver actually sees."""
    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.calibration import NeutralCalibration, neutral_frames
    from semface.code.sequence import load_npz
    from semface.render.gagavatar import _default_map
    path = map_path or _default_map()
    mapping = ArkitToFlame.load(path) if path else ArkitToFlame.default()
    rows: dict[str, list[np.ndarray]] = {"expression": [], "jaw_pose": [], "eye_pose": []}
    for f in files:
        a = load_npz(f)
        win = a.face & (a.t_ms >= 500) & (a.t_ms <= 6000)
        if not win.any():
            win = a.face
        cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, win)])
        out = mapping(cal.apply(a.blend[a.face]))
        for k in rows:
            rows[k].append(np.asarray(out[k], np.float32).reshape(int(a.face.sum()), -1))
    res = {k: np.concatenate(v) for k, v in rows.items()}
    e = res["expression"]
    if e.shape[1] < N_EXP:                                  # maps with fewer expression components
        res["expression"] = np.pad(e, ((0, 0), (0, N_EXP - e.shape[1])))
    return res


class FlameSampler:
    """Random FLAME parameters near the codes the live system produces.

    Expression, jaw and eyes come from a row of the pairs file, scaled a
    little, sometimes blended with a second row; the head pose is uniform in
    the given ranges. Rows are split once into train / val with a fixed seed,
    so evaluation uses codes the student never saw."""

    def __init__(self, pairs_path: Path = PAIRS_DEFAULT, holdout: float = 0.1, split_seed: int = 1234,
                 max_yaw: float = 30.0, max_pitch: float = 15.0, max_roll: float = 8.0,
                 neutral_p: float = 0.05, mix_p: float = 0.3,
                 extra: Optional[dict[str, np.ndarray]] = None) -> None:
        """extra: more rows (flame_rows_from_codes), appended to the pairs."""
        pairs_path = Path(pairs_path)
        if not pairs_path.is_file():
            raise FileNotFoundError(
                f"{pairs_path} not found. It is made by tools/fit_map_synth.py and is not in git: copy it "
                "from the laptop (weights/arkit_to_flame/gagavatar_synth_pairs.npz) or pass --pairs.")
        z = np.load(pairs_path)
        self.exp = z["expression"].astype(np.float32)
        self.jaw = z["jaw_pose"].astype(np.float32)
        self.eye = z["eye_pose"].astype(np.float32)
        if extra:
            self.exp = np.concatenate([self.exp, extra["expression"][:, :N_EXP]])
            self.jaw = np.concatenate([self.jaw, extra["jaw_pose"]])
            self.eye = np.concatenate([self.eye, extra["eye_pose"]])
        is_val = np.random.default_rng(split_seed).random(len(self.exp)) < holdout
        self.split = {"train": np.flatnonzero(~is_val), "val": np.flatnonzero(is_val)}
        self.ranges = (max_yaw, max_pitch, max_roll)
        self.neutral_p, self.mix_p = neutral_p, mix_p

    def __len__(self) -> int:
        return len(self.exp)

    def sample(self, rng: np.random.Generator, split: str = "train") -> dict[str, np.ndarray]:
        idx = self.split[split]
        yaw, pitch, roll = (rng.uniform(-r, r) for r in self.ranges)
        glob = matrix_to_axis_angle(euler_deg_to_matrix(yaw, pitch, roll)).astype(np.float32)
        if rng.random() < self.neutral_p:
            return {"expression": np.zeros(N_EXP, np.float32), "jaw_pose": np.zeros(3, np.float32),
                    "eye_pose": np.zeros(6, np.float32), "global_pose": glob}
        i = int(rng.choice(idx))
        exp, jaw, eye = self.exp[i].copy(), self.jaw[i].copy(), self.eye[i].copy()
        if rng.random() < self.mix_p:                      # blend with another code
            j = int(rng.choice(idx))
            a = rng.uniform(0.2, 0.8)
            exp = a * exp + (1 - a) * self.exp[j]
            jaw = a * jaw + (1 - a) * self.jaw[j]
            eye = a * eye + (1 - a) * self.eye[j]
        exp = exp * rng.uniform(0.8, 1.25)
        jaw[0] = np.clip(jaw[0] * rng.uniform(0.8, 1.3), -0.05, 0.5)
        eye = eye + rng.normal(0, 0.03, 6).astype(np.float32)
        return {"expression": exp.astype(np.float32), "jaw_pose": jaw.astype(np.float32),
                "eye_pose": eye.astype(np.float32), "global_pose": glob}


# ── avatars ───────────────────────────────────────────────────────────────────

@dataclass
class BankEntry:
    spec: str
    avatar: Avatar


class AvatarBank:
    """Builds one GAGAvatar avatar per reference and keeps their Gaussians.

    Tracking (45 s per new image on the laptop) is cached per reference in
    ``tracked_dir`` (one small file each, image stored as uint8). Avatars the
    app or tools already tracked are read from the shared cache
    (outputs/cache/gagavatar_track.pt) without writing to it, since other
    processes use that file. Each avatar's Gaussians take about 15 MB (31 MB
    before the renderer dropped the never-drawn ones); with
    ``gs_device="cpu"`` they stay in host memory and are copied per sample
    (for hundreds of references on a small GPU).

    ``capacity`` > 0 with more references than that (thousands of FFHQ
    photos): only ``capacity`` avatars are held at a time, a seeded random
    subset, and ``rotate`` swaps some for references from the rest. Rotating
    needs the renderer's build modules (DINOv2) on the GPU."""

    def __init__(self, renderer, specs: Iterable[str], tracked_dir: Path = TRACKED_DIR,
                 shared_cache: Optional[Path] = SHARED_TRACK_CACHE, gs_device: Optional[str] = None,
                 echo: Callable[[str], None] = print, capacity: int = 0, seed: int = 0) -> None:
        self.renderer = renderer
        self.tracked_dir = Path(tracked_dir)
        self.shared_cache = shared_cache
        self._shared: Optional[dict] = None
        self.gs_device = gs_device
        self.echo = echo
        self.entries: list[BankEntry] = []
        self.skipped: list[str] = []
        self.pool: list[str] = []                 # references waiting for a rotation
        self.seen: set[str] = set()               # every reference built so far
        self.capacity = capacity
        specs = list(specs)
        if capacity and len(specs) > capacity:
            order = np.random.default_rng(seed).permutation(len(specs))
            specs = [specs[i] for i in order]
        for i, spec in enumerate(specs):
            if capacity and len(self.entries) >= capacity:
                self.pool = specs[i:]
                break
            entry = self._build(spec)
            if entry is not None:
                self.entries.append(entry)
                echo(f"  avatar {len(self.entries) - 1}: {entry.spec} ({entry.avatar.meta['how']}, "
                     f"{entry.avatar.meta['n_gaussians']} Gaussians)")
        self._shared = None                                # free the shared cache's host memory
        if not self.entries:
            raise RuntimeError("no usable reference: every image failed to track")
        if self.pool:
            echo(f"  {len(self.entries)} avatars held, {len(self.pool)} more for rotation")

    def _build(self, spec: str) -> Optional[BankEntry]:
        try:
            if spec.startswith(TRACKED_PREFIX):
                path = spec[len(TRACKED_PREFIX):]
                tracked, how = torch.load(path, map_location="cpu", weights_only=False), "tracked file"
                name = str(tracked.get("spec", path))
            else:
                (tracked, how), name = self._tracked(load_reference(spec), spec), spec
            avatar = self.renderer.build_from_tracked(tracked)
        except (ValueError, RuntimeError) as exc:
            self.echo(f"  skip {spec}: {exc}")
            self.skipped.append(spec)
            return None
        avatar.meta["how"] = how
        avatar.meta["source_spec"] = spec
        if self.gs_device is not None:
            avatar.state["gs"] = {k: _to(v, self.gs_device) for k, v in avatar.state["gs"].items()}
        self.seen.add(spec)
        return BankEntry(name, avatar)

    def rotate(self, rng: np.random.Generator, n: int) -> int:
        """Swap up to n held avatars for references from the pool (the swapped
        out ones go back to it). Returns how many were swapped."""
        done = 0
        for _ in range(min(n, len(self.pool))):
            spec = self.pool.pop(int(rng.integers(len(self.pool))))
            entry = self._build(spec)
            if entry is None:
                continue
            i = int(rng.integers(len(self.entries)))
            self.pool.append(self.entries[i].avatar.meta.get("source_spec", self.entries[i].spec))
            self.entries[i] = entry
            done += 1
        return done

    def add(self, specs: Iterable[str]) -> int:
        """References that appeared after the bank was built (FFHQ photos still
        being tracked and exported while training runs). Held at once while the
        bank is below capacity (always, with no capacity), else queued for
        rotation. References already known, failed ones included, are ignored.
        Returns how many were new."""
        known = self.seen | set(self.pool) | set(self.skipped)
        new = [s for s in dict.fromkeys(specs) if s not in known]
        for spec in new:
            if self.capacity and len(self.entries) >= self.capacity:
                self.pool.append(spec)
                continue
            entry = self._build(spec)
            if entry is not None:
                self.entries.append(entry)
        return len(new)

    def __len__(self) -> int:
        return len(self.entries)

    def pick(self, rng: np.random.Generator) -> Avatar:
        return self.get(int(rng.integers(len(self.entries))))

    def get(self, i: int) -> Avatar:
        """The avatar, with its Gaussians on the renderer's device."""
        avatar = self.entries[i].avatar
        if self.gs_device is None:
            return avatar
        dev = self.renderer.device
        state = dict(avatar.state)
        state["gs"] = {k: v.to(dev, non_blocking=True) for k, v in avatar.state["gs"].items()}
        state["xyz_buf"] = None
        return Avatar(avatar.renderer, avatar.size, avatar.reference, state, avatar.build_s, avatar.meta)

    def _tracked(self, rgb: np.ndarray, spec: str) -> tuple[dict, str]:
        from semface.render.gagavatar import track_cache_key
        key = track_cache_key(rgb)
        own = self.tracked_dir / f"{key}.pt"
        if own.is_file():
            return torch.load(own, map_location="cpu", weights_only=False), "cached"
        shared = self._shared_cache().get(key)
        if shared is not None:
            tracked, how = shared, "shared cache"
        else:
            tracked, secs, _ = self.renderer.track(rgb)      # renderer.cfg.track_cache is None
            how = f"tracked in {secs:.0f} s"
        compact = {k: np.asarray(v) for k, v in tracked.items() if k in ("image", "shapecode", "transform_matrix")}
        img = compact["image"].astype(np.float32)
        compact["image"] = np.clip(img * (255.0 if img.max() <= 1.5 else 1.0), 0, 255).round().astype(np.uint8)
        compact["spec"] = spec
        self.tracked_dir.mkdir(parents=True, exist_ok=True)
        torch.save(compact, own)
        return compact, how

    def _shared_cache(self) -> dict:
        if self._shared is None:
            self._shared = {}
            p = self.shared_cache
            if p is not None and Path(p).is_file():
                try:
                    self._shared = torch.load(p, map_location="cpu", weights_only=False)
                except Exception as exc:                    # another process may be writing it
                    log.warning("could not read %s (%s)", p, exc)
        return self._shared


def _to(t: torch.Tensor, device: str) -> torch.Tensor:
    t = t.to(device)
    return t.pin_memory() if device == "cpu" and torch.cuda.is_available() else t


def free_build_modules(renderer) -> None:
    """DINOv2 and the Gaussian generators are only used to build avatars;
    moving them to the CPU frees ~0.4 GB of VRAM for training."""
    m = renderer.model
    for name in ("base_model", "gs_generator_g", "gs_generator_l0", "gs_generator_l1"):
        if hasattr(m, name):
            getattr(m, name).to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── samples ───────────────────────────────────────────────────────────────────

class DistillSource:
    """Makes (features, target) batches with the frozen GAGAvatar.

    features: fp16 (B, 32, 512, 512), what the student sees at run time
              (the renderer feeds it raw.half());
    target:   fp16 (B, 3, 512, 512) in 0..1, the teacher's output under fp16
              autocast, as deployed, with its fixed noise buffers (the
              random noise changes the output by < 1e-4 anyway)."""

    def __init__(self, renderer, bank: AvatarBank, sampler: FlameSampler, teacher_chunk: int = 2) -> None:
        self.renderer = renderer
        self.bank = bank
        self.sampler = sampler
        self.teacher = renderer.model.upsampler.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher_chunk = max(1, teacher_chunk)
        self.n_bad = {"features": 0, "target": 0}     # non-finite samples re-rendered

    @torch.no_grad()
    def features(self, n: int, rng: np.random.Generator, split: str = "train",
                 avatar_index: Optional[int] = None) -> torch.Tensor:
        out = []
        for _ in range(n):
            avatar = self.bank.pick(rng) if avatar_index is None else self.bank.get(avatar_index)
            params = self.sampler.sample(rng, split)
            out.append(self.renderer.render_features(avatar, params))
        return torch.cat(out)

    @torch.no_grad()
    def teach(self, feats: torch.Tensor) -> torch.Tensor:
        outs = []
        for chunk in feats.split(self.teacher_chunk):
            with torch.autocast("cuda", dtype=torch.float16):
                outs.append(self.teacher(chunk.float(), randomize_noise=False).clamp(0, 1).half())
        return torch.cat(outs)

    @torch.no_grad()
    def batch(self, n: int, rng: np.random.Generator, split: str = "train",
              avatar_index: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The teacher overflows under fp16 autocast on ~2 % of samples (non-
        finite output; measured 7 Dec 2026). Those targets are recomputed in
        fp32, so the student still learns those codes. Anything else non-
        finite is rendered again: one bad pair in the replay buffer would
        poison every batch it is drawn into."""
        feats = self.features(n, rng, split, avatar_index).half()
        target = self.teach(feats)
        redo = (torch.isfinite(feats).flatten(1).all(1) & ~torch.isfinite(target).flatten(1).all(1)).nonzero().flatten()
        if redo.numel():
            self.n_bad["target_fp32"] = self.n_bad.get("target_fp32", 0) + redo.numel()
            target[redo] = self.teacher(feats[redo].float(), randomize_noise=False).clamp(0, 1).half()
        for _ in range(10):
            ok_f = torch.isfinite(feats).flatten(1).all(1)
            ok_t = torch.isfinite(target).flatten(1).all(1)
            bad = (~(ok_f & ok_t)).nonzero().flatten()
            if bad.numel() == 0:
                break
            self.n_bad["features"] += int((~ok_f).sum())
            self.n_bad["target"] += int((ok_f & ~ok_t).sum())
            new = self.features(bad.numel(), rng, split, avatar_index).half()
            feats[bad] = new
            target[bad] = self.teach(new)
        return feats, target


class ReplayBuffer:
    """Re-uses teacher samples to cut the teacher's cost per training step.

    Holds up to ``size`` (features, target) pairs on ``device``; every step
    refreshes ``fresh`` of them and draws the batch uniformly. size 0 means
    no buffer: every batch is new. One pair is ~17.5 MB in fp16."""

    def __init__(self, source: DistillSource, size: int, fresh: int, device: str) -> None:
        self.source, self.size, self.fresh, self.device = source, size, fresh, device
        self.feats: Optional[torch.Tensor] = None
        self.target: Optional[torch.Tensor] = None
        self.filled = 0
        self.cursor = 0

    def next(self, batch: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.source.renderer.device
        if self.size <= 0:
            return self.source.batch(batch, rng)
        while self.filled < min(self.size, batch):       # first steps: fill up to one batch
            self._add(rng, batch)
        self._add(rng, self.fresh)
        idx = torch.as_tensor(rng.choice(self.filled, batch, replace=self.filled < batch))
        return (self.feats[idx].to(dev, non_blocking=True), self.target[idx].to(dev, non_blocking=True))

    def _add(self, rng: np.random.Generator, n: int) -> None:
        if n <= 0:
            return
        f, t = self.source.batch(n, rng)
        if self.feats is None:
            pin = self.device == "cpu" and torch.cuda.is_available()
            try:
                self.feats = torch.empty((self.size, *f.shape[1:]), dtype=f.dtype, device=self.device, pin_memory=pin)
                self.target = torch.empty((self.size, *t.shape[1:]), dtype=t.dtype, device=self.device, pin_memory=pin)
            except RuntimeError:
                if not pin:
                    raise
                # Windows refuses large pinned (page-locked) blocks when RAM is short, with a
                # "CUDA out of memory" error; ordinary memory only makes the copies slower.
                self.feats = torch.empty((self.size, *f.shape[1:]), dtype=f.dtype, device=self.device)
                self.target = torch.empty((self.size, *t.shape[1:]), dtype=t.dtype, device=self.device)
        for k in range(n):
            self.feats[self.cursor].copy_(f[k])
            self.target[self.cursor].copy_(t[k])
            self.cursor = (self.cursor + 1) % self.size
            self.filled = min(self.filled + 1, self.size)
