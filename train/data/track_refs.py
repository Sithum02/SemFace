"""GAGAvatar_track on every reference PNG, once, so training builds avatars
without re-tracking (GPU step, after prepare.py).

    CUDA_VISIBLE_DEVICES=2 python -m train.data.track_refs --manifest PREP/manifest.jsonl --gpu 0
    python -m train.data.track_refs --manifest PREP/manifest.jsonl --gpu 0 --limit 3 --preview PREP/track_preview.jpg

For each ok clip it writes clips/<id>/refs_tracked.npz: per reference the
dict GAGAvatarRenderer.build_from_tracked() takes ('image' uint8 3x512x512,
the matted 512 crop; 'shapecode' 300; 'transform_matrix' 3x4; plus expcode,
posecode, eyecode, bbox), and the names that failed. Read it with
records.load_tracked_refs().

Batched: images from several clips go through the tracker together. The
300-step camera fit runs once per batch instead of once per image, which is
where most of the ~45 s first-call cost and the per-image time go.
Resumable: a clip whose refs_tracked.npz lists all its references (tracked
or failed) is skipped; results are written per clip via a temp file.

--gpu: the CUDA device to use. If CUDA_VISIBLE_DEVICES is not set, --gpu N
selects nvidia-smi GPU N (PCI bus order); if it is set, --gpu indexes the
visible GPUs. The shared server: check nvidia-smi first.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data import records as R  # noqa: E402

log = logging.getLogger("train.data.track_refs")

TrackFn = Callable[[list[np.ndarray], list[str]], dict[str, dict[str, Any]]]


@dataclass
class ClipRefs:
    clip_id: str
    clip_dir: Path
    refs: list[tuple[str, Path]]                       # (name, png path)
    done: dict[str, dict] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)
    saved: bool = False

    @property
    def finished(self) -> bool:
        return len(self.done) + len(self.failed) >= len(self.refs)


def pending_clips(rows: list[dict], force: bool = False) -> list[ClipRefs]:
    """Clips (ok, with references) that have no complete refs_tracked.npz."""
    out = []
    for r in rows:
        if r.get("status") != "ok" or not r.get("refs"):
            continue
        d = Path(r["dir"])
        names = [Path(x["file"]).stem for x in r["refs"]]
        f = d / R.TRACKED_NAME
        if f.is_file() and not force:
            try:
                tracked, failed = R.load_tracked_refs(f)
                if set(names) <= set(tracked) | set(failed):
                    continue
            except Exception:                                  # noqa: BLE001 - unreadable: redo it
                pass
        out.append(ClipRefs(r["id"], d, [(n, d / x["file"]) for n, x in zip(names, r["refs"])]))
    return out


def load_rgb(path: Path) -> np.ndarray:
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def track_all(clips: list[ClipRefs], track_fn: TrackFn, batch_size: int = 16,
              on_clip: Optional[Callable[[ClipRefs], None]] = None) -> dict[str, int]:
    """Run track_fn over all references in batches (across clip boundaries)
    and save each clip as soon as all its references are accounted for. A
    batch that raises is retried one image at a time, so one bad image only
    fails itself."""
    items = [(c, name, p) for c in clips for name, p in c.refs]
    n_ok = n_fail = 0
    t0 = time.perf_counter()
    for start in range(0, len(items), max(1, batch_size)):
        batch = items[start:start + batch_size]
        images, keys, live = [], [], []
        for c, name, p in batch:
            try:
                images.append(load_rgb(p))
                keys.append(f"k_{len(keys)}")
                live.append((c, name))
            except Exception as exc:                           # noqa: BLE001
                log.warning("%s/%s: cannot read %s (%s)", c.clip_id, name, p, exc)
                c.failed.add(name)
        res: dict[str, dict] = {}
        if images:
            try:
                res = track_fn(images, keys)
            except Exception as exc:                           # noqa: BLE001
                log.warning("batch of %d failed (%s); retrying one by one", len(images), exc)
                for im, k in zip(images, keys):
                    try:
                        res.update(track_fn([im], [k]))
                    except Exception as exc1:                  # noqa: BLE001
                        log.warning("  %s failed: %s", k, exc1)
        for k, (c, name) in zip(keys, live):
            if k in res:
                c.done[name] = res[k]
            else:
                c.failed.add(name)
        for c in {id(c): c for c, _, _ in batch}.values():
            if c.finished and not c.saved:
                R.save_tracked_refs(c.clip_dir / R.TRACKED_NAME, c.done, c.failed)
                c.saved = True
                n_ok += len(c.done)
                n_fail += len(c.failed)
                if on_clip:
                    on_clip(c)
        done = min(start + batch_size, len(items))
        el = time.perf_counter() - t0
        log.info("refs %d/%d (%d failed so far) %.1f s/ref, ETA %.0f min", done, len(items), n_fail,
                 el / done, el / done * (len(items) - done) / 60)
    return {"tracked": n_ok, "failed": n_fail, "clips": len(clips)}


# ── the real tracker ─────────────────────────────────────────────────────────

def track_batch(engine: Any, images: list, keys: list[str], matting: bool = True) -> dict[str, dict[str, Any]]:
    """CoreEngine.track_image without its two problems: it checks the input
    instead of the crop for None (a missed head then crashes the batch), and
    it renders a FLAME overlay per image that we would throw away.
    images: float tensors 3xHxW in 0..255 on the engine's device."""
    import torch
    crops = {}
    with torch.no_grad():
        for key, img in zip(keys, images):
            crop = engine.crop_image(img)                     # VGGHead box x 1.65 -> 512 x 512
            if crop is None:
                continue
            if matting:
                crop = engine.matting_engine.forward(crop / 255.0, return_type="matting",
                                                     background_rgb=0.0).clamp(0.0, 1.0) * 255.0
            crops[key] = crop.cpu()
        if not crops:
            return {}
        base = engine.track_base(crops, None)                 # EMICA + VGGHead per image
    if not base:
        return {}
    optim = engine.track_optim(base, None, None, share_id=False)   # one batched 300-step camera fit
    out = {}
    for key, r in optim.items():
        d = {k: np.asarray(v) for k, v in r.items()}
        d["image"] = crops[key].numpy().round().clip(0, 255).astype(np.uint8)
        out[key] = d
    return out


def make_engine_track_fn(repo_dir: Path, device: str = "cuda", matting: bool = True) -> TrackFn:
    import torch
    from semface.render.base import add_to_sys_path
    if not (Path(repo_dir) / "gagavatar" / "libs" / "GAGAvatar_track").is_dir():
        raise SystemExit(f"GAGAvatar (with the GAGAvatar_track submodule) not found at {repo_dir}; "
                         "see setup/server_training.md step 6")
    add_to_sys_path(Path(repo_dir))
    from semface.render._win_patches import apply_all
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines import CoreEngine
    try:
        from semface.render.gagavatar import FOCAL
    except ImportError:
        FOCAL = 12.0                                            # GAGAvatar's normalised focal length
    engine = CoreEngine(focal_length=FOCAL, device=device)

    def track(images: list[np.ndarray], keys: list[str]) -> dict[str, dict[str, Any]]:
        tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().to(device) for im in images]
        return track_batch(engine, tensors, keys, matting)

    return track


def write_preview(clips: list[ClipRefs], path: Path, n: int = 8) -> None:
    """A strip of tracked 512 crops (downscaled), to eyeball the crop and matting."""
    import cv2
    tiles = [cv2.resize(np.transpose(d["image"], (1, 2, 0)), (192, 192), interpolation=cv2.INTER_AREA)
             for c in clips for d in c.done.values()][:n]
    if tiles:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(tiles, 1), cv2.COLOR_RGB2BGR))


def main(argv: Optional[list[str]] = None, *, track_fn: Optional[TrackFn] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="PREP/manifest.jsonl from prepare.py")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16, help="references per tracker call")
    ap.add_argument("--limit", type=int, default=0, help="only the first K pending clips")
    ap.add_argument("--force", action="store_true", help="track clips that already have results")
    ap.add_argument("--no-matting", action="store_true", help="keep the background (GAGAvatar mattes by default)")
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "GAGAvatar"))
    ap.add_argument("--min-free-gb", type=float, default=4.0, help="refuse to start with less free VRAM")
    ap.add_argument("--preview", help="write a JPG strip of the first tracked crops here")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    rows = R.load_manifest(a.manifest)
    clips = pending_clips(rows, a.force)
    if a.limit:
        clips = clips[:a.limit]
    n_refs = sum(len(c.refs) for c in clips)
    log.info("%d ok clips in the manifest; %d to track (%d references)", len(rows), len(clips), n_refs)
    if not clips:
        return 0

    if track_fn is None:
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"         # match nvidia-smi numbering
            os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
            device = "cuda:0"
        else:
            device = f"cuda:{a.gpu}"
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA GPU visible (check CUDA_VISIBLE_DEVICES and nvidia-smi)")
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info()
        log.info("GPU %s (%s): %.1f of %.1f GB free", device, torch.cuda.get_device_name(device),
                 free / 2**30, total / 2**30)
        if free / 2**30 < a.min_free_gb:
            raise SystemExit(f"only {free / 2**30:.1f} GB free on {device}; someone is using it. "
                             "Pick another GPU (nvidia-smi) or lower --min-free-gb.")
        t0 = time.perf_counter()
        track_fn = make_engine_track_fn(Path(a.repo), device, matting=not a.no_matting)
        log.info("tracker loaded in %.1f s", time.perf_counter() - t0)

    stats = track_all(clips, track_fn, a.batch)
    if a.preview:
        write_preview(clips, Path(a.preview))
    log.info("done: %s", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
