"""Source videos -> training-ready records, resumable, one process per clip.

    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --workers 36
    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --dry-run            # disk + time estimate
    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --dry-run --hours 15.8
    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --status             # progress + disk
    python -m train.data.prepare --src RAW_DIR --out PREP_DIR --print-done         # raw files safe to delete

For each clip (records.py shows the layout):
  1. probe; the clip is read at 25 fps (nearest source frame; video_io.py says why);
  2. pass 1: MediaPipe per frame -> raw and One-Euro smoothed SemanticCodes,
     landmarks (T, 478, 3) float16, transformation matrices. A clip with no
     face in more than 20 % of frames is skipped, and meta.json says why;
  3. stable head crop boxes (crop.py), per-clip neutral calibration
     (calibration.neutral_frames + NeutralCalibration), reference frames
     (lowest calibration.neutral_score plus a gaze term, at least 2 s apart);
  4. pass 2: decode again, write crop512.mp4 (+ crop256.mp4), H.264 CRF 18,
     and the reference PNGs (a 1.5x wider crop, for GAGAvatar_track);
  5. audio16k.wav (16 kHz mono, aligned to frame 0);
  6. codes.npz, then meta.json last.
Two decodes instead of holding frames: a 1080p minute is ~9 GB as RGB.

Resumable: every file is written to .tmp-<name> and renamed, and meta.json is
written last. A clip whose meta.json says ok (and whose files have the
recorded sizes) or skipped is not redone; failed clips are retried. After the
run, manifest.jsonl and splits.json are rebuilt from all meta.json files.

Workers are separate processes (spawn), each with its own MediaPipe
instance: MediaPipe is not thread-safe, and fork after it starts threads can
deadlock. MediaPipe runs on one core (~9 ms/frame), so use about one worker
per free core.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.calibration import NeutralCalibration, neutral_frames, neutral_score  # noqa: E402
from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.semantic_code import FLAG_NO_FACE  # noqa: E402
from semface.code.sequence import CodeArrays, save_npz  # noqa: E402
from train.data import records as R  # noqa: E402
from train.data.crop import (GAG_Y_SHIFT, GAG_ZOOM, crop_square, pad_fraction, scale_box,  # noqa: E402
                             stable_crop_boxes)
from train.data.video_io import (AUDIO_RATE, TARGET_FPS, VIDEO_EXTS, ConstantRateReader,  # noqa: E402
                                 H264Writer, probe, read_audio, tmp_path, write_wav)

log = logging.getLogger("train.data.prepare")

TrackerFactory = Callable[[], Any]


@dataclass
class PrepareConfig:
    fps: int = TARGET_FPS
    min_face: float = 0.8              # skip clips with a face in fewer frames than this
    size: int = 512
    also_256: bool = True              # cheap: +~10 % time, +~35 % of the 512 file's disk
    crf: int = 18
    preset: str = "medium"
    gop: int = 25                      # keyframe every second, for seeking in data loaders
    zoom: float = GAG_ZOOM
    y_shift: float = GAG_Y_SHIFT
    sigma_center_s: float = 0.2
    sigma_size_s: float = 1.0
    n_refs: int = 3
    ref_gap_s: float = 2.0
    ref_scale: float = 1.5             # reference crop = 1.5x the training crop (GAGAvatar_track re-crops)
    ref_max: int = 768                 # reference PNG side cap (its 512 crop then needs no upscaling)
    audio_rate: int = AUDIO_RATE
    threads: int = 1                   # decoder / x264 threads per worker
    model_path: Optional[str] = None   # face_landmarker.task (default weights/mediapipe/)
    max_seconds: Optional[float] = None  # only the first N seconds (dry-run samples)

    def settings(self) -> dict:
        d = asdict(self)
        d.pop("model_path")
        d.pop("max_seconds")
        return d


@dataclass
class ClipJob:
    clip_id: str
    source: str
    rel: str
    out_dir: str
    ident: dict = field(default_factory=dict)

    @property
    def clip_dir(self) -> Path:
        return Path(self.out_dir) / "clips" / self.clip_id


# ── discovery ────────────────────────────────────────────────────────────────

def discover(srcs: Iterable[str | Path], identity_mode: str = "auto") -> list[tuple[str, Path, str, dict]]:
    """-> sorted (clip_id, path, rel, identity info) for every video under the
    given folders (recursively) or given directly as files."""
    found: dict[str, tuple[Path, str]] = {}
    for src in srcs:
        src = Path(src)
        if src.is_file():
            items = [(src, src.name)]
        elif src.is_dir():
            items = [(p, p.relative_to(src).as_posix()) for p in sorted(src.rglob("*"))
                     if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith(".")]
        else:
            raise SystemExit(f"--src {src} does not exist")
        for p, rel in items:
            cid = Path(rel).with_suffix("").as_posix().replace("/", "__")
            if cid in found and found[cid][0].resolve() != p.resolve():
                raise SystemExit(f"two sources give the clip id {cid!r}: {found[cid][0]} and {p}")
            found[cid] = (p, rel)
    return [(cid, p, rel, R.identity_for(rel, identity_mode)) for cid, (p, rel) in sorted(found.items())]


# ── the per-clip pipeline ────────────────────────────────────────────────────

def default_tracker_factory(model_path: Optional[str] = None) -> Any:
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    return MediaPipeTracker(model_path, mode="video", smoothing=True)


GAZE_CHANNELS = [ARKIT_INDEX[f"eyeLook{d}{s}"] for d in ("Up", "Down", "In", "Out") for s in ("Left", "Right")]


def reference_score(pose: np.ndarray, blend: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """(T,) lower = better reference: calibration.neutral_score (frontal, eyes
    open, mouth shut, no smile) plus a gaze term, because neutral_score
    ignores gaze and the best frame of a sample clip looked sideways. Gaze is
    measured from the clip's own neutral, so a speaker who reads slightly
    below the lens is not penalised."""
    b = np.asarray(blend, np.float32)
    gaze = np.abs(b[:, GAZE_CHANNELS] - np.asarray(neutral, np.float32)[GAZE_CHANNELS]).sum(axis=1) / 2
    return neutral_score(pose, blend) + 15.0 * gaze


def pick_references(score: np.ndarray, valid: np.ndarray, k: int, min_gap: int) -> list[int]:
    """Up to k frame indices with the lowest score among valid frames, each at
    least min_gap frames from the others (best first)."""
    s = np.where(np.asarray(valid, bool), np.asarray(score, np.float64), np.inf)
    picked: list[int] = []
    for i in np.argsort(s, kind="stable"):
        if not np.isfinite(s[i]) or len(picked) >= k:
            break
        if all(abs(int(i) - j) >= min_gap for j in picked):
            picked.append(int(i))
    return picked


def _base_meta(job: ClipJob, cfg: PrepareConfig) -> dict:
    return {"version": R.VERSION, "id": job.clip_id, "source": str(job.source), "rel": job.rel,
            "clip_dir": f"clips/{job.clip_id}", **job.ident, "fps": cfg.fps,
            "settings": cfg.settings(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _q(x: np.ndarray, qs=(5, 50, 95)) -> list[float]:
    return [round(float(v), 3) for v in np.percentile(x, qs)] if len(x) else []


def process_clip(job: ClipJob, cfg: PrepareConfig, tracker_factory: Optional[TrackerFactory] = None) -> dict:
    """Run the whole pipeline for one clip; returns its meta dict (also
    written as meta.json). Raises on unexpected errors (the caller records them)."""
    import cv2
    t_start, cpu_start = time.perf_counter(), time.process_time()
    d = job.clip_dir
    d.mkdir(parents=True, exist_ok=True)
    R.clean_partial(d)
    # An old meta.json must not vouch for files that are about to be rewritten.
    (d / R.META_NAME).unlink(missing_ok=True)
    for old in [*d.glob("crop*.mp4"), *d.glob("ref_*.png"), d / "audio16k.wav", d / "codes.npz",
                d / R.TRACKED_NAME]:
        old.unlink(missing_ok=True)
    meta = _base_meta(job, cfg)
    timing: dict[str, float] = {}

    info = probe(job.source)
    meta["src"] = info.to_dict()
    W, H = info.width, info.height
    max_frames = int(round(cfg.max_seconds * cfg.fps)) if cfg.max_seconds else None

    # pass 1: track
    t0 = time.perf_counter()
    tracker = (tracker_factory or (lambda: default_tracker_factory(cfg.model_path)))()
    pose, blend, flags, raw_pose, raw_blend, lms, mats, src_idx, infer = [], [], [], [], [], [], [], [], []
    nan_lm = np.full((478, 3), np.nan, np.float16)
    nan_m = np.full((4, 4), np.nan, np.float32)
    reader = ConstantRateReader(job.source, cfg.fps, threads=cfg.threads, max_frames=max_frames)
    try:
        for k, si, rgb in reader:
            res = tracker.process(rgb, int(round(k * 1000.0 / cfg.fps)))
            c = res.code
            pose.append(c.pose)
            blend.append(c.blend)
            flags.append(c.flags)
            raw_pose.append(res.raw_pose if res.raw_pose is not None else c.pose)
            raw_blend.append(res.raw_blend if res.raw_blend is not None else c.blend)
            lms.append(res.landmarks.astype(np.float16) if res.landmarks is not None else nan_lm)
            mats.append(np.asarray(res.matrix, np.float32) if res.matrix is not None else nan_m)
            src_idx.append(si)
            infer.append(res.infer_ms)
    finally:
        tracker.close()
    timing["track_s"] = time.perf_counter() - t0
    T = len(pose)
    meta["frames"] = T
    if T == 0:
        raise RuntimeError("no frames decoded")
    t_ms = np.round(np.arange(T) * 1000.0 / cfg.fps).astype(np.int64)
    arr = CodeArrays(t_ms, np.asarray(pose, np.float32), np.asarray(blend, np.float32),
                     np.asarray(flags, np.uint8), float(cfg.fps))
    raw_pose_a = np.asarray(raw_pose, np.float32)
    face = arr.face
    meta["face_pct"] = round(100.0 * float(face.mean()), 2)
    meta["duration_s"] = round(T / cfg.fps, 3)
    if face.mean() < cfg.min_face:
        meta.update(status="skipped", reason=f"face in {meta['face_pct']:.1f} % of frames "
                                             f"(< {100 * cfg.min_face:.0f} %)", bytes={})
        meta["stats"] = {"time_s": {k: round(v, 2) for k, v in timing.items()}}
        R.write_meta(d, meta)
        return meta

    # boxes, neutral, references
    boxes = stable_crop_boxes(raw_pose_a, face, W, H, cfg.fps, zoom=cfg.zoom, y_shift=cfg.y_shift,
                              sigma_center_s=cfg.sigma_center_s, sigma_size_s=cfg.sigma_size_s)
    pad = pad_fraction(boxes, W, H)
    n_idx = neutral_frames(arr.pose, arr.blend, face)
    calib = NeutralCalibration.from_frames(arr.blend[n_idx])
    score = reference_score(arr.pose, arr.blend, calib.neutral)
    valid = face & (pad < 0.01)
    refs = pick_references(score, valid if valid.any() else face, cfg.n_refs, int(round(cfg.ref_gap_s * cfg.fps)))

    # pass 2: crops and reference PNGs
    t0 = time.perf_counter()
    files: dict[str, str] = {"codes": "codes.npz", "crop512": f"crop{cfg.size}.mp4"}
    if cfg.also_256:
        files["crop256"] = "crop256.mp4"
    ref_files = {k: f"ref_{j}.png" for j, k in enumerate(refs)}
    w_main = H264Writer(d / files["crop512"], cfg.fps, crf=cfg.crf, preset=cfg.preset, gop=cfg.gop,
                        threads=cfg.threads)
    w_small = H264Writer(d / "crop256.mp4", cfg.fps, crf=cfg.crf, preset=cfg.preset, gop=cfg.gop,
                         threads=cfg.threads) if cfg.also_256 else None
    n2 = 0
    try:
        for k, si, rgb in ConstantRateReader(job.source, cfg.fps, threads=cfg.threads, max_frames=T):
            crop = crop_square(rgb, boxes[k], cfg.size)
            w_main.write(crop)
            if w_small is not None:
                w_small.write(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
            if k in ref_files:
                rbox = scale_box(boxes[k], cfg.ref_scale)
                side = int(np.clip(round(float(rbox[2])), 256, cfg.ref_max))
                ref = crop_square(rgb, rbox, side)
                p = d / ref_files[k]
                if not cv2.imwrite(str(tmp_path(p)), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError(f"could not write {p}")
                os.replace(tmp_path(p), p)
            n2 += 1
        if n2 != T:
            raise RuntimeError(f"second decode gave {n2} frames, the first {T}")
        w_main.close()
        if w_small is not None:
            w_small.close()
    except BaseException:
        w_main.abort()
        if w_small is not None:
            w_small.abort()
        raise
    timing["crop_s"] = time.perf_counter() - t0

    # audio
    t0 = time.perf_counter()
    has_audio = False
    if info.has_audio:
        spf = cfg.audio_rate / cfg.fps
        x = read_audio(job.source, start_s=reader.t0 or 0.0, n_samples=int(round(T * spf)), rate=cfg.audio_rate)
        if x is not None:
            write_wav(d / "audio16k.wav", x, cfg.audio_rate)
            files["audio"] = "audio16k.wav"
            has_audio = True
    timing["audio_s"] = time.perf_counter() - t0

    # codes
    t0 = time.perf_counter()
    p = d / files["codes"]
    save_npz(tmp_path(p), arr, raw_pose=raw_pose_a, raw_blend=np.asarray(raw_blend, np.float32),
             landmarks=np.stack(lms), matrix=np.stack(mats), crop_box=boxes,
             src_index=np.asarray(src_idx, np.int32), src_size=np.array([W, H], np.int32),
             neutral=calib.neutral.astype(np.float32), neutral_idx=np.asarray(n_idx, np.int32),
             ref_idx=np.asarray(refs, np.int32), crop_size=np.int32(cfg.size))
    os.replace(tmp_path(p), p)
    timing["save_s"] = time.perf_counter() - t0

    # meta (last)
    fp = arr.pose[face]
    jaw = arr.blend[face, ARKIT_INDEX["jawOpen"]]
    sides = boxes[:, 2]
    timing["total_s"] = time.perf_counter() - t_start
    timing["cpu_s"] = time.process_time() - cpu_start
    files_all = dict(files)
    meta.update(
        status="ok", reason="", has_audio=has_audio, files=files_all,
        refs=[{"file": ref_files[k], "frame": int(k), "t_s": round(k / cfg.fps, 3),
               "score": round(float(score[k]), 3)} for k in refs],
        neutral=[round(float(v), 4) for v in calib.neutral],
        stats={
            "crop_side_px": _q(sides), "upscaled_pct": round(100.0 * float((sides < cfg.size).mean()), 2),
            "pad_frames_pct": round(100.0 * float((pad > 0.01).mean()), 2),
            "pad_mean": round(float(pad.mean()), 4),
            "yaw": _q(fp[:, 0]), "pitch": _q(fp[:, 1]), "roll": _q(fp[:, 2]),
            "jaw_open": _q(jaw, (50, 95)),
            "tracker_ms_mean": round(float(np.mean(infer)), 2),
            "source_frames_used": int(len(set(src_idx))),
            "time_s": {k: round(v, 2) for k, v in timing.items()},
            "x_realtime": round((T / cfg.fps) / max(timing["total_s"], 1e-9), 2),
        },
    )
    names = list(files_all.values()) + [ref_files[k] for k in refs]
    meta["bytes"] = {n: (d / n).stat().st_size for n in names}
    R.write_meta(d, meta)
    return meta


# ── worker plumbing ──────────────────────────────────────────────────────────

def _init_worker() -> None:
    """Keep each worker on ~1 core: libraries default to one thread per core,
    which with N workers oversubscribes the machine N times."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.setdefault("GLOG_minloglevel", "2")          # MediaPipe's per-instance INFO lines
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def run_job(args: tuple[ClipJob, PrepareConfig, Optional[TrackerFactory]]) -> dict:
    """process_clip, but never raises: failures become a "failed" meta.json."""
    job, cfg, factory = args
    t0 = time.perf_counter()
    try:
        return process_clip(job, cfg, factory)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:                                 # noqa: BLE001 - record any failure
        meta = _base_meta(job, cfg)
        meta.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500],
                    traceback=traceback.format_exc(limit=6)[-2000:], bytes={},
                    stats={"time_s": {"total_s": round(time.perf_counter() - t0, 2)}})
        try:
            R.clean_partial(job.clip_dir)
            R.write_meta(job.clip_dir, meta)
        except OSError:
            pass
        return meta


def default_workers() -> int:
    n = os.cpu_count() or 4
    return max(1, n - 2) if sys.platform.startswith("linux") else 3


def run_jobs(jobs: list[ClipJob], cfg: PrepareConfig, workers: int,
             tracker_factory: Optional[TrackerFactory] = None,
             on_done: Optional[Callable[[dict], None]] = None) -> list[dict]:
    """Process jobs, inline when workers <= 1, else in a spawn pool. The
    longest files go first so the pool does not end on one long clip."""
    jobs = sorted(jobs, key=lambda j: -Path(j.source).stat().st_size)
    args = [(j, cfg, tracker_factory) for j in jobs]
    out = []
    if workers <= 1 or len(jobs) <= 1:
        _init_worker()
        for a in args:
            m = run_job(a)
            out.append(m)
            if on_done:
                on_done(m)
        return out
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs)), initializer=_init_worker, maxtasksperchild=50) as pool:
        for m in pool.imap_unordered(run_job, args):
            out.append(m)
            if on_done:
                on_done(m)
    return out


# ── reporting: progress, status, dry run ─────────────────────────────────────

def _fmt_dur(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    def __init__(self, total: int) -> None:
        self.total, self.done, self.t0, self.video_s = total, 0, time.perf_counter(), 0.0

    def __call__(self, m: dict) -> None:
        self.done += 1
        el = time.perf_counter() - self.t0
        self.video_s += m.get("frames", 0) / m.get("fps", 25)
        eta = el / self.done * (self.total - self.done)
        st = m.get("stats", {}).get("time_s", {})
        msg = (f"[{self.done}/{self.total}] {m['id']}: {m['status']}"
               f" {m.get('frames', 0)} frames ({m.get('frames', 0) / m.get('fps', 25):.0f} s)"
               f" face {m.get('face_pct', 0):.1f} % in {st.get('total_s', 0):.0f} s"
               f" | {self.video_s / 60:.1f} video-min in {_fmt_dur(el)}, ETA {_fmt_dur(eta)}")
        if m["status"] != "ok":
            msg += f" | {m.get('reason', '')}"
        (log.warning if m["status"] == "failed" else log.info)(msg)


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def status_report(sources: list, out_dir: Path) -> dict:
    by = {"ok": 0, "skipped": 0, "failed": 0, "pending": 0}
    hours = 0.0
    for cid, *_ in sources:
        m = R.read_meta(out_dir / "clips" / cid)
        if m is None or (m.get("status") == "ok" and not R.is_complete(out_dir / "clips" / cid)):
            by["pending"] += 1
        else:
            by[m["status"]] = by.get(m["status"], 0) + 1
            if m["status"] == "ok":
                hours += m.get("frames", 0) / m.get("fps", 25) / 3600
    by["ok_hours"] = round(hours, 3)
    by["out_gb"] = round(dir_bytes(out_dir) / 1e9, 3) if out_dir.is_dir() else 0.0
    return by


def artifacts(cfg: PrepareConfig) -> list[tuple[str, str]]:
    """(name, glob) of each file kind, for the disk estimate."""
    out = [("codes", "codes.npz"), (f"crop{cfg.size}", f"crop{cfg.size}.mp4")]
    if cfg.also_256 and cfg.size != 256:
        out.append(("crop256", "crop256.mp4"))
    return out + [("audio", "audio16k.wav"), ("refs", "ref_*.png"), ("meta", "meta.json")]


def dry_run(sources: list, out_dir: Path, cfg: PrepareConfig, *, hours: Optional[float], n_clips: Optional[int],
            sample_clips: int, sample_seconds: float, workers: int,
            tracker_factory: Optional[TrackerFactory] = None) -> dict:
    """Probe every source, fully process the first `sample_seconds` of a few
    of them into a temp folder, and scale the measured bytes and CPU time to
    the whole set (or to --hours). Deletes the samples afterwards."""
    probes = []
    for cid, p, rel, ident in sources:
        try:
            probes.append((cid, probe(p)))
        except Exception as exc:                                # noqa: BLE001
            log.warning("cannot probe %s: %s", p, exc)
    src_h = sum(pi.duration_s for _, pi in probes) / 3600.0
    src_gb = sum(pi.size_bytes for _, pi in probes) / 1e9
    total_h = hours if hours else src_h
    clips = n_clips or len(probes) or 1
    if not probes:
        raise SystemExit("dry run needs at least one source video to measure (--src)")
    pick = [probes[int(i)] for i in np.linspace(0, len(probes) - 1, min(sample_clips, len(probes)))]
    tmp_out = out_dir / "_dryrun"
    shutil.rmtree(tmp_out, ignore_errors=True)
    scfg = replace(cfg, max_seconds=sample_seconds)
    by_cid = {s[0]: s for s in sources}
    kinds = artifacts(cfg)
    per = {name: 0 for name, _ in kinds}
    video_s, cpu_s, wall_s, n_ok, ref_n = 0.0, 0.0, 0.0, 0, 0
    try:
        for cid, _ in pick:
            _, p, rel, ident = by_cid[cid]
            m = run_job((ClipJob(cid, str(p), rel, str(tmp_out), ident), scfg, tracker_factory))
            log.info("sample %s: %s, %d frames, %.1f s wall", cid, m["status"], m.get("frames", 0),
                     m.get("stats", {}).get("time_s", {}).get("total_s", 0))
            if m["status"] != "ok":
                continue
            n_ok += 1
            d = tmp_out / "clips" / cid
            for name, pat in kinds:
                per[name] += sum(f.stat().st_size for f in d.glob(pat))
            ref_n += len(list(d.glob("ref_*.png")))
            video_s += m["frames"] / m["fps"]
            cpu_s += m["stats"]["time_s"]["cpu_s"]
            wall_s += m["stats"]["time_s"]["total_s"]
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)
    if not n_ok:
        raise SystemExit("no sample clip was processed ok; see the log")
    rows = {}
    for name, _ in kinds:
        if name in ("refs", "meta"):                     # per clip, not per hour
            per_clip = per[name] / n_ok
            rows[name] = {"MB_per_clip": round(per_clip / 1e6, 3), "GB_total": round(per_clip * clips / 1e9, 2)}
        else:
            gb_h = per[name] / video_s * 3600 / 1e9
            rows[name] = {"GB_per_hour": round(gb_h, 3), "GB_total": round(gb_h * total_h, 2)}
    total_gb = sum(r["GB_total"] for r in rows.values())
    s_per_min = wall_s / (video_s / 60)
    est = {
        "sources": len(probes), "source_hours": round(src_h, 3), "source_GB": round(src_gb, 2),
        "source_GB_per_hour": round(src_gb / src_h, 2) if src_h else None,
        "estimate_hours": round(total_h, 3), "estimate_clips": clips, "sampled_clips": n_ok,
        "sampled_video_s": round(video_s, 1), "artifacts": rows, "total_GB": round(total_gb, 2),
        "worker_s_per_video_min": round(s_per_min, 1), "cpu_s_per_video_min": round(cpu_s / (video_s / 60), 1),
        "workers": workers, "estimated_wall_h": round(total_h * 60 * s_per_min / max(workers, 1) / 3600, 2),
        "settings": cfg.settings(),
    }
    return est


def print_dry_run(e: dict) -> None:
    print(f"\nsources: {e['sources']} files, {e['source_hours']:.2f} h, {e['source_GB']:.2f} GB on disk"
          + (f" ({e['source_GB_per_hour']:.2f} GB/h)" if e["source_GB_per_hour"] else ""))
    print(f"measured on {e['sampled_clips']} sample clip(s), {e['sampled_video_s']:.0f} s of video; "
          f"estimate for {e['estimate_hours']:.2f} h in {e['estimate_clips']} clips:")
    print(f"  {'artifact':10s} {'per hour / per clip':>22s} {'total':>10s}")
    for name, r in e["artifacts"].items():
        rate = f"{r['GB_per_hour']:.3f} GB/h" if "GB_per_hour" in r else f"{r['MB_per_clip']:.2f} MB/clip"
        print(f"  {name:10s} {rate:>22s} {r['GB_total']:>8.2f} GB")
    print(f"  {'total':10s} {'':>22s} {e['total_GB']:>8.2f} GB")
    print(f"time: {e['worker_s_per_video_min']:.1f} worker-s per video minute "
          f"(CPU {e['cpu_s_per_video_min']:.1f} s); with {e['workers']} workers about "
          f"{e['estimated_wall_h']:.2f} h wall")


# ── CLI ──────────────────────────────────────────────────────────────────────

def _setup_logging(out_dir: Optional[Path]) -> None:
    log.setLevel(logging.INFO)
    if log.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out_dir / "prepare.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(fh)
    log.propagate = False


def _run_lock(out_dir: Path) -> Optional[Path]:
    """Refuse to start if another prepare is writing to the same --out (POSIX;
    the account is shared). Windows has no safe pid probe, so no lock there."""
    if os.name != "posix":
        return None
    lock = out_dir / "prepare.lock"
    if lock.is_file():
        try:
            pid = int(lock.read_text().split()[0])
            os.kill(pid, 0)
            raise SystemExit(f"another prepare (pid {pid}) is using {out_dir}; stop it or delete {lock}")
        except (ValueError, IndexError, ProcessLookupError):
            pass
        except PermissionError:
            raise SystemExit(f"{lock} belongs to a live process of another user")
    lock.write_text(f"{os.getpid()} {datetime.now().isoformat(timespec='seconds')}\n")
    return lock


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", help="folder(s) of videos (searched recursively) and/or video files")
    ap.add_argument("--out", required=True, help="output folder (clips/, manifest.jsonl, ...)")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes (default: cores - 2 on Linux, 3 elsewhere)")
    ap.add_argument("--limit", type=int, default=0, help="only the first K sources (sorted by clip id)")
    ap.add_argument("--force", action="store_true", help="redo clips that are already complete")
    ap.add_argument("--retry-skipped", action="store_true", help="redo clips skipped for too few faces")
    g = ap.add_argument_group("modes")
    g.add_argument("--dry-run", action="store_true", help="estimate disk and time from a measured sample")
    g.add_argument("--hours", type=float, default=None, help="dry run: scale to this many hours (HDTF: 15.8)")
    g.add_argument("--clips", type=int, default=None, help="dry run: number of clips (for per-clip files)")
    g.add_argument("--sample-clips", type=int, default=2)
    g.add_argument("--sample-seconds", type=float, default=30.0)
    g.add_argument("--status", action="store_true", help="print progress and disk use, process nothing")
    g.add_argument("--manifest-only", action="store_true", help="only rebuild manifest.jsonl and splits.json")
    g.add_argument("--print-done", action="store_true",
                   help="print the source path of every finished (ok or skipped) clip, one per line")
    g = ap.add_argument_group("identities and splits")
    g.add_argument("--identity", default="auto", choices=["auto", "hdtf", "dir", "stem"])
    g.add_argument("--identity-map", help="JSON {clip id or identity: identity} to merge people")
    g.add_argument("--seed", type=int, default=R.DEFAULT_SEED)
    g.add_argument("--split", default="0.9,0.05,0.05", help="train,val,test fractions of identities")
    g.add_argument("--force-test", help="get_hdtf.py selection.json, or a text file of identity keys")
    g = ap.add_argument_group("processing")
    d = PrepareConfig()
    g.add_argument("--fps", type=int, default=d.fps)
    g.add_argument("--min-face", type=float, default=d.min_face, help="min fraction of frames with a face")
    g.add_argument("--size", type=int, default=d.size)
    g.add_argument("--no-256", action="store_true", help="do not write crop256.mp4")
    g.add_argument("--crf", type=int, default=d.crf)
    g.add_argument("--preset", default=d.preset)
    g.add_argument("--gop", type=int, default=d.gop)
    g.add_argument("--zoom", type=float, default=d.zoom)
    g.add_argument("--y-shift", type=float, default=d.y_shift)
    g.add_argument("--refs", type=int, default=d.n_refs)
    g.add_argument("--threads", type=int, default=d.threads, help="decoder/x264 threads per worker")
    g.add_argument("--model", default=None, help="face_landmarker.task")
    return ap


def main(argv: Optional[list[str]] = None, *, tracker_factory: Optional[TrackerFactory] = None) -> int:
    a = build_parser().parse_args(argv)
    out_dir = Path(a.out).expanduser()
    workers = a.workers or default_workers()
    cfg = PrepareConfig(fps=a.fps, min_face=a.min_face, size=a.size, also_256=not a.no_256, crf=a.crf,
                        preset=a.preset, gop=a.gop, zoom=a.zoom, y_shift=a.y_shift, n_refs=a.refs,
                        threads=a.threads, model_path=a.model)
    ratios = [float(x) for x in a.split.split(",")]
    force_test = R.read_force_test(a.force_test) if a.force_test else []
    identity_map = json.loads(Path(a.identity_map).read_text(encoding="utf-8")) if a.identity_map else None
    quiet = a.print_done or a.status
    _setup_logging(None if (quiet or a.dry_run) else out_dir)
    if quiet:
        log.setLevel(logging.WARNING)

    sources = discover(a.src, a.identity) if a.src else []
    if a.limit:
        sources = sources[:a.limit]

    if a.print_done:
        for cid, p, *_ in sources:
            if R.is_complete(out_dir / "clips" / cid):
                print(p)
        return 0
    if a.status:
        print(json.dumps(status_report(sources, out_dir), indent=1))
        return 0
    if a.manifest_only:
        rows = R.build_manifest(out_dir, seed=a.seed, ratios=ratios, force_test=force_test,
                                identity_map=identity_map)
        log.info("manifest: %d rows -> %s", len(rows), out_dir / "manifest.jsonl")
        return 0
    if not sources:
        raise SystemExit("no source videos found (--src)")
    if a.dry_run:
        e = dry_run(sources, out_dir, cfg, hours=a.hours, n_clips=a.clips, sample_clips=a.sample_clips,
                    sample_seconds=a.sample_seconds, workers=workers, tracker_factory=tracker_factory)
        print_dry_run(e)
        out_dir.mkdir(parents=True, exist_ok=True)
        R.atomic_write_text(out_dir / "dry_run.json", json.dumps(e, indent=1))
        return 0

    lock = _run_lock(out_dir)
    try:
        accept = ("ok",) if a.retry_skipped else ("ok", "skipped")
        jobs = [ClipJob(cid, str(p), rel, str(out_dir), ident) for cid, p, rel, ident in sources
                if a.force or not R.is_complete(out_dir / "clips" / cid, accept=accept)]
        log.info("%d sources, %d already done, %d to process with %d workers -> %s",
                 len(sources), len(sources) - len(jobs), len(jobs), workers, out_dir)
        metas = run_jobs(jobs, cfg, workers, tracker_factory, Progress(len(jobs))) if jobs else []
        rows = R.build_manifest(out_dir, seed=a.seed, ratios=ratios, force_test=force_test,
                                identity_map=identity_map)
        by = {s: sum(m["status"] == s for m in metas) for s in ("ok", "skipped", "failed")}
        st = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
        log.info("this run: %s. manifest: %d clips (%s); splits %s", by, len(rows), st["status"],
                 {k: (v["identities"], v["clips"], v["hours"]) for k, v in st["counts"].items()})
        log.info("disk: %s uses %.2f GB", out_dir, dir_bytes(out_dir) / 1e9)
        return 1 if by["failed"] else 0
    finally:
        if lock is not None:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
