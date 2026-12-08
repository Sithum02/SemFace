"""Offline SemFace demo: talking-head clip -> MediaPipe motion code -> packet
round trip (what a receiver really gets) -> GAGAvatar render, written side by
side with the bitrate shown. When ffmpeg has libvvenc, a third panel shows
H.266/VVC at the same bitrate (the equal-rate comparison).

    python tools/demo_video.py data/me.mp4                       # camera | VVC | SemFace
    python tools/demo_video.py data/me.mp4 --no-vvc              # camera | SemFace
    python tools/demo_video.py data/me.mp4 --ref-frame 40        # choose the reference frame yourself
    python tools/demo_video.py --codes outputs/codes/webcam0.npz --ref D:/FYP/FOMM/img/s7.jpg   # drive another face

Writes outputs/demo/<name>.mp4 (with the clip's audio when ffmpeg is found),
<name>.json (bitrates, render speed, reference choice, metrics) and
<name>_sheet.png (a few frames, for a quick look). VVC bitstreams and their
rate cache stay in <name>_work/, so a re-run does not encode again.

Panels:
* camera: the sender's crop (never sent);
* H.266/VVC (with --vvc): the baselines' VVenC low-delay anchor on that same
  crop, at the QP whose whole bitstream (I-frame included) is closest to
  SemFace's total without going below it; 256x256 and 512x512 are tried and
  the better one is shown, upscaled (tools/vvc_anchor.py);
* SemFace: rebuilt at the receiver from one reference image (sent once) and
  the per-frame motion code.
SemFace's total = reference image (JPEG q90, or AVIF q80 with --ref-format avif)
+ 52-byte neutral calibration + motion code
after lossless arithmetic coding (payload only, like codec bitstreams).
--vvc-match steady instead matches the long-call rates: VVC without its
I-frame against SemFace's motion code alone.

Metrics (printed and in the JSON; see tools/compare_metrics.py): PSNR/SSIM
(and LPIPS/DISTS when their weights are on disk) for VVC only, since SemFace's
render is not pixel-aligned with the camera; expression fidelity for both;
ArcFace identity for both when the buffalo_l model is cached.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code import decode, encode  # noqa: E402
from semface.code.calibration import NeutralCalibration, neutral_frames  # noqa: E402
from semface.code.rate import rate_report  # noqa: E402
from semface.code.sequence import CodeArrays, load_npz  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402

PANEL = 512
STUDENT_DEFAULT = ROOT / "weights" / "refiner" / "student_base.pt"   # what the live call renders with
HEADER = 64


# Reference formats for the accounting, with their default quality (the app's
# semface.app.codec.REFERENCE_FORMATS; tools/ref_codecs.py measured them).
REF_QUALITY = {"jpeg": 90, "avif": 80}


# ── enrolment: reference frame and neutral calibration ──────────────────────

def enrolment_window(arr: CodeArrays, t0: float = 0.5, t1: float = 6.0) -> np.ndarray:
    """Face frames between t0 and t1 seconds (the whole clip if none)."""
    t = arr.t_ms / 1000.0
    ok = arr.face & (t >= t0) & (t <= t1)
    if not ok.any():
        ok = arr.face
    if not ok.any():
        raise SystemExit("no face found in the clip")
    return ok


def enrol(arr: CodeArrays) -> tuple[int, NeutralCalibration]:
    """(reference frame index, neutral calibration) from the enrolment window:
    the reference is the most neutral frontal frame; the neutral is the median
    of the most neutral 20 %."""
    idx = neutral_frames(arr.pose, arr.blend, enrolment_window(arr))
    return int(idx[0]), NeutralCalibration.from_frames(arr.blend[idx])


def semface_budget(reference_bytes: int, motion_bytes: int, neutral_bytes: int, n_frames: int,
                   fps: float) -> dict:
    """Everything SemFace's receiver gets for the clip: the reference image and
    the neutral calibration (once) plus the arithmetic-coded motion code. This
    is the budget VVC is matched to (its I-frame counts the same way)."""
    total = int(reference_bytes) + int(motion_bytes) + int(neutral_bytes)
    dur = n_frames / fps
    return {"reference_bytes": int(reference_bytes), "neutral_bytes": int(neutral_bytes),
            "motion_bytes": int(motion_bytes), "bytes": total, "bits": 8 * total, "duration_s": round(dur, 3),
            "kbps": round(8 * total / dur / 1000, 4), "kbps_motion": round(8 * motion_bytes / dur / 1000, 4)}


# ── video io ─────────────────────────────────────────────────────────────────

def read_frame(path: str, index: int) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(path)
    frame = None
    for _ in range(index + 1):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"{path} has fewer than {index + 1} frames")
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def face_crop_box(arr: CodeArrays, width: int, height: int, zoom: float = 2.6) -> tuple[int, int, int]:
    """One fixed square (x0, y0, side) around the median face, for the left panel."""
    p = arr.pose[arr.face] if arr.face.any() else np.zeros((1, 6), np.float32)
    tx, ty, s = np.median(p[:, 3]), np.median(p[:, 4]), np.median(p[:, 5])
    cx, cy = (tx + 1) / 2 * width, (ty + 1) / 2 * height
    face = float(np.exp(s) * height) if arr.face.any() else 0.5 * height
    side = int(min(zoom * face, width, height))
    cy -= 0.12 * side                       # the landmark box is the face; leave room for hair
    x0 = int(np.clip(cx - side / 2, 0, width - side))
    y0 = int(np.clip(cy - side / 2, 0, height - side))
    return x0, y0, side


def crop(rgb: np.ndarray, box: tuple[int, int, int], size: int = PANEL) -> np.ndarray:
    import cv2
    x0, y0, side = box
    return cv2.resize(rgb[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)


def read_crops(path: str, arr: CodeArrays, n: int, npy: Path) -> tuple[np.ndarray, tuple[int, int, int]]:
    """The clip's first n frames as PANEL x PANEL face crops (one fixed box) in a
    .npy memmap: the left panel, VVC's input and the metrics' reference are all
    this same array. On disk, because RAM is shared with other jobs."""
    import cv2
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    box = face_crop_box(arr, w, h)
    out = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n, PANEL, PANEL, 3))
    for i in range(n):
        ok, bgr = cap.read()
        out[i] = crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box) if ok else 0
    cap.release()
    out.flush()
    return out, box


class Mp4Writer:
    def __init__(self, path: Path, fps: float) -> None:
        import av
        self.av, self.path = av, path
        self.container = av.open(str(path), mode="w")
        self.rate = Fraction(fps).limit_denominator(1000)
        self.stream = None

    def write(self, rgb: np.ndarray) -> None:
        if self.stream is None:
            h, w = rgb.shape[:2]
            self.stream = self.container.add_stream("libx264", rate=self.rate)
            self.stream.width, self.stream.height = w - w % 2, h - h % 2
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"crf": "18"}
        rgb = np.ascontiguousarray(rgb[: self.stream.height, : self.stream.width, :3])
        for pkt in self.stream.encode(self.av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.container.mux(pkt)

    def close(self) -> None:
        if self.stream is not None:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        self.container.close()


def find_ffmpeg() -> str | None:
    for c in (os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if c and Path(c).is_file():
            return c
    return None


def mux_audio(video_only: Path, source: str, out: Path) -> bool:
    ff = find_ffmpeg()
    if not ff:
        return False
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(video_only), "-i", source, "-map", "0:v:0",
           "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", str(out)]
    return subprocess.run(cmd).returncode == 0 and out.is_file()


def remove_files(paths: list[Path]) -> None:
    """Delete scratch files (memmaps must be unreferenced first on Windows)."""
    gc.collect()
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError as e:
            print(f"(could not remove {p}: {e})")


# ── drawing ──────────────────────────────────────────────────────────────────

def label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55, color=(255, 255, 255)) -> None:
    import cv2
    # Outline = thickness-1 copies at small offsets. (A thick black pass would use
    # a different glyph advance than the thin white one, and the two drift apart.)
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0), (0, -2), (-2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fit(text: str, scale: float, width: int) -> float:
    """The largest scale <= `scale` at which `text` fits in `width` pixels."""
    import cv2
    w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    return scale if w <= width else scale * width / w


def compose(panels: list[np.ndarray], titles: list[str], header: list[str], footers: list[str]) -> np.ndarray:
    """Panels side by side under a header: a title at each panel's top, an
    optional footer at its bottom, a thin divider between panels."""
    out = np.zeros((HEADER + PANEL, len(panels) * PANEL, 3), np.uint8)
    for k, (img, title, foot) in enumerate(zip(panels, titles, footers)):
        x = k * PANEL
        out[HEADER:, x:x + PANEL] = img[..., :3]
        if k:
            out[HEADER:, x - 1:x + 1] = 90
        label(out, title, (x + 10, HEADER + 24), fit(title, 0.55, PANEL - 20))
        if foot:
            label(out, foot, (x + 10, HEADER + PANEL - 12), fit(foot, 0.5, PANEL - 20))
    for k, line in enumerate(header):
        label(out, line, (10, 24 + 26 * k), fit(line, 0.6 if k == 0 else 0.5, out.shape[1] - 20),
              (120, 220, 255) if k == 0 else (230, 230, 230))
    return out


# ── expression fidelity: re-track the render, compare with the camera ───────

FIDELITY_CHANNELS = ("jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthFunnel", "mouthPucker",
                     "mouthSmileLeft", "mouthSmileRight", "mouthUpperUpLeft", "mouthStretchLeft",
                     "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookOutLeft",
                     "browInnerUp", "browDownLeft")


def fidelity(cam_pose: np.ndarray, cam_blend: np.ndarray, ren_pose: np.ndarray, ren_blend: np.ndarray,
             ok: np.ndarray) -> dict:
    """Per channel: correlation and gain (slope of render on camera) over frames
    where both have a face. Gain 1 and corr 1 = the avatar reproduces the
    expression as MediaPipe sees it. Channels that barely move are skipped."""
    from semface.code.channels import ARKIT_INDEX
    out = {}

    def one(a, b):
        a, b = a[ok], b[ok]
        if len(a) < 10 or a.std() < 0.02:
            return None
        return {"corr": round(float(np.corrcoef(a, b)[0, 1]), 3), "gain": round(float(np.polyfit(a, b, 1)[0]), 3)}

    for k, f in enumerate(("yaw", "pitch", "roll")):
        out[f] = one(cam_pose[:, k], ren_pose[:, k])
    for name in FIDELITY_CHANNELS:
        j = ARKIT_INDEX[name]
        out[name] = one(cam_blend[:, j], ren_blend[:, j])
    return {k: v for k, v in out.items() if v is not None}


def retrack(frames: np.ndarray, skip: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MediaPipe (image mode, no smoothing) on decoded frames: (pose, blend, face)."""
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    n = len(frames)
    pose, blend, face = np.zeros((n, 6), np.float32), np.zeros((n, 52), np.float32), np.zeros(n, bool)
    with MediaPipeTracker(mode="image", smoothing=False) as tr:
        for i in range(n):
            if skip is not None and skip[i]:
                continue
            c = tr.track(np.ascontiguousarray(frames[i]), 0)
            if not c.no_face:
                pose[i], blend[i], face[i] = c.pose, c.blend, True
    return pose, blend, face


def default_map() -> Path | None:
    from semface.render.gagavatar import _default_map
    return _default_map()


# ── the receiver: build the avatar, render every received code ───────────────

def render_all(args: argparse.Namespace, received: list[SemanticCode], ref: np.ndarray, npy: str) -> dict:
    """Build the avatar from `ref`, render every code into the .npy memmap at
    `npy` and re-track each render (fidelity, identity landmarks). Returns the
    timings, the reference's coded size (--ref-format) and the re-tracked values.

    The demo runs this in a child process when VVC follows, so the CUDA context
    (and the shared GPU's memory) is gone before the minutes of CPU-only VVC
    encoding start."""
    import cv2
    from PIL import Image

    from semface.render import get_renderer
    from tools.compare_metrics import five_points

    kw = {}
    if args.renderer == "gagavatar":
        kw = {"fp16": not args.fp32}
        m = Path(args.map) if args.map else default_map()
        if m:
            kw["arkit_map"] = m
        if args.refiner and args.refiner != "teacher":
            kw["refiner_ckpt"] = Path(args.refiner)
    renderer = get_renderer(args.renderer, **kw)
    t0 = time.perf_counter()
    avatar = renderer.build([ref])
    build_s = time.perf_counter() - t0
    buf = io.BytesIO()
    ref_fmt = getattr(args, "ref_format", "jpeg")
    ref_q = getattr(args, "ref_quality", None) or REF_QUALITY[ref_fmt]
    Image.fromarray(avatar.reference).save(buf, format=ref_fmt.upper(), quality=ref_q,
                                           **({"speed": 6} if ref_fmt == "avif" else {}))
    gpu = "CPU"
    if args.renderer != "stub":
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace("GeForce ", "")
        except ImportError:
            pass
    print(f"avatar built in {build_s:.1f} s; reference {avatar.reference.shape[1]}x{avatar.reference.shape[0]}"
          f" {ref_fmt.upper()} q{ref_q} = {buf.tell() / 1024:.1f} KB, sent once; map: {getattr(renderer, 'mapping_source', '-')}",
          flush=True)

    n = len(received)
    frames = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n, PANEL, PANEL, 3))
    tracker = None
    if not args.no_fidelity:
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        tracker = MediaPipeTracker(mode="image", smoothing=False)
    pose, blend = np.zeros((n, 6), np.float32), np.zeros((n, 52), np.float32)
    face, kps = np.zeros(n, bool), np.zeros((n, 5, 2), np.float32)
    times = []
    for i, code in enumerate(received):
        t = time.perf_counter()
        img = renderer.render(avatar, code)
        times.append((time.perf_counter() - t) * 1000)
        if img.shape[0] != PANEL:
            img = cv2.resize(img, (PANEL, PANEL))
        frames[i] = img[..., :3]
        if tracker is not None and not code.no_face:
            res = tracker.process(np.ascontiguousarray(img[..., :3]), 0)
            if not res.code.no_face:
                pose[i], blend[i], face[i] = res.code.pose, res.code.blend, True
                kps[i] = five_points(res.landmarks, PANEL, PANEL)
        if i % 50 == 0:
            print(f"  frame {i}/{n}  {np.mean(times[-25:]):.1f} ms/frame", flush=True)
    frames.flush()
    del frames
    if tracker is not None:
        tracker.close()
    return {"reference_bytes": buf.tell(), "reference_shape": list(avatar.reference.shape),
            "static_left": cv2.resize(avatar.reference, (PANEL, PANEL)), "build_s": build_s, "gpu": gpu,
            "mapping_source": getattr(renderer, "mapping_source", None), "times": times,
            "pose": pose, "blend": blend, "face": face, "kps": kps}


def run_in_child(fn, *a):
    """fn(*a) in a fresh process; its CUDA context dies with it."""
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(1) as pool:
        return pool.apply(fn, a)


# ── the equal-rate VVC anchor ────────────────────────────────────────────────

def pick_vvc(points: list[dict]) -> tuple[int, str]:
    """Index of the better VVC size and the metric that decided: DISTS, then
    LPIPS (the JVET GFVC primary metrics), else PSNR-Y, all at display size."""
    for key, best in (("dists", min), ("lpips_alex", min), ("psnr_y", max)):
        vals = [p["metrics"].get(key) for p in points]
        if all(v is not None for v in vals):
            return vals.index(best(vals)), key
    return 0, "first"


def run_vvc(camera: np.ndarray, arr: CodeArrays, target_bits: int, args: argparse.Namespace, ffmpeg: str,
            work: Path, signature: str, n_show: int) -> tuple[list[dict], dict[int, np.ndarray], dict[str, str]]:
    """Encode the camera crop at every --vvc-sizes size at SemFace's rate;
    decode, score (pixel metrics vs the camera crop over the whole clip;
    expression fidelity over the first n_show frames, the ones SemFace renders,
    so the two codecs are scored on the same frames)."""
    from tools.compare_metrics import perceptual_groups, pixel_metrics
    from tools.vvc_anchor import VvcAnchor
    perceptual, skipped = perceptual_groups()
    count = "total" if args.vvc_match == "total" else "inter"
    points, shown = [], {}
    for size in args.vvc_sizes:
        anchor = VvcAnchor(camera, size, arr.fps, work, ffmpeg, signature, jobs=args.vvc_jobs)
        print(f"VVC {size}x{size}: QP search for {target_bits / 8192:.1f} KB ({args.vvc_match}) ...", flush=True)
        t0 = time.perf_counter()
        m, probe = anchor.match(target_bits, args.vvc_preset, count=count)
        rec = anchor.record(m.qp, args.vvc_preset)
        dec = anchor.decode(m.qp, args.vvc_preset)
        psnr_native = anchor.psnr_y_native(dec)
        disp = anchor.display_frames(dec, PANEL, work / f"vvc{size}_display.npy")
        del dec
        anchor.cleanup()
        search_s = time.perf_counter() - t0
        metrics = pixel_metrics(camera, disp, ["psnr", "ssim", *perceptual])
        pose, blend, face = retrack(disp[:n_show])
        cam_face = arr.face[:n_show]
        fid = fidelity(arr.pose[:n_show], arr.blend[:n_show], pose, blend, cam_face & face)
        points.append({
            "size": size, "qp": m.qp, "preset": args.vvc_preset, "count": count,
            "bytes_payload": rec["bytes_payload"], "bytes_file": rec["bytes_file"],
            "bytes_intra": rec["bytes_intra"], "bytes_inter": rec["bytes_inter"],
            "kbps": rec["kbps"], "kbps_file": rec["kbps_file"], "kbps_inter": rec["kbps_inter"],
            "n_keyframes": rec["n_keyframes"], "matched_bits": m.bits, "target_bits": target_bits,
            "floor": m.floor, "under": m.under, "tried": m.tried, "probe_tried": probe.tried if probe else None,
            "search_s": round(search_s, 1), "bitstream": str(work / rec["bitstream"]),
            "metrics": metrics, "psnr_y_native": round(psnr_native, 3),
            "face_found": round(float(face[cam_face].mean()) if cam_face.any() else 0.0, 3),
            "fidelity": fid,
        })
        shown[size] = disp
        print(f"  -> QP {m.qp}: {rec['kbps']:.2f} kbps ({rec['bytes_payload']} B; I-frame {rec['bytes_intra']} B"
              f" + {rec['kbps_inter']:.2f} kbps P/B){'  [VVC floor: max QP]' if m.floor else ''}; "
              + ", ".join(f"{k} {v:.4g}" for k, v in metrics.items() if k in
                          ("psnr_y", "psnr_rgb", "ssim_y", "lpips_alex", "dists"))
              + f"; PSNR-Y at {size}x{size} {psnr_native:.2f} dB  ({search_s:.0f} s)", flush=True)
    return points, shown, skipped


def identity(camera: np.ndarray, cam_face: np.ndarray, tests: dict[str, tuple[np.ndarray, np.ndarray | None,
             np.ndarray | None]], k: int = 25) -> dict:
    """Mean ArcFace cosine between the camera face and each test's face on k
    frames spread over the clip. tests: name -> (frames, own five points or
    None, frames with a usable face or None). Pixel-aligned tests (VVC) reuse
    the camera's alignment, as the baselines' CSIM does; SemFace's render is
    aligned by its own landmarks."""
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from tools.compare_metrics import ArcFace, five_points
    net = ArcFace()
    valid = cam_face.copy()
    for _, kps, ok in tests.values():
        if ok is not None:
            valid &= ok
    idx = np.flatnonzero(valid)
    idx = idx[np.linspace(0, len(idx) - 1, min(k, len(idx))).astype(int)] if len(idx) else idx
    sims: dict[str, list[float]] = {name: [] for name in tests}
    with MediaPipeTracker(mode="image", smoothing=False) as tr:
        for i in idx:
            res = tr.process(np.ascontiguousarray(camera[i]), 0)
            if res.code.no_face:
                continue
            kc = five_points(res.landmarks, PANEL, PANEL)
            e = net.embed(camera[i], kc)
            for name, (frames, kps, _) in tests.items():
                sims[name].append(float(e @ net.embed(frames[i], kc if kps is None else kps[i])))
    return {name: {"csim": round(float(np.mean(v)), 4) if v else None, "frames": len(v)} for name, v in sims.items()}


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="talking-head clip (the sender's camera)")
    ap.add_argument("--codes", help="use these codes (.npz from extract_code.py) instead of tracking a clip")
    ap.add_argument("--ref", help="reference image (default: a neutral frame picked from the clip)")
    ap.add_argument("--ref-frame", type=int, default=None, help="use this frame of the clip as the reference")
    ap.add_argument("--ref-format", choices=sorted(REF_QUALITY), default="jpeg",
                    help="format the reference is counted in (avif: ~45 %% smaller at JPEG q90's SSIM)")
    ap.add_argument("--ref-quality", type=int, default=None, help="default: JPEG 90, AVIF 80")
    ap.add_argument("--renderer", default="gagavatar", choices=["gagavatar", "stub"])
    ap.add_argument("--fp32", action="store_true", help="refiner in fp32 (default fp16)")
    ap.add_argument("--refiner", default=str(STUDENT_DEFAULT) if STUDENT_DEFAULT.is_file() else "teacher",
                    help="the refiner: a distilled student .pt, or 'teacher' for GAGAvatar's own StyleUNet "
                         "(~80 ms/frame on the RTX 2050). Default: the student the live call uses, so the "
                         "video's fps label is the call's")
    ap.add_argument("--map", default=None, help="ARKit->FLAME map (default: our fitted map, else PeizhiYan's)")
    ap.add_argument("--no-calib", action="store_true", help="send absolute blendshapes (no neutral calibration)")
    ap.add_argument("--blend-bits", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--render-frames", type=int, default=0,
                    help="render and show only the first N frames (short GPU use); unlike --max-frames, the "
                         "bitrates and the VVC encode still cover the whole clip")
    ap.add_argument("--retrack", action="store_true", help="track the clip again even if codes exist")
    ap.add_argument("--no-fidelity", action="store_true", help="skip re-tracking the render (fidelity table)")
    ap.add_argument("--vvc", action=argparse.BooleanOptionalAction, default=None,
                    help="add an H.266/VVC panel at SemFace's bitrate (default: on when a clip is given and "
                         "ffmpeg has libvvenc; set $env:FFMPEG)")
    ap.add_argument("--vvc-sizes", type=int, nargs="+", default=[256, 512],
                    help="VVC coded sizes to try; the better one is shown, upscaled (default: 256 512)")
    ap.add_argument("--vvc-preset", default="slower", help="VVenC preset of the shown encode (baselines: slower)")
    ap.add_argument("--vvc-match", choices=["total", "steady"], default="total",
                    help="total: VVC's whole bitstream vs everything SemFace sends (default); steady: VVC "
                         "without its I-frame vs SemFace's motion code alone (the long-call rates)")
    ap.add_argument("--vvc-jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 4)),
                    help="VVenC encodes run in parallel during the QP search")
    ap.add_argument("--out", help="output .mp4 (default outputs/demo/<name>.mp4)")
    args = ap.parse_args(argv)
    if not args.video and not args.codes:
        ap.error("give a video, or --codes with --ref")
    if not args.video and not args.ref:
        ap.error("--codes without a video needs --ref")

    from tools.vvc_anchor import vvc_available
    ffmpeg = find_ffmpeg()
    use_vvc = args.vvc
    if use_vvc is None:
        use_vvc = bool(args.video) and vvc_available(ffmpeg)
    elif use_vvc and not args.video:
        ap.error("--vvc encodes the camera clip: give a video")
    elif use_vvc and not vvc_available(ffmpeg):
        ap.error("--vvc needs an ffmpeg with libvvenc: set $env:FFMPEG to it")

    from PIL import Image

    # 1. codes
    if args.codes:
        npz = Path(args.codes)
    else:
        npz = ROOT / "outputs" / "codes" / f"{Path(args.video).stem}.npz"
        if args.retrack or not npz.is_file():
            from tools.extract_code import main as extract
            print(f"tracking {args.video} ...")
            if extract([args.video, "--out", str(npz)]) != 0:
                return 1
    arr = load_npz(npz)
    if args.max_frames:
        arr = CodeArrays(arr.t_ms[:args.max_frames], arr.pose[:args.max_frames], arr.blend[:args.max_frames],
                         arr.flags[:args.max_frames], arr.fps)

    # 2. enrolment (sender side): reference frame + neutral calibration
    best, calib = enrol(arr)
    if args.no_calib:
        calib = NeutralCalibration.identity()
    sent = CodeArrays(arr.t_ms, arr.pose, np.where(arr.face[:, None], calib.apply(arr.blend), arr.blend),
                      arr.flags, arr.fps)
    rep = rate_report(sent, blend_bits=args.blend_bits)
    kbps, raw_kbps = rep["arithmetic_kbps"], rep["raw_kbps"]
    print(f"{len(arr)} codes at {arr.fps:.2f} fps: {kbps:.2f} kbps arithmetic coded (raw packets {raw_kbps:.2f})"
          f"{'' if args.no_calib else '; neutral-calibrated'}")

    # 3. what the receiver gets: every code through the real packet format
    received: list[SemanticCode] = []
    for i, c in enumerate(sent.codes()):
        _, rc = decode(encode(c, i, blend_bits=args.blend_bits))
        received.append(rc)
    n = len(received)
    n_show = min(args.render_frames, n) if args.render_frames > 0 else n     # rendered, shown and scored

    # 4. reference
    ref_index = None
    if args.ref:
        from semface.render.base import load_rgb
        ref = load_rgb(args.ref)
    else:
        ref_index = args.ref_frame if args.ref_frame is not None else best
        ref = read_frame(args.video, ref_index)
        print(f"reference: frame {ref_index} ({arr.t_ms[ref_index] / 1000:.2f} s)")

    # 5. outputs, and the camera crop (left panel, VVC input, metric reference)
    name = Path(args.video).stem if args.video else f"{npz.stem}_on_{Path(args.ref).stem}"
    name += "_nocalib" if args.no_calib else ""
    out = Path(args.out) if args.out else ROOT / "outputs" / "demo" / f"{name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.with_name(out.stem + "_work")
    work.mkdir(exist_ok=True)
    scratch = [work / "render.npy"]
    camera, box = None, None
    if args.video:
        camera, box = read_crops(args.video, arr, n, work / "camera.npy")
        scratch.append(work / "camera.npy")

    # 6. receiver: avatar + render (GPU), in a child process when VVC follows
    isolate = use_vvc and args.renderer != "stub"
    r = (run_in_child if isolate else (lambda f, *a: f(*a)))(render_all, args, received[:n_show], ref,
                                                             str(work / "render.npy"))
    render = np.load(work / "render.npy", mmap_mode="r")
    times, ref_kb, gpu = r["times"], r["reference_bytes"] / 1024, r["gpu"]
    gc.collect()                                    # in-process renders: drop the model before VVC
    budget = semface_budget(r["reference_bytes"], rep["arithmetic_bytes"],
                            0 if args.no_calib else len(calib.to_bytes()), n, arr.fps)
    print(f"SemFace total: {budget['kbps']:.2f} kbps = {ref_kb:.1f} KB reference + {budget['neutral_bytes']} B "
          f"neutral + {budget['motion_bytes']} B motion ({kbps:.2f} kbps) over {budget['duration_s']:.1f} s")

    # 7. H.266/VVC at the same rate (CPU)
    points, vvc_frames, vvc, skipped = [], {}, None, {}
    if use_vvc:
        target = budget["bits"] if args.vvc_match == "total" else 8 * budget["motion_bytes"]
        sig = f"{Path(args.video).resolve()}|{os.path.getsize(args.video)}|{box}"
        points, vvc_frames, skipped = run_vvc(camera, arr, target, args, ffmpeg, work, sig, n_show)
        k, chosen_by = pick_vvc(points)
        vvc = points[k]
        scratch += [work / f"vvc{s}_display.npy" for s in vvc_frames]
        print(f"shown: VVC {vvc['size']}x{vvc['size']} QP {vvc['qp']} (better {chosen_by})")
        for g, why in skipped.items():
            print(f"(no {g}: {why})")

    # 8. identity (ArcFace) when the model is cached
    ident = None
    if camera is not None and not args.no_fidelity:
        from tools.compare_metrics import ARCFACE_ONNX, ArcFace
        if ArcFace.available():
            ident = identity(camera, arr.face[:n_show],    # (no local dict: it would keep the memmaps open)
                             {**{f"vvc{p['size']}": (vvc_frames[p["size"]], None, None) for p in points},
                              "semface": (render, r["kps"], r["face"])})
            print("identity (ArcFace cosine to the camera face): "
                  + ", ".join(f"{k} {v['csim']:.3f}" for k, v in ident.items() if v["csim"] is not None))
        else:
            print(f"(no identity score: {ARCFACE_ONNX} not found)")

    # 9. compose and write
    three = vvc is not None
    dur = budget["duration_s"]
    if three:
        vframes = vvc_frames[vvc["size"]]
        floor = " (its lowest rate: max QP)" if vvc["floor"] else ""
        if args.vvc_match == "total":
            line0 = (f"Same bitrate, whole {dur:.1f} s clip: H.266/VVC {vvc['kbps']:.1f} kbps{floor} vs SemFace "
                     f"{budget['kbps']:.1f} kbps (all bytes the receiver needs; first frame / reference included)")
        else:
            line0 = (f"Same steady-state bitrate: H.266/VVC P/B frames {vvc['kbps_inter']:.2f} kbps{floor} vs "
                     f"SemFace motion code {kbps:.2f} kbps (one-time I-frame / reference not counted)")
        header = [line0,
                  f"SemFace = {ref_kb:.0f} KB reference once + {kbps:.2f} kbps motion code | VVC = "
                  f"{vvc['bytes_intra'] / 1024:.1f} KB I-frame + {vvc['kbps_inter']:.2f} kbps P/B frames, QP {vvc['qp']}"
                  f" | GAGAvatar{' fp16' if not args.fp32 else ''} on {gpu}"]
        shown_kbps = (vvc["kbps"], budget["kbps"]) if args.vvc_match == "total" else (vvc["kbps_inter"], kbps)
        titles = ["camera (not sent)", f"H.266/VVC: {shown_kbps[0]:.1f} kbps",
                  f"SemFace: {shown_kbps[1]:.1f} kbps"]
        vvc_foot = (f"VVenC {vvc['preset']} low delay, QP {vvc['qp']}, {vvc['size']}x{vvc['size']}"
                    + (" upscaled" if vvc["size"] < PANEL else ""))
    else:
        header = [f"SemFace motion code: {kbps:.1f} kbps (lossless arithmetic coded; raw packets {raw_kbps:.1f} kbps)",
                  f"+ one {ref_kb:.0f} KB reference image at call start | renderer {args.renderer}"
                  f"{' fp16' if args.renderer == 'gagavatar' and not args.fp32 else ''} on {gpu}"]
    tmp = out.with_name(out.stem + "_noaudio.mp4")
    writer = Mp4Writer(tmp if args.video else out, arr.fps)
    sheet = []
    pick = set(np.linspace(0, n_show - 1, 6).astype(int).tolist())
    for i, code in enumerate(received[:n_show]):
        # running mean of the last 25 renders; frame 0 is the CUDA warm-up (~1.6 s), so it is
        # left out, and the first frame shows the mean of the frames that follow instead
        ms = float(np.mean(times[max(1, i - 24):i + 1] or times[1:26] or times))
        foot = f"render {ms:5.1f} ms ({1000 / ms:4.1f} fps)" + ("   NO FACE" if code.no_face else "")
        left = camera[i] if camera is not None else r["static_left"]
        if three:
            frame = compose([left, vframes[i], render[i]], titles, header,
                            [f"t {code.t_ms / 1000:5.2f} s", vvc_foot, foot])
        else:
            frame = compose([left, render[i]],
                            ["camera (not sent)" if camera is not None else "reference (sent once)",
                             "receiver: rebuilt from the code"],
                            header, ["", f"t {code.t_ms / 1000:5.2f} s   " + foot])
        writer.write(frame)
        if i in pick:
            sheet.append(frame)
    left = None                                     # a memmap view: release it before cleanup
    writer.close()
    if args.video:
        if mux_audio(tmp, args.video, out):
            tmp.unlink()
        else:
            tmp.replace(out)
            print("(no audio added: ffmpeg not found or the clip has none; set $env:FFMPEG)")
    sheet_path = out.with_name(out.stem + "_sheet.png")
    rows = sheet if three else [np.concatenate(sheet[k:k + 2], 1) for k in range(0, len(sheet) - 1, 2)]
    Image.fromarray(np.concatenate(rows, 0)).save(sheet_path)

    # 10. fidelity table and summary
    fid = {}
    if not args.no_fidelity:
        from tools.compare_metrics import fidelity_summary, fidelity_table
        # camera side: the absolute (uncalibrated) code the sender's tracker saw
        fid = fidelity(arr.pose[:n_show], arr.blend[:n_show], r["pose"], r["blend"], arr.face[:n_show] & r["face"])
        cols = {f"VVC {p['size']} QP{p['qp']}" + ("*" if p is vvc else ""): p["fidelity"] for p in points}
        cols["SemFace"] = fid
        print("expression fidelity (MediaPipe on the camera vs on the decoded frames; corr / gain, 1 / 1 = perfect)"
              + ("; * = VVC shown" if points else "") + ":")
        print(fidelity_table(cols))
        for p in points:
            p["fidelity_summary"] = fidelity_summary(p["fidelity"])
    t = np.array(times[5:] if len(times) > 10 else times)
    summary = {
        "video": args.video, "codes": str(npz), "reference": args.ref or f"frame {ref_index}",
        "frames": n, "rendered_frames": n_show, "fps": arr.fps, "renderer": args.renderer, "refiner": args.refiner, "fp16": not args.fp32,
        "gpu": gpu, "arkit_map": r["mapping_source"],
        "kbps_arithmetic": kbps, "kbps_raw_packets": raw_kbps, "kbps_entropy_estimate": rep["entropy_kbps"],
        "reference_jpeg_kb": round(ref_kb, 1), "reference_format": args.ref_format, "build_s": round(r["build_s"], 2),
        "neutral_calibration": None if args.no_calib else [round(float(v), 3) for v in calib.neutral],
        "render_ms_mean": round(float(t.mean()), 2), "render_fps": round(1000 / float(t.mean()), 2),
        "no_face_frames": int((~arr.face).sum()), "out": str(out), "sheet": str(sheet_path),
        "fidelity": fid, "semface_total": budget,
    }
    if fid:
        from tools.compare_metrics import fidelity_summary
        summary["fidelity_summary"] = fidelity_summary(fid)
    if use_vvc:
        summary["vvc"] = {
            "match": args.vvc_match, "shown_size": vvc["size"], "selected_by": chosen_by,
            "crop_box": list(box), "perceptual_metrics_skipped": skipped,
            "note": "pixel metrics are VVC vs the camera crop at 512x512 (VVC upscaled); SemFace has none "
                    "because GAGAvatar re-frames the head on a black background (not pixel-aligned)",
            "points": points,
        }
    if ident is not None:
        summary["identity_arcface"] = ident
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    del render, camera, vvc_frames
    if three:
        del vframes
    remove_files(scratch)
    print(f"wrote {out}\n      {sheet_path}\nrender {summary['render_ms_mean']} ms/frame "
          f"({summary['render_fps']} fps); motion {kbps:.2f} kbps + reference {ref_kb:.1f} KB once"
          f" = {budget['kbps']:.2f} kbps over the clip")
    if vvc is not None:
        for p in points:
            m = p["metrics"]
            print(f"VVC {p['size']}x{p['size']} QP {p['qp']}{'*' if p is vvc else ''}: {p['kbps']:.2f} kbps "
                  f"(I-frame {p['bytes_intra']} B), PSNR-Y {m.get('psnr_y', float('nan')):.2f} dB, "
                  f"SSIM-Y {m.get('ssim_y', float('nan')):.3f}"
                  + (f", LPIPS {m['lpips_alex']:.3f}" if "lpips_alex" in m else "")
                  + (f", DISTS {m['dists']:.3f}" if "dists" in m else "")
                  + f"; face found in {100 * p['face_found']:.0f} % of frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
