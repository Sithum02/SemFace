"""Make face-centred square test clips (JVET-like: 256x256 and 512x512, 25 fps).

For each input video:
  1. choose ONE crop window for the whole clip (no tracking, like JVET/HDTF crops):
     --box x,y,w,h  >  entry in --boxes-json  >  face detector (median face box over
     the first --detect-frames frames; mediapipe or OpenCV Haar if installed)  >  centre;
  2. resample to --fps, crop, scale (lanczos) to each --sizes, keep --frames frames;
  3. convert RGB -> YUV 4:2:0 (BT.601 limited range, in numpy) and write <name>.y4m;
  4. keep the RGB frames before chroma subsampling as <name>_rgb444.npz (lossless),
     and optionally PNGs (--png);
  5. add the clip to manifest.json (paths relative to the manifest).

Usage:
  python -m baselines.prepare_clips --inputs data/hdtf/raw/*.mp4 \
      --boxes-json data/hdtf/boxes.json --out outputs/baselines/clips --sizes 256 512
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.common import (DEFAULT_OUT, find_ffmpeg, find_ffprobe, load_json, log, rgb_to_yuv420,
                              run, save_json, write_y4m)

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".y4m", ".m4v"}


# ------------------------------------------------------------------ probing

def probe_size(ffprobe: str, path: Path) -> tuple[int, int]:
    """Displayed width/height (accounts for 90-degree rotation metadata)."""
    out = run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)]).stdout
    s = json.loads(out)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    return (h, w) if abs(rot) % 180 == 90 else (w, h)


def read_frames(ffmpeg: str, path: Path, vf: str, w: int, h: int, n: int, start: float) -> np.ndarray:
    """Decode up to n frames through filter chain `vf` into (T,h,w,3) uint8 RGB."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path), "-an", "-vf", vf, "-frames:v", str(n), "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
    fsize = w * h * 3
    t = len(proc.stdout) // fsize
    return np.frombuffer(proc.stdout[: t * fsize], np.uint8).reshape(t, h, w, 3)


# ---------------------------------------------------------------- detectors

def _detector(kind: str):
    """Return (name, fn(rgb)->list of (x,y,w,h)) for the first available detector."""
    order = ["mediapipe", "opencv"] if kind == "auto" else [kind]
    for k in order:
        if k == "mediapipe":
            try:
                import mediapipe as mp
                fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

                def det_mp(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
                    h, w = rgb.shape[:2]
                    res = fd.process(np.ascontiguousarray(rgb))
                    boxes = []
                    for d in res.detections or []:
                        b = d.location_data.relative_bounding_box
                        boxes.append((b.xmin * w, b.ymin * h, b.width * w, b.height * h))
                    return boxes
                return "mediapipe", det_mp
            except Exception as e:  # missing package or legacy API removed
                if kind != "auto":
                    raise SystemExit(f"mediapipe detector unavailable: {e}")
        if k == "opencv":
            try:
                import cv2
                cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

                def det_cv(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    m = max(24, min(gray.shape) // 10)
                    faces = cc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(m, m))
                    return [tuple(map(float, f)) for f in faces]
                return "opencv-haar", det_cv
            except Exception as e:
                if kind != "auto":
                    raise SystemExit(f"OpenCV detector unavailable: {e}")
    return None, None


def detect_face_box(ffmpeg: str, src: Path, W: int, H: int, fps: float, start: float,
                    n_frames: int, kind: str) -> tuple[list[float] | None, str]:
    """Median face box (x,y,w,h in source pixels) over sampled early frames."""
    name, det = _detector(kind)
    if det is None:
        return None, "none"
    scale = min(1.0, 640 / max(W, H))
    dw, dh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    frames = read_frames(ffmpeg, src, f"fps={fps},scale={dw}:{dh}", dw, dh, n_frames, start)
    boxes = []
    for f in frames[:: max(1, len(frames) // 10)]:        # about 10 samples
        found = det(f)
        if found:
            x, y, w, h = max(found, key=lambda b: b[2] * b[3])  # largest face
            boxes.append((x / dw * W, y / dh * H, w / dw * W, h / dh * H))
    if not boxes:
        return None, name
    return [float(v) for v in np.median(np.array(boxes), axis=0)], name


def crop_from_face(face: list[float], W: int, H: int, scale: float, shift_y: float) -> list[int]:
    """Square crop window around a face box, kept inside the frame."""
    x, y, w, h = face
    side = min(scale * max(w, h), W, H)
    cx, cy = x + w / 2, y + h / 2 + shift_y * h
    return _square_in_frame(cx, cy, side, W, H)


def _square_in_frame(cx: float, cy: float, side: float, W: int, H: int) -> list[int]:
    side = int(min(side, W, H)) // 2 * 2
    x0 = int(round(min(max(cx - side / 2, 0), W - side))) // 2 * 2
    y0 = int(round(min(max(cy - side / 2, 0), H - side))) // 2 * 2
    return [x0, y0, side, side]


def box_from_given(box: list[float], W: int, H: int, ref_height: float | None) -> list[int]:
    """A given crop window (optionally defined at another resolution), made square and in-frame."""
    x, y, w, h = map(float, box)
    if ref_height and abs(ref_height - H) > 1:
        s = H / ref_height
        x, y, w, h = x * s, y * s, w * s, h * s
    return _square_in_frame(x + w / 2, y + h / 2, max(w, h), W, H)


# -------------------------------------------------------------------- main

def seq_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", path.stem)


def expand_inputs(items: list[str]) -> list[Path]:
    out: list[Path] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in VIDEO_EXT)
        elif any(ch in it for ch in "*?["):
            out += sorted(Path(g) for g in glob.glob(it))
        else:
            out.append(p)
    return out


def save_preview(path: Path, ffmpeg: str, src: Path, W: int, H: int, fps: float, start: float,
                 crop: list[int], face: list[float] | None) -> None:
    """First frame with the crop (green) and face box (red) drawn; needs Pillow."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    scale = min(1.0, 640 / max(W, H))
    dw, dh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    fr = read_frames(ffmpeg, src, f"fps={fps},scale={dw}:{dh}", dw, dh, 1, start)
    if not len(fr):
        return
    im = Image.fromarray(fr[0])
    d = ImageDraw.Draw(im)
    sx, sy = dw / W, dh / H
    x, y, s, _ = crop
    d.rectangle([x * sx, y * sy, (x + s) * sx, (y + s) * sy], outline=(0, 255, 0), width=3)
    if face:
        fx, fy, fw, fh = face
        d.rectangle([fx * sx, fy * sy, (fx + fw) * sx, (fy + fh) * sy], outline=(255, 0, 0), width=2)
    im.save(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="video files, folders or globs")
    ap.add_argument("--out", default=str(DEFAULT_OUT / "clips"), help="output folder (manifest.json goes here)")
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--min-frames", type=int, default=50, help="skip inputs shorter than this")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds (all inputs)")
    ap.add_argument("--box", help="crop window x,y,w,h in source pixels (all inputs)")
    ap.add_argument("--boxes-json", help='{"seq": {"box": [x,y,w,h], "ref_height": 720, "start_s": 0}} '
                                         'or {"seq": {"face_box": [...]}} or {"seq": [x,y,w,h]}')
    ap.add_argument("--detector", default="auto", choices=["auto", "mediapipe", "opencv", "center"])
    ap.add_argument("--detect-frames", type=int, default=50)
    ap.add_argument("--crop-scale", type=float, default=1.9, help="crop side = scale x face box side")
    ap.add_argument("--shift-y", type=float, default=0.0, help="move the crop centre down by this x face height")
    ap.add_argument("--png", action="store_true", help="also write lossless PNG reference frames")
    ap.add_argument("--no-rgb444", action="store_true", help="do not keep the RGB 4:4:4 .npz")
    ap.add_argument("--ffmpeg", help="ffmpeg path (else $FFMPEG, else PATH)")
    a = ap.parse_args(argv)

    ffmpeg = find_ffmpeg(a.ffmpeg)
    ffprobe = find_ffprobe(ffmpeg)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    manifest = load_json(man_path) if man_path.is_file() else {"clips": []}
    manifest.update({
        "protocol": "SemFace baselines v1 (JVET-AJ2035-like: 256/512 square face crops, 25 fps, low delay)",
        "colour": "YUV 4:2:0 8-bit, BT.601 limited range, centre-sited chroma (Y4M C420jpeg); "
                  "RGB<->YUV done by baselines/common.py",
        "fps": a.fps, "frames": a.frames, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    boxes = load_json(a.boxes_json) if a.boxes_json else {}

    for src in expand_inputs(a.inputs):
        if not src.is_file():
            log(f"missing input {src}")
            continue
        seq = seq_name(src)
        W, H = probe_size(ffprobe, src)
        entry = boxes.get(seq) or boxes.get(src.name) or boxes.get(src.stem)
        if isinstance(entry, list):
            entry = {"box": entry}
        start = float((entry or {}).get("start_s", a.start))
        face = None
        if a.box:
            crop = box_from_given([float(v) for v in a.box.split(",")], W, H, None)
            how = "cli --box"
        elif entry and "box" in entry:
            crop = box_from_given(entry["box"], W, H, entry.get("ref_height"))
            how = "boxes-json"
        elif entry and "face_box" in entry:
            face = entry["face_box"]
            crop = crop_from_face(face, W, H, a.crop_scale, a.shift_y)
            how = "boxes-json face_box"
        else:
            face, det = (None, "center") if a.detector == "center" else detect_face_box(
                ffmpeg, src, W, H, a.fps, start, a.detect_frames, a.detector)
            if face is None:
                side = min(W, H)
                crop = _square_in_frame(W / 2, H / 2, side, W, H)
                if det == "none":
                    why = "no face detector installed (pip install opencv-python, or mediapipe)"
                elif det == "center":
                    why = "--detector center"
                else:
                    why = f"no face found by {det}"
                how = f"centre crop ({why})"
                if det != "center":
                    log(f"WARNING {seq}: {why}; using a centre crop - check crop_preview.png "
                        f"or pass --box / --boxes-json")
            else:
                crop = crop_from_face(face, W, H, a.crop_scale, a.shift_y)
                how = f"detector:{det} median of first {a.detect_frames} frames"
        x0, y0, side, _ = crop
        seq_dir = out / seq
        seq_dir.mkdir(parents=True, exist_ok=True)
        save_preview(seq_dir / "crop_preview.png", ffmpeg, src, W, H, a.fps, start, crop, face)

        for size in a.sizes:
            name = f"{seq}_{size}"
            vf = (f"fps={a.fps},crop={side}:{side}:{x0}:{y0},"
                  f"scale={size}:{size}:flags=lanczos+accurate_rnd+full_chroma_int")
            rgb = read_frames(ffmpeg, src, vf, size, size, a.frames, start)
            if len(rgb) < min(a.min_frames, a.frames):
                log(f"SKIP {name}: only {len(rgb)} frames")
                continue
            if len(rgb) < a.frames:
                log(f"WARNING {name}: only {len(rgb)} of {a.frames} frames available")
            yuv = rgb_to_yuv420(rgb)
            yuv.fps = a.fps
            y4m = seq_dir / f"{name}.y4m"
            write_y4m(y4m, yuv)
            rec = {"name": name, "seq": seq, "size": size, "width": size, "height": size,
                   "fps": a.fps, "frames": int(len(rgb)), "y4m": y4m.relative_to(out).as_posix(),
                   "rgb444": None, "png_dir": None, "source": str(src), "source_size": [W, H],
                   "start_s": start, "crop_box": crop, "face_box": face, "box_source": how}
            if not a.no_rgb444:
                npz = seq_dir / f"{name}_rgb444.npz"
                np.savez_compressed(npz, frames=rgb)
                rec["rgb444"] = npz.relative_to(out).as_posix()
            if a.png:
                try:
                    from PIL import Image
                    pdir = seq_dir / f"{name}_png"
                    pdir.mkdir(exist_ok=True)
                    for t, f in enumerate(rgb):
                        Image.fromarray(f).save(pdir / f"{t:05d}.png")
                    rec["png_dir"] = pdir.relative_to(out).as_posix()
                except ImportError:
                    log("Pillow not installed: PNGs skipped (the .npz is the lossless reference)")
            manifest["clips"] = [c for c in manifest["clips"] if c["name"] != name] + [rec]
            log(f"{name}: {len(rgb)} frames, crop {crop} from {W}x{H} ({how})")
        save_json(man_path, manifest)
    manifest["clips"].sort(key=lambda c: (c["size"], c["name"]))
    save_json(man_path, manifest)
    log(f"manifest: {man_path} ({len(manifest['clips'])} clips)")


if __name__ == "__main__":
    main()
