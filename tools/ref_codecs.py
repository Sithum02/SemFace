"""Reference image codecs: JPEG q90 (what the app sends) against WebP and AVIF
at equal quality. CPU only.

    python tools/ref_codecs.py                      # d11, d13, s18 test frames (lossless 512² RGB)
    python tools/ref_codecs.py --images a.png b.png

For every image: JPEG q90 (OpenCV, as the app encodes it) gives the size and
the SSIM (Y, Gaussian, baselines/metrics.py) to match. For WebP and AVIF
(Pillow) the smallest file whose SSIM is at least JPEG's is found by a sweep
over the quality setting. ArcFace cosine (tools/compare_metrics.py) between
the original and each decoded image is reported when the model is cached.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, features  # noqa: E402

from baselines.metrics import ssim_frames  # noqa: E402


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(ssim_frames(a[None], b[None], device="cpu")[0])


def jpeg_cv2(rgb: np.ndarray, q: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
    assert ok
    return buf.tobytes()


def pil_encode(rgb: np.ndarray, fmt: str, q: int) -> bytes:
    out = io.BytesIO()
    kw = {"method": 6} if fmt == "WEBP" else {"speed": 4} if fmt == "AVIF" else {}
    Image.fromarray(rgb).save(out, fmt, quality=q, **kw)
    return out.getvalue()


def pil_decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def match(rgb: np.ndarray, fmt: str, target: float, qualities) -> tuple[int, bytes, float]:
    """Smallest encoding with SSIM >= target over the quality sweep."""
    best = None
    for q in qualities:
        data = pil_encode(rgb, fmt, q)
        s = ssim(rgb, pil_decode(data))
        if s >= target and (best is None or len(data) < len(best[1])):
            best = (q, data, s)
    if best is None:                                   # never reached: the top quality
        q = qualities[-1]
        data = pil_encode(rgb, fmt, q)
        best = (q, data, ssim(rgb, pil_decode(data)))
    return best


def default_images() -> list[tuple[str, np.ndarray]]:
    out = []
    for clip in ("d11", "d13", "s18"):
        p = ROOT / f"outputs/baselines/test/clips/{clip}/{clip}_512_rgb444.npz"
        if p.is_file():
            frames = np.load(p)["frames"]
            for i in (0, len(frames) // 2, len(frames) - 1):
                out.append((f"{clip}#{i}", np.ascontiguousarray(frames[i])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    fmts = [f for f in ("WEBP", "AVIF") if features.check(f.lower())]
    print(f"Pillow codecs: {fmts}")
    images = [(Path(p).name, np.asarray(Image.open(p).convert("RGB"))) for p in args.images] \
        if args.images else default_images()
    arc = None
    try:
        from tools.compare_metrics import ArcFace, five_points
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        if ArcFace.available():
            arc, tracker = ArcFace(), MediaPipeTracker(mode="image", smoothing=False)
    except Exception as exc:                            # identity is optional
        print(f"(no ArcFace: {exc})")
    sweep = {"WEBP": list(range(60, 101, 2)), "AVIF": list(range(40, 101, 3))}
    rows = []
    for name, rgb in images:
        jpg = jpeg_cv2(rgb)
        dj = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        target = ssim(rgb, dj)
        row = {"image": name, "jpeg_bytes": len(jpg), "jpeg_ssim": round(target, 4)}
        dec = {"jpeg": dj}
        for f in fmts:
            q, data, s = match(rgb, f, target, sweep[f])
            row[f.lower()] = {"q": q, "bytes": len(data), "ssim": round(s, 4),
                              "vs_jpeg": round(len(data) / len(jpg), 3)}
            dec[f.lower()] = pil_decode(data)
        if arc is not None:
            res = tracker.process(rgb, 0)
            if res.landmarks is not None:
                k = five_points(res.landmarks, rgb.shape[1], rgb.shape[0])
                e0 = arc.embed(rgb, k)
                for key, img in dec.items():
                    cos = float(np.dot(e0, arc.embed(img, k)))
                    (row if key == "jpeg" else row[key])["arcface" if key != "jpeg" else "jpeg_arcface"] = round(cos, 4)
        rows.append(row)
        print(json.dumps(row))
    summ = {"jpeg_bytes": float(np.mean([r["jpeg_bytes"] for r in rows]))}
    for f in fmts:
        k = f.lower()
        summ[k] = {"bytes": float(np.mean([r[k]["bytes"] for r in rows])),
                   "vs_jpeg": float(np.mean([r[k]["vs_jpeg"] for r in rows])),
                   "q_median": float(np.median([r[k]["q"] for r in rows]))}
    print("mean:", json.dumps(summ))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"rows": rows, "mean": summ}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
