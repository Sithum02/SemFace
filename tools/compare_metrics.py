"""Metrics for the demo's equal-bitrate comparison (tools/demo_video.py --vvc).

Three kinds, because the two codecs do not produce the same kind of picture:

* pixel metrics (PSNR, SSIM; LPIPS and DISTS when their weights are already
  on disk): VVC against the camera crop it encoded. They are NOT computed for
  SemFace: GAGAvatar re-frames the head (its own crop and scale) and draws it
  on a black background, so its frames are not pixel-aligned with the camera
  and any full-reference score would measure the framing, not the codec.
* expression fidelity (demo_video.fidelity): MediaPipe on the camera vs.
  MediaPipe on each codec's decoded frames. Needs no alignment, so it is the
  number that compares the two codecs directly; fidelity_table() prints the
  columns side by side.
* identity: ArcFace cosine similarity between the camera face and the decoded
  face. Each face is aligned by its own five landmarks, so framing does not
  matter. Uses insightface's buffalo_l recogniser (w600k_r50.onnx) through
  OpenCV's DNN module when the model file is cached; insightface and
  onnxruntime themselves are not needed.

Nothing here downloads weights: LPIPS and DISTS build on torchvision's
AlexNet / VGG16, which torchvision would fetch on first use, so they are only
used when those files are already in the torch hub cache.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# torchvision backbones the LPIPS (alex) and DISTS packages load as "pretrained"
BACKBONES = {"lpips": "alexnet-owt-7be5be79.pth", "dists": "vgg16-397923af.pth"}
PERCEPTUAL_FETCH = ("python -c \"import torchvision as tv; tv.models.alexnet(weights='DEFAULT'); "
                    "tv.models.vgg16(weights='DEFAULT')\"")

ARCFACE_ONNX = Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models" / "buffalo_l" \
    / "w600k_r50.onnx"
# insightface's 112x112 ArcFace template: image-left eye, image-right eye, nose
# tip, image-left mouth corner, image-right mouth corner
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


# ── pixel metrics ────────────────────────────────────────────────────────────

def perceptual_groups() -> tuple[list[str], dict[str, str]]:
    """(usable groups among lpips/dists, {group: why not}) without downloading anything."""
    from baselines.metrics import MetricSuite
    ok, why = [], {}
    suite = MetricSuite(list(BACKBONES), device="cpu", quiet=True)   # import checks only
    why.update(suite.skipped)
    try:
        import torch
        hub = Path(torch.hub.get_dir()) / "checkpoints"
    except ImportError:
        return [], {g: "needs torch" for g in BACKBONES}
    for g in suite.groups:
        if (hub / BACKBONES[g]).is_file():
            ok.append(g)
        else:
            why[g] = f"{BACKBONES[g]} not in {hub} (torchvision would download it)"
    return ok, why


def pixel_metrics(ref: np.ndarray, test: np.ndarray, groups: Sequence[str] = ("psnr", "ssim"),
                  chunk: int = 32) -> dict[str, float]:
    """Sequence means of baselines.metrics.MetricSuite on (T, H, W, 3) uint8
    arrays (memmaps are fine), in chunks so memory stays small. Every metric is
    a per-frame mean, so the chunk-weighted mean equals the full-clip value.
    Runs on the CPU: the GPU is shared and these are cheap."""
    from baselines.metrics import MetricSuite
    suite = MetricSuite(list(groups), device="cpu", quiet=True)
    total: dict[str, float] = {}
    n = len(ref)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        vals = suite.compute(np.ascontiguousarray(ref[s:e]), np.ascontiguousarray(test[s:e]))
        for k, v in vals.items():
            total[k] = total.get(k, 0.0) + v * (e - s)
    return {k: round(v / n, 4) for k, v in total.items()}


# ── identity (ArcFace) ───────────────────────────────────────────────────────

def five_points(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """ArcFace's five points (pixels) from MediaPipe's 478 normalised landmarks.

    Eye centres are the means of the eye corners (stable through blinks,
    unlike the iris points); 1 is the nose tip; 61/291 are the mouth corners.
    MediaPipe's indices are anatomical: 33/133 and 61 are the subject's right
    side, which is image-left in an un-mirrored frame, as in the template."""
    lm = np.asarray(landmarks, np.float32)[:, :2] * np.array([width, height], np.float32)
    return np.stack([lm[[33, 133]].mean(0), lm[[362, 263]].mean(0), lm[1], lm[61], lm[291]]).astype(np.float32)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 least-squares similarity (rotation, uniform scale, translation)
    mapping src points onto dst (Umeyama 1991), as insightface's norm_crop."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d.T @ s / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1.0
    R = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / s.var(0).sum())
    t = md - scale * R @ ms
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


class ArcFace:
    """ArcFace R50 (insightface buffalo_l w600k_r50.onnx) through cv2.dnn, CPU."""

    def __init__(self, path: str | Path = ARCFACE_ONNX) -> None:
        import cv2
        self.path = Path(path)
        self.net = cv2.dnn.readNetFromONNX(str(self.path))

    @staticmethod
    def available(path: str | Path = ARCFACE_ONNX) -> bool:
        return Path(path).is_file()

    def embed(self, rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Unit 512-d embedding of the face whose five points are `kps`."""
        import cv2
        M = similarity_transform(kps, ARCFACE_DST)
        face = cv2.warpAffine(np.ascontiguousarray(rgb[..., :3]), M, (112, 112), borderValue=0.0)
        # insightface feeds BGR with swapRB=True, i.e. RGB; ours already is RGB
        blob = cv2.dnn.blobFromImage(face, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=False)
        self.net.setInput(blob)
        e = self.net.forward().reshape(-1).astype(np.float64)
        return e / max(np.linalg.norm(e), 1e-12)


# ── expression fidelity, side by side ────────────────────────────────────────

def fidelity_summary(fid: Mapping[str, Mapping[str, float]], channels: Sequence[str] | None = None) -> dict:
    """Mean correlation and mean gain over the given (default: all) channels."""
    keys = [k for k in (channels if channels is not None else fid) if k in fid]
    if not keys:
        return {"mean_corr": None, "mean_gain": None, "channels": 0}
    return {"mean_corr": round(float(np.mean([fid[k]["corr"] for k in keys])), 3),
            "mean_gain": round(float(np.mean([fid[k]["gain"] for k in keys])), 3), "channels": len(keys)}


def fidelity_table(columns: Mapping[str, Mapping[str, Mapping[str, float]]]) -> str:
    """Text table: one row per channel, one 'corr / gain' column per codec.
    A channel a codec lost (its decoded face was not found often enough) shows
    '-'. The last row is the mean over the channels every column has."""
    names = list(columns)
    rows: list[str] = []
    for col in columns.values():
        rows += [ch for ch in col if ch not in rows]
    common = [ch for ch in rows if all(ch in columns[n] for n in names)]
    w = max([len("channel")] + [len(r) for r in rows] + [len(f"mean ({len(common)} ch)")]) + 2
    cw = max([15] + [len(n) + 2 for n in names])

    def cell(v: Mapping[str, float] | None) -> str:
        return f"{v['corr']:+.2f} / {v['gain']:.2f}" if v else "-"

    lines = [f"{'channel':<{w}}" + "".join(f"{n:>{cw}}" for n in names),
             f"{'':<{w}}" + "".join(f"{'corr / gain':>{cw}}" for _ in names)]
    lines += [f"{ch:<{w}}" + "".join(f"{cell(columns[n].get(ch)):>{cw}}" for n in names) for ch in rows]
    means = []
    for n in names:
        s = fidelity_summary(columns[n], common)
        means.append(f"{s['mean_corr']:+.2f} / {s['mean_gain']:.2f}" if s["channels"] else "-")
    lines.append(f"{f'mean ({len(common)} ch)':<{w}}" + "".join(f"{m:>{cw}}" for m in means))
    return "\n".join(lines)


__all__ = ["ArcFace", "ARCFACE_ONNX", "PERCEPTUAL_FETCH", "fidelity_summary", "fidelity_table", "five_points",
           "perceptual_groups", "pixel_metrics", "similarity_transform"]
