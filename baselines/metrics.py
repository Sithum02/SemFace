"""Per-sequence quality metrics for every encoded point, plus set-level FVD.

Metric groups (pick with --metrics; unavailable ones are skipped with a message):
  psnr   psnr_y, psnr_u, psnr_v, psnr_yuv (6:1:1), psnr_rgb   numpy, always available
  ssim   ssim_y, ssim_rgb (Gaussian 11x11, sigma 1.5)         torch, else scipy
  lpips  lpips_alex                                            pip install lpips
  dists  dists                                                 pip install dists-pytorch
  csim   csim = ArcFace cosine similarity (insightface buffalo_l), on <=25 sampled frames
  fvd    set level (all clips of one codec x QP, 16-frame windows)  pip install cd-fvd
Per-sequence value = mean of the per-frame values (JVET convention for PSNR).

Reference: by default the RGB reference is the clip's own YUV 4:2:0 converted to
RGB with baselines/common.py (`--ref yuv420`), so codecs are not penalised for
4:2:0 itself. `--ref rgb444` uses the RGB frames from before chroma subsampling.
SemFace must be scored against the SAME reference (see `MetricSuite`).

Usage:
  python -m baselines.metrics --run outputs/baselines/run1 --metrics psnr ssim lpips dists csim [--fvd]

As a library (SemFace bench):
  from baselines.metrics import MetricSuite, load_reference
  suite = MetricSuite(["psnr", "ssim", "lpips", "dists"])
  ref_yuv, ref_rgb = load_reference(clip_entry, "yuv420")
  scores = suite.compute(ref_rgb, test_rgb, ref_yuv=ref_yuv)  # test_yuv optional
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.common import (DEFAULT_OUT, YUVVideo, decode_to_yuv, find_ffmpeg, load_json, load_manifest,
                              log, read_jsonl, read_y4m, rgb_to_yuv420, write_csv, write_jsonl,
                              yuv420_to_rgb)

GROUPS: dict[str, list[str]] = {
    "psnr": ["psnr_y", "psnr_u", "psnr_v", "psnr_yuv", "psnr_rgb"],
    "ssim": ["ssim_y", "ssim_rgb"],
    "lpips": ["lpips_alex"],
    "dists": ["dists"],
    "csim": ["csim"],
}
DEFAULT_GROUPS = ["psnr", "ssim", "lpips", "dists", "csim"]
ALL_KEYS = {k for ks in GROUPS.values() for k in ks} | {"csim_frames"}


def decode_record(ffmpeg: str, run_dir: Path, r: dict, clip: dict) -> YUVVideo:
    """Decode the bitstream of one encodes.jsonl record into 8-bit YUV."""
    ext = Path(r["bitstream"]).suffix.lstrip(".")
    fmt = r.get("es_format") or {"266": "vvc"}.get(ext, ext)          # older records lack the fields
    ten = r.get("ten_bit", fmt == "vvc")
    return decode_to_yuv(ffmpeg, run_dir / r["bitstream"], fmt, clip["width"], clip["height"],
                         bool(ten), clip["fps"])

PSNR_CAP = 100.0


# ------------------------------------------------------------------ helpers

def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def pick_device(name: str = "auto") -> str:
    t = _torch()
    if name == "auto":
        return "cuda" if t is not None and t.cuda.is_available() else "cpu"
    return name


def _psnr_frames(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame PSNR (peak 255) for (T, ...) uint8 arrays."""
    d = a.reshape(a.shape[0], -1).astype(np.float64) - b.reshape(b.shape[0], -1).astype(np.float64)
    mse = np.mean(d * d, axis=1)
    with np.errstate(divide="ignore"):
        p = 10 * np.log10(255.0 ** 2 / mse)
    return np.minimum(p, PSNR_CAP)


def _gauss_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - size // 2
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def ssim_frames(a: np.ndarray, b: np.ndarray, device: str = "cpu", chunk: int = 32) -> np.ndarray:
    """SSIM (Wang et al. 2004, 'valid' 11x11 Gaussian window) per frame.
    a, b: (T,H,W) or (T,H,W,C) uint8; channels are averaged."""
    if a.ndim == 3:
        a, b = a[..., None], b[..., None]
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    torch = _torch()
    out = []
    if torch is not None:
        import torch.nn.functional as F
        w = torch.tensor(_gauss_window(), dtype=torch.float32, device=device)[None, None]
        for s in range(0, a.shape[0], chunk):
            x = torch.from_numpy(a[s:s + chunk]).to(device).float().permute(0, 3, 1, 2)
            y = torch.from_numpy(b[s:s + chunk]).to(device).float().permute(0, 3, 1, 2)
            n, c, h, ww = x.shape
            x, y = x.reshape(n * c, 1, h, ww), y.reshape(n * c, 1, h, ww)
            mx, my = F.conv2d(x, w), F.conv2d(y, w)
            sxx = F.conv2d(x * x, w) - mx * mx
            syy = F.conv2d(y * y, w) - my * my
            sxy = F.conv2d(x * y, w) - mx * my
            m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
            out.append(m.mean(dim=(1, 2, 3)).reshape(n, c).mean(1).cpu().numpy())
        return np.concatenate(out)
    from scipy.signal import fftconvolve      # fallback without torch
    w = _gauss_window()
    res = []
    for t in range(a.shape[0]):
        vals = []
        for c in range(a.shape[-1]):
            x, y = a[t, ..., c].astype(np.float64), b[t, ..., c].astype(np.float64)
            f = lambda z: fftconvolve(z, w, mode="valid")
            mx, my = f(x), f(y)
            sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
            m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
            vals.append(m.mean())
        res.append(np.mean(vals))
    return np.array(res)


# --------------------------------------------------------------- the suite

class MetricSuite:
    """Computes the requested metric groups; models load lazily and once."""

    def __init__(self, groups: list[str] | None = None, device: str = "auto", csim_frames: int = 25,
                 batch: int = 16, quiet: bool = False):
        self.device = pick_device(device)
        self.batch = batch
        self.csim_frames = csim_frames
        self.groups: list[str] = []
        self.skipped: dict[str, str] = {}
        self._lpips = self._dists = self._face = None
        self._csim_cache: dict[str, Any] = {}
        for g in groups or DEFAULT_GROUPS:
            why = self._check(g)
            if why:
                self.skipped[g] = why
                if not quiet:
                    log(f"SKIP metric '{g}': {why}")
            else:
                self.groups.append(g)

    def _check(self, g: str) -> str:
        """Return '' if group g can run, else the reason."""
        if g not in GROUPS:
            return f"unknown metric group (choose from {list(GROUPS)})"
        if g == "psnr":
            return ""
        if g == "ssim":
            if _torch() is None:
                try:
                    import scipy  # noqa: F401
                except ImportError:
                    return "needs torch or scipy"
            return ""
        if _torch() is None:
            return "needs torch"
        try:
            if g == "lpips":
                import lpips  # noqa: F401
            elif g == "dists":
                from DISTS_pytorch import DISTS  # noqa: F401
            elif g == "csim":
                import insightface  # noqa: F401
                import onnxruntime  # noqa: F401
        except Exception as e:
            pkg = {"lpips": "lpips", "dists": "dists-pytorch", "csim": "insightface onnxruntime-gpu"}[g]
            return f"not installed ({type(e).__name__}: {e}); pip install {pkg}"
        return ""

    @property
    def keys(self) -> list[str]:
        return [k for g in self.groups for k in GROUPS[g]]

    # ---- models
    def _lpips_model(self):
        if self._lpips is None:
            import lpips
            self._lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        return self._lpips

    def _dists_model(self):
        if self._dists is None:
            from DISTS_pytorch import DISTS
            self._dists = DISTS().to(self.device).eval()
        return self._dists

    def _face_app(self):
        if self._face is None:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
                if "CUDAExecutionProvider" in ort.get_available_providers() and self.device == "cuda" \
                else ["CPUExecutionProvider"]
            app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=prov)
            app.prepare(ctx_id=0 if prov[0].startswith("CUDA") else -1, det_size=(256, 256))
            self._face = app
        return self._face

    # ---- network metrics: per-frame values
    def _batched(self, fn, ref: np.ndarray, test: np.ndarray) -> np.ndarray:
        torch = _torch()
        vals = []
        with torch.no_grad():
            for s in range(0, ref.shape[0], self.batch):
                x = torch.from_numpy(ref[s:s + self.batch]).to(self.device).permute(0, 3, 1, 2).float() / 255
                y = torch.from_numpy(test[s:s + self.batch]).to(self.device).permute(0, 3, 1, 2).float() / 255
                vals.append(fn(x, y).reshape(-1).float().cpu().numpy())
        return np.concatenate(vals)

    def lpips_frames(self, ref: np.ndarray, test: np.ndarray) -> np.ndarray:
        m = self._lpips_model()
        return self._batched(lambda x, y: m(x * 2 - 1, y * 2 - 1), ref, test)

    def dists_frames(self, ref: np.ndarray, test: np.ndarray) -> np.ndarray:
        m = self._dists_model()
        return self._batched(lambda x, y: m(x, y), ref, test)

    def csim(self, ref: np.ndarray, test: np.ndarray, cache_key: str | None = None) -> tuple[float, int]:
        """ArcFace cosine similarity: faces are located and aligned on the REFERENCE frame,
        and the same alignment is applied to the test frame (robust at very low quality)."""
        from insightface.utils import face_align
        app = self._face_app()
        rec = app.models["recognition"]
        key = cache_key or ""
        if key not in self._csim_cache or not cache_key:
            idx = np.linspace(0, ref.shape[0] - 1, min(self.csim_frames, ref.shape[0])).astype(int)
            items = []
            for t in idx:
                bgr = np.ascontiguousarray(ref[t][..., ::-1])
                faces = app.get(bgr)
                if not faces:
                    continue
                f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
                emb = rec.get_feat(face_align.norm_crop(bgr, landmark=f.kps, image_size=112)).reshape(-1)
                items.append((int(t), f.kps, emb / np.linalg.norm(emb)))
            self._csim_cache[key] = items
        items = self._csim_cache[key]
        sims = []
        for t, kps, e_ref in items:
            bgr = np.ascontiguousarray(test[t][..., ::-1])
            e = rec.get_feat(face_align.norm_crop(bgr, landmark=kps, image_size=112)).reshape(-1)
            sims.append(float(np.dot(e_ref, e / np.linalg.norm(e))))
        return (float(np.mean(sims)) if sims else float("nan")), len(sims)

    # ---- main entry
    def compute(self, ref_rgb: np.ndarray, test_rgb: np.ndarray, ref_yuv: YUVVideo | None = None,
                test_yuv: YUVVideo | None = None, only: list[str] | None = None,
                cache_key: str | None = None) -> dict[str, float]:
        """Sequence-level metrics. ref_rgb/test_rgb: (T,H,W,3) uint8, same shape.
        If YUV is not given it is derived with rgb_to_yuv420 (for PSNR-Y/SSIM-Y)."""
        assert ref_rgb.shape == test_rgb.shape, (ref_rgb.shape, test_rgb.shape)
        groups = [g for g in self.groups if only is None or g in only]
        if ref_yuv is None and any(g in ("psnr", "ssim") for g in groups):
            ref_yuv = rgb_to_yuv420(ref_rgb)
        if test_yuv is None and any(g in ("psnr", "ssim") for g in groups):
            test_yuv = rgb_to_yuv420(test_rgb)
        r: dict[str, float] = {}
        for g in groups:
            if g == "psnr":
                py, pu, pv = (_psnr_frames(getattr(ref_yuv, c), getattr(test_yuv, c)) for c in "yuv")
                r["psnr_y"], r["psnr_u"], r["psnr_v"] = float(py.mean()), float(pu.mean()), float(pv.mean())
                r["psnr_yuv"] = float(((6 * py + pu + pv) / 8).mean())
                r["psnr_rgb"] = float(_psnr_frames(ref_rgb, test_rgb).mean())
            elif g == "ssim":
                r["ssim_y"] = float(ssim_frames(ref_yuv.y, test_yuv.y, self.device).mean())
                r["ssim_rgb"] = float(ssim_frames(ref_rgb, test_rgb, self.device).mean())
            elif g == "lpips":
                r["lpips_alex"] = float(self.lpips_frames(ref_rgb, test_rgb).mean())
            elif g == "dists":
                r["dists"] = float(self.dists_frames(ref_rgb, test_rgb).mean())
            elif g == "csim":
                r["csim"], r["csim_frames"] = self.csim(ref_rgb, test_rgb, cache_key)
        return r


def load_reference(clip: dict, kind: str = "yuv420", frames: int | None = None) -> tuple[YUVVideo, np.ndarray]:
    """Reference YUV (always the clip's .y4m) and reference RGB of the chosen kind."""
    yuv = read_y4m(clip["y4m_abs"], max_frames=frames)
    if kind == "rgb444":
        if not clip.get("rgb444_abs"):
            raise SystemExit(f"{clip['name']}: no rgb444 .npz in the manifest (re-run prepare_clips)")
        rgb = np.load(clip["rgb444_abs"])["frames"][: yuv.frames]
    else:
        rgb = yuv420_to_rgb(yuv)
    return yuv, rgb


# ------------------------------------------------------------------- FVD

def compute_fvd(run_dir: Path, rows: list[dict], clips: dict[str, dict], ffmpeg: str, model: str,
                device: str, window: int = 16, ref_kind: str = "yuv420") -> list[dict]:
    """Set-level FVD per (size, codec, q): all clips of that point vs. their references."""
    try:
        from cdfvd import fvd as cdfvd_mod
    except Exception as e:
        log(f"SKIP fvd: cd-fvd not installed ({e}); pip install cd-fvd")
        return []
    ev = cdfvd_mod.cdfvd(model, ckpt_path=None, device=device, n_real="full")

    def segments(rgb: np.ndarray) -> np.ndarray:
        n = rgb.shape[0] // window
        return rgb[: n * window].reshape(n, window, *rgb.shape[1:])

    out = []
    by_point: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("status", "").startswith(("ok", "warn")):
            by_point[(r["size"], r["codec"], r["q"])].append(r)
    for size in sorted({k[0] for k in by_point}):
        ev.empty_real_stats()
        ref_clips = sorted({r["clip"] for k, rs in by_point.items() if k[0] == size for r in rs})
        for name in ref_clips:
            _, ref_rgb = load_reference(clips[name], ref_kind)
            ev.add_real_stats(segments(ref_rgb))
        for key in sorted(k for k in by_point if k[0] == size):
            rs = sorted(by_point[key], key=lambda r: r["clip"])
            if {r["clip"] for r in rs} != set(ref_clips):
                log(f"FVD {key}: clip set differs from the reference set; skipped")
                continue
            ev.empty_fake_stats()
            for r in rs:
                clip = clips[r["clip"]]
                dec = decode_record(ffmpeg, run_dir, r, clip)
                rgb = yuv420_to_rgb(dec)
                _, ref_rgb = load_reference(clip, ref_kind, frames=rgb.shape[0])
                ev.add_fake_stats(segments(rgb[: ref_rgb.shape[0]]))
            score = float(ev.compute_fvd_from_stats())
            out.append({"size": size, "codec": key[1], "codec_label": rs[0].get("codec_label", key[1]),
                        "q_kind": rs[0]["q_kind"], "q": key[2], "n_clips": len(rs),
                        "kbps": float(np.mean([r["kbps"] for r in rs])), f"fvd_{model}": score})
            log(f"FVD {size} {key[1]} q{key[2]}: {score:.1f}")
    return out


# --------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_OUT / "run"), help="run folder made by encode.py")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_GROUPS, help=f"groups: {list(GROUPS)}")
    ap.add_argument("--ref", default="yuv420", choices=["yuv420", "rgb444"], help="RGB reference kind")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fvd", action="store_true", help="also compute set-level FVD (cd-fvd)")
    ap.add_argument("--fvd-model", default="i3d", choices=["i3d", "videomae"])
    ap.add_argument("--force", action="store_true", help="recompute everything")
    ap.add_argument("--ffmpeg", help="ffmpeg path (else $FFMPEG, else PATH)")
    a = ap.parse_args(argv)

    run_dir = Path(a.run).resolve()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    info = load_json(run_dir / "run.json")
    man = load_manifest((run_dir / info["manifest"]).resolve())
    clips = {c["name"]: c for c in man["clips"]}
    encodes = [r for r in read_jsonl(run_dir / "encodes.jsonl") if r.get("status", "").startswith(("ok", "warn"))]
    suite = MetricSuite(a.metrics, a.device, batch=a.batch)
    log(f"device {suite.device}; metrics {suite.keys or '-'}; reference {a.ref}")

    mpath = run_dir / "metrics.jsonl"
    old = {} if a.force else {(r["clip"], r["codec"], r["q"]): r for r in read_jsonl(mpath)}
    results: dict[tuple, dict] = dict(old)
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in encodes:
        by_clip[r["clip"]].append(r)
    t_start, n = time.time(), 0
    for name, recs in sorted(by_clip.items()):
        todo = []
        for r in recs:
            prev = old.get((r["clip"], r["codec"], r["q"]), {})
            same = prev.get("ref_kind") == a.ref and prev.get("bytes_payload") == r.get("bytes_payload")
            missing = [g for g in suite.groups if not same or any(k not in prev for k in GROUPS[g])]
            if missing:
                todo.append((r, missing, prev if same else {}))
        if not todo:
            continue
        clip = clips[name]
        ref_yuv, ref_rgb = load_reference(clip, a.ref)
        for r, missing, prev in todo:
            dec = decode_record(ffmpeg, run_dir, r, clip)
            nf = min(dec.frames, r["frames"])
            if dec.frames < r["frames"]:
                log(f"WARNING {name} {r['codec']} q{r['q']}: decoded {dec.frames} of {r['frames']} frames")
            dec = dec.subset(nf)
            rgb = yuv420_to_rgb(dec)
            vals = suite.compute(ref_rgb[:nf], rgb, ref_yuv.subset(nf), dec, only=missing,
                                 cache_key=f"{name}:{nf}")
            row = {**{k: v for k, v in r.items() if k not in ("cmd", "bytes_by_unit_type", "es_format", "ten_bit")},
                   **{k: v for k, v in prev.items() if k in ALL_KEYS},       # keep earlier metrics
                   **vals, "ref_kind": a.ref, "metric_frames": nf}
            results[(r["clip"], r["codec"], r["q"])] = row
            n += 1
            shown = " ".join(f"{k}={vals[k]:.4g}" for k in vals if isinstance(vals[k], float))
            log(f"{name:>16} {r['codec']:>8} {r['q_kind']}{r['q']:<3} {r['kbps']:8.2f} kbps  {shown}")
        write_jsonl(mpath, sorted(results.values(), key=lambda r: (r["size"], r["clip"], r["codec"], r["q"])))
    rows = sorted(results.values(), key=lambda r: (r["size"], r["clip"], r["codec"], r["q"]))
    write_jsonl(mpath, rows)
    first = ["clip", "seq", "size", "codec", "codec_label", "q_kind", "q", "frames", "kbps", "kbps_file",
             "bytes_payload", "bytes_file", "n_keyframes", "enc_time_s", "enc_fps"] + \
            [k for g in GROUPS for k in GROUPS[g]] + ["csim_frames", "ref_kind", "status"]
    write_csv(run_dir / "metrics.csv", rows, first)
    log(f"{n} points scored in {time.time() - t_start:.0f} s -> {run_dir / 'metrics.csv'}")

    if a.fvd:
        fv = compute_fvd(run_dir, encodes, clips, ffmpeg, a.fvd_model, suite.device, ref_kind=a.ref)
        if fv:
            write_csv(run_dir / "fvd.csv", fv, ["size", "codec", "codec_label", "q_kind", "q", "n_clips", "kbps"])
            log(f"FVD -> {run_dir / 'fvd.csv'}")


if __name__ == "__main__":
    main()
