"""Equal-bitrate H.266/VVC anchor for the SemFace demo (tools/demo_video.py --vvc).

The demo's claim is visual: at the bitrate SemFace needs, a conventional codec
falls apart while SemFace keeps a sharp, expressive face. For the claim to be
fair, VVC gets the strongest set-up we have and at least SemFace's budget:

* the encoder is the baselines' VVC anchor (baselines/encode.py, codec "vvc"):
  VVenC preset slower, low-delay B (GOP 8, no reordering), one intra frame,
  fixed QP, QPA off;
* the input is exactly the camera crop the demo's left panel shows, at the
  clip's fps, as 8-bit 4:2:0 (baselines/common.py colour conversion);
* the rate is counted like every baseline: decoder-needed payload bytes of the
  whole bitstream, I-frame included (baselines/bitstream.py: no start codes,
  SEI, AUD or filler). SemFace's total counts the same way: the reference JPEG,
  the 52-byte neutral calibration and the arithmetic-coded motion of the whole
  clip;
* match_qp() picks the QP whose total is closest to SemFace's *without going
  below it*, so VVC never gets less than SemFace. If even VVC's highest QP
  spends more, that QP is used (VVC then runs at a higher rate than SemFace,
  which is conservative for SemFace).
* On a short clip the one-time costs dominate (SemFace's ~21 KB reference is
  most of its budget over 35 s), so the demo can also match the long-call
  rates: VVC's bits without the I-frame and parameter sets against SemFace's
  motion code alone (count="inter"; demo --vvc-match steady).

VVenC at preset slower runs at ~3 fps at 256x256 on the laptop, so the search
first locates the QP with a fast preset (cheap), then encodes only a few QPs
around it with the real preset, several in parallel. Encodes are cached in the
work folder, so re-running the demo does not encode again.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.common import (YUVVideo, decode_to_yuv, ffmpeg_has, find_ffprobe, read_y4m,  # noqa: E402
                              rgb_to_yuv420, write_y4m, yuv420_to_rgb)
from baselines.encode import CODECS, Job, _vvenc, encode_one  # noqa: E402

# QPs searched. VVC allows up to 63; below ~12 nothing at these rates is
# relevant and VVenC becomes very slow, so the search never goes there.
QP_RANGE = (12, 63)
# NAL unit types of the intra frame and the parameter sets, for the
# "I-frame vs. the rest" split (H.266 Table 5): IDR_W_RADL, IDR_N_LP, CRA, GDR
# slices; OPI, DCI, VPS, SPS, PPS.
INTRA_NAL_TYPES = {7, 8, 9, 10}
PARAM_NAL_TYPES = {12, 13, 14, 15, 16}


def vvc_available(ffmpeg: str | None) -> bool:
    """True if this ffmpeg can encode VVC with VVenC (and decode it)."""
    return bool(ffmpeg) and ffmpeg_has(ffmpeg, "encoders", "libvvenc") and ffmpeg_has(ffmpeg, "decoders", "vvc")


# ── the rate search ──────────────────────────────────────────────────────────

@dataclass
class RateMatch:
    """Result of match_qp: the chosen QP, its total bits and every QP tried."""
    qp: int
    bits: int
    target_bits: int
    qp_range: tuple[int, int]
    tried: dict[int, int] = field(default_factory=dict)

    @property
    def floor(self) -> bool:
        """VVC cannot get down to the target: even its highest QP spends more bits."""
        return self.qp == self.qp_range[1] and self.bits > self.target_bits

    @property
    def under(self) -> bool:
        """Even the lowest QP searched stays below the target (VVC gets less than asked)."""
        return self.bits < self.target_bits


def _picks(lo: int, hi: int, n: int, lo_known: bool, hi_known: bool) -> list[int]:
    """Up to n QPs strictly inside (lo, hi) to try next.

    Both ends known: evenly spaced (an n-ary search). Only one end known (a
    first guess was all on one side): gallop away from it, nearest first, so
    the slow low-QP encodes are tried only when needed."""
    if lo_known and not hi_known:
        qs = [lo + 2 ** k for k in range(n)]
    elif hi_known and not lo_known:
        qs = [hi - 2 ** k for k in range(n)]
    else:
        qs = [lo + round((hi - lo) * k / (n + 1)) for k in range(1, n + 1)]
    return sorted({q for q in qs if lo < q < hi})


def match_qp(bits_at: Callable[[list[int]], Mapping[int, int]], target_bits: int,
             qp_range: tuple[int, int] = QP_RANGE, parallel: int = 4, guess: int | None = None) -> RateMatch:
    """Find the QP whose total bits are closest to target_bits without going below.

    bits_at(qps) encodes a batch of QPs (in parallel if it likes) and returns
    {qp: total bits}. Rate falls as QP rises, so the answer is the highest QP
    that still spends >= target_bits. The search keeps a bracket (lo = highest
    QP known to reach the target, hi = lowest QP known to fall short) and
    shrinks it with `parallel` QPs per batch. A `guess` (e.g. from a fast
    preset) makes the first batch the QPs around it, which usually settles it
    in one or two batches.

    Real encoders are not perfectly monotone; the final choice is therefore
    the QP with the fewest bits among all tried ones that reach the target.
    """
    qmin, qmax = qp_range
    if qmin > qmax:
        raise ValueError(f"empty QP range {qp_range}")
    n = max(1, int(parallel))
    tried: dict[int, int] = {}
    first = True
    while True:
        reach = [q for q, bits in tried.items() if bits >= target_bits]
        lo = max(reach) if reach else None
        short = [q for q, bits in tried.items() if bits < target_bits and (lo is None or q > lo)]
        hi = min(short) if short else None
        a = qmin - 1 if lo is None else lo
        b = qmax + 1 if hi is None else hi
        if b - a <= 1:
            break
        if first and guess is not None:
            g = min(max(int(guess), a + 1), b - 1)
            qs = sorted({min(max(g + k - (n - 1) // 2, a + 1), b - 1) for k in range(n)})
        else:
            qs = _picks(a, b, n, lo is not None, hi is not None)
        qs = [q for q in qs if q not in tried] or [(a + b) // 2]
        first = False
        got = bits_at(qs)
        tried.update({int(q): int(got[q]) for q in qs})
    reach = {q: bits for q, bits in tried.items() if bits >= target_bits}
    if reach:
        qp = min(reach, key=lambda q: (reach[q], -q))
    else:                                          # everything below target: take the most bits
        qp = max(tried, key=lambda q: (tried[q], -q))
    return RateMatch(qp, tried[qp], int(target_bits), (qmin, qmax), dict(sorted(tried.items())))


# ── encoding the camera crop ─────────────────────────────────────────────────

def with_intra_split(rec: Mapping, duration_s: float) -> dict:
    """A copy of an encode record with bytes_intra (the I-frame slices plus the
    parameter sets, sent once like SemFace's reference), bytes_inter (all the
    rest) and kbps_inter added."""
    out = dict(rec)
    by_type = {int(k): int(v) for k, v in rec.get("bytes_by_unit_type", {}).items()}
    out["bytes_intra"] = sum(v for k, v in by_type.items() if k in INTRA_NAL_TYPES | PARAM_NAL_TYPES)
    out["bytes_inter"] = int(rec["bytes_payload"]) - out["bytes_intra"]
    out["kbps_inter"] = round(8 * out["bytes_inter"] / duration_s / 1000, 4)
    return out


def resize_square(rgb: np.ndarray, size: int, upscale: bool = False) -> np.ndarray:
    """Area filter when shrinking (the demo's crop filter); Lanczos when
    enlarging the decoded VVC frames for display (kind to VVC)."""
    import cv2
    if rgb.shape[0] == size:
        return rgb
    interp = cv2.INTER_LANCZOS4 if upscale else cv2.INTER_AREA
    return cv2.resize(rgb, (size, size), interpolation=interp)


class VvcAnchor:
    """The demo's camera crop at one size, VVC-encoded at any QP on demand.

    frames: (T, S, S, 3) uint8 RGB camera crops (a memmap is fine); they are
    resized to `size` with the area filter and written once as a Y4M.
    signature: identifies the input (clip, crop box, frames); cached encodes
    are reused only when it matches.
    """

    def __init__(self, frames: np.ndarray, size: int, fps: float, work: Path, ffmpeg: str,
                 signature: str, jobs: int = 4, threads: int = 1) -> None:
        self.frames, self.size, self.fps = frames, int(size), float(fps)
        self.n = len(frames)
        self.work = Path(work).resolve()               # encode_one runs ffmpeg in a temp cwd
        self.work.mkdir(parents=True, exist_ok=True)
        self.ffmpeg, self.ffprobe = ffmpeg, find_ffprobe(ffmpeg)
        self.jobs, self.threads = max(1, int(jobs)), max(1, int(threads))
        self.signature = f"{signature}|{self.size}|{self.n}|{self.fps:.6f}"
        self.y4m = self.work / f"camera_{self.size}.y4m"
        self._y4m_ready = False
        self._cache_path = self.work / "vvc_encodes.json"
        self._cache: dict[str, dict] = {}
        if self._cache_path.is_file():
            try:
                self._cache = json.loads(self._cache_path.read_text())
            except json.JSONDecodeError:
                self._cache = {}

    @property
    def duration_s(self) -> float:
        return self.n / self.fps

    def _key(self, qp: int, preset: str) -> str:
        return f"{self.signature}|{preset}|{qp}"

    def _write_y4m(self) -> None:
        """The encoder input: the crop at `size`, 4:2:0 with the baselines' numpy conversion."""
        if self._y4m_ready:
            return
        chunks = []
        for s in range(0, self.n, 64):
            rgb = np.stack([resize_square(np.asarray(f), self.size) for f in self.frames[s:s + 64]])
            chunks.append(rgb_to_yuv420(rgb))
        vid = YUVVideo(np.concatenate([c.y for c in chunks]), np.concatenate([c.u for c in chunks]),
                       np.concatenate([c.v for c in chunks]), self.fps)
        write_y4m(self.y4m, vid)
        self._y4m_ready = True

    def encode(self, qps: Sequence[int], preset: str) -> dict[int, dict]:
        """Encode these QPs (cached ones are reused; the rest run in parallel).
        Returns {qp: baselines.encode record} (bytes_payload, kbps, n_keyframes, ...)."""
        out: dict[int, dict] = {}
        todo: list[int] = []
        for q in qps:
            rec = self._cache.get(self._key(q, preset))
            if rec and (self.work / rec["bitstream"]).is_file():
                out[q] = rec
            else:
                todo.append(int(q))
        if not todo:
            return out
        self._write_y4m()
        codec = dataclasses.replace(CODECS["vvc"], args=_vvenc(False, preset))
        clip = {"name": f"camera_{self.size}", "seq": "demo", "size": self.size, "fps": self.fps,
                "width": self.size, "height": self.size, "y4m_abs": str(self.y4m)}
        tag = hashlib.sha1(self.signature.encode()).hexdigest()[:8]   # another crop never overwrites these
        jobs = [Job(clip, codec, q, self.n, self.threads, self.work / f"vvc{self.size}_{tag}_{preset}_qp{q}.266")
                for q in todo]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(self.jobs, len(jobs))) as pool:
            recs = list(pool.map(lambda j: encode_one(j, self.ffmpeg, self.ffprobe, self.work, False, False), jobs))
        for j, rec in zip(jobs, recs):
            if rec["status"] == "error":
                raise RuntimeError(f"VVenC failed at {self.size}x{self.size} QP {j.q}:\n{rec.get('error', '')}")
            rec.update(preset=preset, signature=self.signature)
            rec.pop("cmd", None)
            self._cache[self._key(j.q, preset)] = rec
            out[j.q] = rec
        self._cache_path.write_text(json.dumps(self._cache, indent=1))
        print(f"    VVC {self.size}x{self.size} {preset:>6}: "
              + ", ".join(f"QP {q} {out[q]['kbps']:.2f} kbps" for q in sorted(todo))
              + f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
        return out

    def bits(self, qps: Sequence[int], preset: str, count: str = "total") -> dict[int, int]:
        """{qp: bits}. count="total": the whole bitstream, I-frame included;
        "inter": without the I-frame and parameter sets (the steady-state rate)."""
        recs = {q: with_intra_split(r, self.duration_s) for q, r in self.encode(qps, preset).items()}
        key = "bytes_payload" if count == "total" else "bytes_inter"
        return {q: 8 * int(r[key]) for q, r in recs.items()}

    def match(self, target_bits: int, preset: str = "slower", probe_preset: str | None = "faster",
              qp_range: tuple[int, int] = QP_RANGE, count: str = "total") -> tuple[RateMatch, RateMatch | None]:
        """(match with `preset`, the fast-preset probe that seeded it or None)."""
        probe = None
        guess = None
        if probe_preset and probe_preset != preset:
            probe = match_qp(lambda qs: self.bits(qs, probe_preset, count), target_bits, qp_range, self.jobs)
            guess = probe.qp - 1               # slower presets spend fewer bits at the same QP
        final = match_qp(lambda qs: self.bits(qs, preset, count), target_bits, qp_range, self.jobs, guess)
        return final, probe

    def record(self, qp: int, preset: str) -> dict:
        """The cached encode record of one point, with the I-frame split added."""
        return with_intra_split(self.encode([qp], preset)[qp], self.duration_s)

    def decode(self, qp: int, preset: str) -> YUVVideo:
        rec = self.encode([qp], preset)[qp]
        vid = decode_to_yuv(self.ffmpeg, self.work / rec["bitstream"], "vvc", self.size, self.size, True, self.fps)
        if vid.frames != self.n:
            raise RuntimeError(f"decoded {vid.frames} of {self.n} frames from {rec['bitstream']}")
        return vid

    def psnr_y_native(self, decoded: YUVVideo) -> float:
        """JVET-style PSNR-Y at the coded size against the encoder's own input."""
        self._write_y4m()
        ref = read_y4m(self.y4m)
        d = ref.y.reshape(ref.frames, -1).astype(np.float64) - decoded.y.reshape(decoded.frames, -1)
        mse = np.maximum((d * d).mean(1), 1e-10)
        return float(np.minimum(10 * np.log10(255.0 ** 2 / mse), 100.0).mean())

    def display_frames(self, decoded: YUVVideo, display: int, path: Path) -> np.ndarray:
        """Decoded frames as RGB at the display size (upscaled), in a .npy memmap at `path`."""
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(decoded.frames, display, display, 3))
        for s in range(0, decoded.frames, 64):
            rgb = yuv420_to_rgb(decoded, s, min(s + 64, decoded.frames))
            for k, f in enumerate(rgb):
                out[s + k] = resize_square(f, display, upscale=True)
        out.flush()
        return out

    def cleanup(self) -> None:
        """Remove the large Y4M (bitstreams and the cache stay for re-runs)."""
        try:
            self.y4m.unlink(missing_ok=True)
        except OSError:
            pass
        self._y4m_ready = False


__all__ = ["QP_RANGE", "RateMatch", "VvcAnchor", "match_qp", "vvc_available", "resize_square"]
