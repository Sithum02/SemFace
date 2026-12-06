"""Shared helpers: finding ffmpeg, running commands, Y4M I/O, colour conversion,
decoding bitstreams to raw frames, and manifest handling.

Colour convention (used everywhere in baselines/ so that the reference and the
decoded frames go through exactly the same conversion):
  * clips are stored as 8-bit YUV 4:2:0, BT.601 limited range ("tv"), chroma
    sited at the centre of each 2x2 block (Y4M tag C420jpeg);
  * RGB <-> YUV conversion is done here in numpy, never by swscale.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Repo root = parent of baselines/
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "outputs" / "baselines"


def log(msg: str) -> None:
    """Print a time-stamped line (flushes so logs show up live in nohup/tmux)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- ffmpeg tools

def find_ffmpeg(cli_value: str | None = None) -> str:
    """ffmpeg path from --ffmpeg, else $FFMPEG, else PATH."""
    for cand in (cli_value, os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if cand and (Path(cand).is_file() or shutil.which(cand)):
            return str(cand)
    raise SystemExit("ffmpeg not found: pass --ffmpeg PATH or set the FFMPEG environment variable.")


def find_ffprobe(ffmpeg: str) -> str:
    """ffprobe next to ffmpeg, else $FFPROBE, else PATH."""
    env = os.environ.get("FFPROBE")
    if env and Path(env).is_file():
        return env
    p = Path(ffmpeg)
    for name in ("ffprobe.exe", "ffprobe"):
        sib = p.with_name(name)
        if sib.is_file():
            return str(sib)
    w = shutil.which("ffprobe")
    if w:
        return w
    raise SystemExit("ffprobe not found next to ffmpeg or on PATH (set FFPROBE).")


def ffmpeg_has(ffmpeg: str, kind: str, name: str) -> bool:
    """True if `ffmpeg -encoders` / `-decoders` lists `name`."""
    out = run([ffmpeg, "-hide_banner", f"-{kind}"], check=False).stdout
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


def run(cmd: Sequence[str], check: bool = True, cwd: str | Path | None = None,
        input_bytes: bytes | None = None, text: bool = True) -> subprocess.CompletedProcess:
    """Run a command (list form, no shell). On failure raise with the stderr tail."""
    proc = subprocess.run(list(map(str, cmd)), capture_output=True, cwd=cwd,
                          input=input_bytes, text=text if input_bytes is None else False)
    if check and proc.returncode != 0:
        err = proc.stderr if isinstance(proc.stderr, str) else proc.stderr.decode(errors="replace")
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}\n{err[-2000:]}")
    return proc


# ------------------------------------------------------------------- Y4M I/O

@dataclass
class YUVVideo:
    """8-bit YUV 4:2:0 video held in memory. y: (T,H,W); u, v: (T,H/2,W/2)."""
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    fps: float = 25.0

    @property
    def frames(self) -> int:
        return int(self.y.shape[0])

    @property
    def height(self) -> int:
        return int(self.y.shape[1])

    @property
    def width(self) -> int:
        return int(self.y.shape[2])

    def subset(self, n: int) -> "YUVVideo":
        return YUVVideo(self.y[:n], self.u[:n], self.v[:n], self.fps)


def _parse_y4m_header(line: bytes) -> dict[str, Any]:
    parts = line.decode("ascii").strip().split(" ")
    if parts[0] != "YUV4MPEG2":
        raise ValueError("not a Y4M file")
    hdr: dict[str, Any] = {"C": "420jpeg", "F": "25:1"}
    for p in parts[1:]:
        if p:
            hdr[p[0]] = p[1:]
    return hdr


def read_y4m(path: str | Path, max_frames: int | None = None) -> YUVVideo:
    """Read a 4:2:0 Y4M (8-bit, or 10-bit C420p10 which is rounded to 8-bit)."""
    data = Path(path).read_bytes()
    nl = data.index(b"\n")
    hdr = _parse_y4m_header(data[:nl])
    w, h = int(hdr["W"]), int(hdr["H"])
    cs = str(hdr.get("C", "420jpeg"))
    if not cs.startswith("420"):
        raise ValueError(f"only 4:2:0 Y4M is supported, got C{cs}")
    ten_bit = "p10" in cs
    num, den = (int(x) for x in str(hdr["F"]).split(":"))
    bps = 2 if ten_bit else 1
    cw, ch = (w + 1) // 2, (h + 1) // 2
    fsize = (w * h + 2 * cw * ch) * bps
    ys, us, vs = [], [], []
    pos = nl + 1
    dtype = np.dtype("<u2") if ten_bit else np.uint8
    while pos < len(data) and (max_frames is None or len(ys) < max_frames):
        fe = data.index(b"\n", pos)              # "FRAME[ params]\n"
        pos = fe + 1
        buf = np.frombuffer(data, dtype=dtype, count=fsize // bps, offset=pos)
        pos += fsize
        y = buf[: w * h].reshape(h, w)
        u = buf[w * h: w * h + cw * ch].reshape(ch, cw)
        v = buf[w * h + cw * ch:].reshape(ch, cw)
        ys.append(y), us.append(u), vs.append(v)
    y, u, v = np.stack(ys), np.stack(us), np.stack(vs)
    if ten_bit:
        y, u, v = (ten_to_eight(a) for a in (y, u, v))
    return YUVVideo(y, u, v, fps=num / den)


def write_y4m(path: str | Path, vid: YUVVideo) -> None:
    """Write an 8-bit 4:2:0 Y4M (BT.601 limited range, centre-sited chroma)."""
    num, den = _fps_fraction(vid.fps)
    header = (f"YUV4MPEG2 W{vid.width} H{vid.height} F{num}:{den} Ip A1:1 "
              f"C420jpeg XYSCSS=420JPEG XCOLORRANGE=LIMITED\n").encode("ascii")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        for t in range(vid.frames):
            f.write(b"FRAME\n")
            f.write(np.ascontiguousarray(vid.y[t], np.uint8).tobytes())
            f.write(np.ascontiguousarray(vid.u[t], np.uint8).tobytes())
            f.write(np.ascontiguousarray(vid.v[t], np.uint8).tobytes())


def write_raw_yuv(path: str | Path, vid: YUVVideo) -> None:
    """Planar 8-bit I420 raw file (for CLI encoders that do not read Y4M)."""
    with open(path, "wb") as f:
        for t in range(vid.frames):
            f.write(vid.y[t].tobytes()), f.write(vid.u[t].tobytes()), f.write(vid.v[t].tobytes())


def _fps_fraction(fps: float) -> tuple[int, int]:
    if abs(fps - round(fps)) < 1e-6:
        return int(round(fps)), 1
    from fractions import Fraction
    fr = Fraction(fps).limit_denominator(1001)
    return fr.numerator, fr.denominator


def ten_to_eight(a: np.ndarray) -> np.ndarray:
    """10-bit -> 8-bit with rounding. Inverse of ffmpeg's 8->10 (x << 2)."""
    return np.clip((a.astype(np.int32) + 2) >> 2, 0, 255).astype(np.uint8)


# ----------------------------------------------------------- colour conversion
# BT.601 limited range. Y in [16,235], Cb/Cr in [16,240].
_KR, _KB = 0.299, 0.114
_KG = 1.0 - _KR - _KB


def rgb_to_yuv420(rgb: np.ndarray) -> YUVVideo:
    """(T,H,W,3) uint8 RGB -> YUV 4:2:0 (chroma = mean of each 2x2 block)."""
    T, H, W, _ = rgb.shape
    if H % 2 or W % 2:
        raise ValueError("frame size must be even")
    ys = np.empty((T, H, W), np.uint8)
    us = np.empty((T, H // 2, W // 2), np.uint8)
    vs = np.empty_like(us)
    for t in range(T):                                    # per frame keeps memory small
        f = rgb[t].astype(np.float32) / 255.0
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        yl = _KR * r + _KG * g + _KB * b
        cb = (b - yl) / (2 * (1 - _KB))
        cr = (r - yl) / (2 * (1 - _KR))
        ys[t] = np.clip(np.rint(16 + 219 * yl), 0, 255)
        cb = cb.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
        cr = cr.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
        us[t] = np.clip(np.rint(128 + 224 * cb), 0, 255)
        vs[t] = np.clip(np.rint(128 + 224 * cr), 0, 255)
    return YUVVideo(ys, us, vs)


def _upsample2(c: np.ndarray) -> np.ndarray:
    """Centre-sited 2x bilinear upsampling (weights 3/4, 1/4) of (..., h, w)."""
    def up(a: np.ndarray, axis: int) -> np.ndarray:
        n = a.shape[axis]
        prev = np.take(a, np.r_[0, np.arange(n - 1)], axis=axis)
        nxt = np.take(a, np.r_[np.arange(1, n), n - 1], axis=axis)
        even = 0.75 * a + 0.25 * prev
        odd = 0.75 * a + 0.25 * nxt
        out = np.stack([even, odd], axis=axis + 1)
        shape = list(a.shape)
        shape[axis] = 2 * n
        return out.reshape(shape)
    return up(up(c, c.ndim - 2), c.ndim - 1)


def yuv420_to_rgb(vid: YUVVideo, start: int = 0, stop: int | None = None) -> np.ndarray:
    """YUV 4:2:0 -> (T,H,W,3) uint8 RGB for frames [start, stop)."""
    stop = vid.frames if stop is None else stop
    out = np.empty((stop - start, vid.height, vid.width, 3), np.uint8)
    for i, t in enumerate(range(start, stop)):
        yl = (vid.y[t].astype(np.float32) - 16) / 219
        cb = _upsample2((vid.u[t].astype(np.float32) - 128) / 224)
        cr = _upsample2((vid.v[t].astype(np.float32) - 128) / 224)
        r = yl + 2 * (1 - _KR) * cr
        b = yl + 2 * (1 - _KB) * cb
        g = (yl - _KR * r - _KB * b) / _KG
        out[i] = np.clip(np.rint(np.stack([r, g, b], -1) * 255), 0, 255)
    return out


# ------------------------------------------------------------------ decoding

def decode_to_yuv(ffmpeg: str, bitstream: str | Path, es_format: str, width: int, height: int,
                  ten_bit: bool, fps: float = 25.0) -> YUVVideo:
    """Decode an elementary stream with ffmpeg into memory (no frame dropping/duplication)."""
    pix = "yuv420p10le" if ten_bit else "yuv420p"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", es_format, "-i", str(bitstream),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"decode failed: {bitstream}\n{proc.stderr.decode(errors='replace')[-1500:]}")
    bps = 2 if ten_bit else 1
    cw, ch = width // 2, height // 2
    fsize = (width * height + 2 * cw * ch) * bps
    n = len(proc.stdout) // fsize
    dtype = np.dtype("<u2") if ten_bit else np.uint8
    buf = np.frombuffer(proc.stdout[: n * fsize], dtype=dtype).reshape(n, -1)
    y = buf[:, : width * height].reshape(n, height, width)
    u = buf[:, width * height: width * height + cw * ch].reshape(n, ch, cw)
    v = buf[:, width * height + cw * ch:].reshape(n, ch, cw)
    if ten_bit:
        y, u, v = ten_to_eight(y), ten_to_eight(u), ten_to_eight(v)
    return YUVVideo(np.ascontiguousarray(y), np.ascontiguousarray(u), np.ascontiguousarray(v), fps)


# ------------------------------------------------------------------ manifests

def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, obj: Any) -> None:
    """Write JSON atomically (temp file + rename) so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def load_manifest(path: str | Path) -> dict:
    """Load a clip manifest and resolve its relative paths against the manifest's folder."""
    path = Path(path).resolve()
    man = load_json(path)
    base = path.parent
    for c in man["clips"]:
        for key in ("y4m", "rgb444", "png_dir"):
            if c.get(key):
                c[key + "_abs"] = str((base / c[key]).resolve())
    man["_path"] = str(path)
    return man


def write_csv(path: str | Path, rows: list[dict], first_cols: Sequence[str] = ()) -> None:
    """Tidy CSV with the union of all keys; `first_cols` come first."""
    import csv
    keys: list[str] = [k for k in first_cols if any(k in r for r in rows)]
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in keys})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.6g}"
    return "" if v is None else v


def read_csv(path: str | Path) -> list[dict]:
    """Read a CSV; numeric-looking fields become floats."""
    import csv
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: _num(v) for k, v in r.items()})
    return rows


def _num(v: str) -> Any:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except ValueError:
        return v


def ensure_import_path() -> None:
    """Allow `python baselines/x.py` (not only `python -m baselines.x`)."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
