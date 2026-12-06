"""Video and audio I/O for the data pipeline, with PyAV only.

Why PyAV and not an ffmpeg binary: the training server has no sudo, and the
PyAV wheel bundles FFmpeg with libx264. So probing, decoding, the 25 fps
conversion, H.264 encoding and audio resampling all work after a plain
`uv pip install av`, the same on the laptop, the server and Kaggle.

Why 25 fps: the motion code is sent at 25 fps, HDTF and most lip-sync models
(SyncNet, Wav2Lip, the LSE-C/D metrics) work at 25 fps, and at 25 fps one
video frame is exactly 640 samples of 16 kHz audio, so frames and audio
line up without rounding.

The rate conversion picks, for every output time k/25 s, the source frame
nearest in time (like ffmpeg's fps filter). Frames are never blended, so
every training frame is a real camera frame.
"""
from __future__ import annotations

import os
import statistics
import wave
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

TARGET_FPS = 25
AUDIO_RATE = 16000
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v")


def tmp_path(path: Path) -> Path:
    """Where to write `path` before the final rename. Same folder (so the
    rename is atomic), same extension (so encoders infer the format)."""
    path = Path(path)
    return path.with_name(f".tmp-{path.name}")


# ── probe ────────────────────────────────────────────────────────────────────

@dataclass
class ProbeInfo:
    path: str
    width: int                    # as displayed (after rotation)
    height: int
    fps: float                    # average frame rate from the container
    duration_s: float
    frames: int                   # container's frame count, or an estimate
    codec: str
    rotation: int                 # degrees, from the display matrix (0 for most files)
    has_audio: bool
    audio_rate: int = 0
    audio_channels: int = 0
    audio_codec: str = ""
    size_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def probe(path: str | Path) -> ProbeInfo:
    """Read the stream parameters. Decodes the first video frame only, because
    the rotation and the true frame size live on frames, not on the stream."""
    import av
    path = Path(path)
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError(f"{path} has no video stream")
        v = c.streams.video[0]
        rate = v.average_rate or v.guessed_rate or v.base_rate
        fps = float(rate) if rate else 0.0
        if v.duration is not None and v.time_base is not None:
            dur = float(v.duration * v.time_base)
        elif c.duration is not None:
            dur = c.duration / 1e6                    # av.time_base is microseconds
        else:
            dur = 0.0
        frames = int(v.frames or 0) or int(round(dur * fps))
        w, h, rot = v.codec_context.width, v.codec_context.height, 0
        for frame in c.decode(v):
            w, h, rot = frame.width, frame.height, int(getattr(frame, "rotation", 0) or 0)
            break
        if _quarter_turns(rot) % 2:
            w, h = h, w
        a = c.streams.audio[0] if c.streams.audio else None
        return ProbeInfo(str(path), int(w), int(h), fps, dur, frames, v.codec_context.name, rot,
                         a is not None, int(a.rate or 0) if a else 0, int(a.channels or 0) if a else 0,
                         a.codec_context.name if a else "", path.stat().st_size)


def _quarter_turns(rotation: int) -> int:
    """Display-matrix rotation (degrees, counter-clockwise) -> np.rot90 k."""
    return int(round(rotation / 90.0)) % 4


# ── constant-rate frame reader ───────────────────────────────────────────────

class NearestFrameResampler:
    """Streaming nearest-frame rate conversion.

    Feed the source frame times in order with push(); each call returns the
    output indices k whose time k/fps is nearer to the *previous* source frame
    than to this one. flush() returns the rest for the last frame, up to that
    frame's end time. Times are taken relative to the first frame, so output
    frame 0 is always source frame 0."""

    def __init__(self, fps: float = TARGET_FPS) -> None:
        self.step = 1.0 / float(fps)
        self.k = 0
        self.t0: Optional[float] = None
        self.prev_t = 0.0
        self._dts: list[float] = []

    def push(self, t: float) -> list[int]:
        if self.t0 is None:
            self.t0 = float(t)
            return []
        t = float(t) - self.t0
        if t <= self.prev_t:                      # repeated or out-of-order stamp
            t = self.prev_t + 1e-6
        mid = 0.5 * (self.prev_t + t)
        out = self._emit_until(mid)
        self._dts.append(t - self.prev_t)
        self.prev_t = t
        return out

    def flush(self, frame_duration: Optional[float] = None) -> list[int]:
        if self.t0 is None:
            return []
        d = frame_duration or (statistics.median(self._dts) if self._dts else self.step)
        return self._emit_until(self.prev_t + d)

    def _emit_until(self, t_end: float) -> list[int]:
        out = []
        while self.k * self.step < t_end - 1e-9:
            out.append(self.k)
            self.k += 1
        return out


class ConstantRateReader:
    """Iterate a video as (k, source_index, rgb uint8 HxWx3) at a constant fps.

        reader = ConstantRateReader("clip.mp4", fps=25)
        for k, src_i, rgb in reader: ...
        reader.t0      # time (s) of the first source frame, for aligning audio

    Two readers over the same file give the same frames, so the pipeline can
    track in one pass and crop in a second without holding frames in memory.
    Only frames that are used are converted to RGB."""

    def __init__(self, path: str | Path, fps: float = TARGET_FPS, *, threads: int = 1,
                 max_frames: Optional[int] = None, autorotate: bool = True) -> None:
        self.path, self.fps, self.threads = str(path), float(fps), int(threads)
        self.max_frames, self.autorotate = max_frames, autorotate
        self.t0: Optional[float] = None
        self.source_frames = 0

    def __iter__(self) -> Iterator[tuple[int, int, np.ndarray]]:
        import av
        res = NearestFrameResampler(self.fps)
        with av.open(self.path) as c:
            v = c.streams.video[0]
            v.thread_type = "AUTO"
            v.codec_context.thread_count = max(1, self.threads)
            nominal = float(v.average_rate or v.guessed_rate or self.fps)
            prev, prev_i, prev_rgb = None, -1, None
            n_out = 0
            for i, frame in enumerate(c.decode(v)):
                t = frame.time if frame.time is not None else i / nominal
                if self.t0 is None:
                    self.t0 = float(t)
                self.source_frames = i + 1
                for k in res.push(t):
                    if prev_rgb is None:
                        prev_rgb = self._rgb(prev)
                    yield k, prev_i, prev_rgb
                    n_out += 1
                    if self.max_frames is not None and n_out >= self.max_frames:
                        return
                prev, prev_i, prev_rgb = frame, i, None
            if prev is not None:
                for k in res.flush(1.0 / nominal if nominal > 0 else None):
                    if prev_rgb is None:
                        prev_rgb = self._rgb(prev)
                    yield k, prev_i, prev_rgb
                    n_out += 1
                    if self.max_frames is not None and n_out >= self.max_frames:
                        return

    def _rgb(self, frame) -> np.ndarray:
        rgb = frame.to_ndarray(format="rgb24")
        rot = int(getattr(frame, "rotation", 0) or 0) if self.autorotate else 0
        if rot:
            rgb = np.ascontiguousarray(np.rot90(rgb, _quarter_turns(rot)))
        return rgb


# ── H.264 writer ─────────────────────────────────────────────────────────────

class H264Writer:
    """RGB frames -> H.264 mp4 (yuv420p), written to a temp file and renamed
    on close(), so a crash never leaves a file that looks finished.

    CRF 18 is visually near-lossless for talking heads. A keyframe every
    `gop` frames (1 s at 25 fps) lets a training data loader seek to any
    frame by decoding at most 24 others."""

    def __init__(self, path: str | Path, fps: float = TARGET_FPS, *, crf: int = 18,
                 preset: str = "medium", gop: int = 25, threads: int = 1) -> None:
        import av
        self.av = av
        self.path = Path(path)
        self.tmp = tmp_path(self.path)
        self.tmp.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.tmp), mode="w", format="mp4")
        self.rate = Fraction(fps).limit_denominator(1000)
        self.opts = {"crf": str(crf), "preset": preset, "g": str(gop)}
        self.threads = max(1, int(threads))
        self.stream = None
        self.frames = 0

    def write(self, rgb: np.ndarray) -> None:
        if self.stream is None:
            h, w = rgb.shape[:2]
            if w % 2 or h % 2:
                raise ValueError(f"H.264 yuv420p needs even sizes, got {w}x{h}")
            s = self.container.add_stream("libx264", rate=self.rate)
            s.width, s.height, s.pix_fmt = w, h, "yuv420p"
            s.options = dict(self.opts)
            s.codec_context.thread_count = self.threads
            self.stream = s
        frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb[..., :3]), format="rgb24")
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.frames += 1

    def close(self) -> Path:
        if self.stream is not None:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        self.container.close()
        os.replace(self.tmp, self.path)
        return self.path

    def abort(self) -> None:
        try:
            self.container.close()
        except Exception:
            pass
        self.tmp.unlink(missing_ok=True)

    def __enter__(self) -> "H264Writer":
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


# ── audio ────────────────────────────────────────────────────────────────────

def read_audio(path: str | Path, *, start_s: float, n_samples: int,
               rate: int = AUDIO_RATE) -> Optional[np.ndarray]:
    """First audio stream -> int16 mono at `rate`, exactly `n_samples` long,
    with sample 0 at time `start_s` (the first video frame), so video frame k
    covers samples [k * rate/fps, (k+1) * rate/fps). Gaps are zero-padded.
    None if the file has no audio."""
    import av
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        a = c.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        chunks: list[np.ndarray] = []
        first_t: Optional[float] = None
        for frame in c.decode(a):
            if first_t is None:
                first_t = float(frame.time) if frame.time is not None else 0.0
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    x = np.concatenate(chunks).astype(np.int16) if chunks else np.zeros(0, np.int16)
    offset = int(round(((first_t or 0.0) - start_s) * rate))
    if offset > 0:
        x = np.concatenate([np.zeros(offset, np.int16), x])
    elif offset < 0:
        x = x[-offset:]
    if len(x) < n_samples:
        x = np.concatenate([x, np.zeros(n_samples - len(x), np.int16)])
    return x[:n_samples]


def write_wav(path: str | Path, samples: np.ndarray, rate: int = AUDIO_RATE) -> Path:
    """int16 mono -> 16-bit PCM wav, written via a temp file."""
    path = Path(path)
    tmp = tmp_path(path)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(np.asarray(samples, "<i2").tobytes())
    os.replace(tmp, path)
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit mono wav -> (int16 samples, rate)."""
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").copy(), w.getframerate()


def count_frames(path: str | Path) -> int:
    """Decode a file and count its frames (used by checks and tests)."""
    import av
    with av.open(str(path)) as c:
        return sum(1 for _ in c.decode(c.streams.video[0]))


__all__ = ["TARGET_FPS", "AUDIO_RATE", "VIDEO_EXTS", "ProbeInfo", "probe", "NearestFrameResampler",
           "ConstantRateReader", "H264Writer", "read_audio", "write_wav", "read_wav", "count_frames",
           "tmp_path"]
