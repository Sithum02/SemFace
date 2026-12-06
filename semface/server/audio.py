"""Small streaming audio helpers for the relay: resampling, exact 20 ms framing, time-stretching."""
from __future__ import annotations

import numpy as np

from .protocol import FRAME_SAMPLES


class Resampler:
    """Streaming mono resampler (24 kHz Opus -> 16 kHz for Whisper), keeping filter state across chunks.

    Uses soxr when installed (as the conference app does), else scipy's polyphase filter per chunk.
    """

    def __init__(self, src_rate: int, dst_rate: int):
        self.src_rate, self.dst_rate = int(src_rate), int(dst_rate)
        self._stream = None
        if self.src_rate != self.dst_rate:
            try:
                import soxr

                self._stream = soxr.ResampleStream(self.src_rate, self.dst_rate, 1, dtype="float32", quality="HQ")
            except ImportError:
                self._stream = None

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        pcm = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        if self.src_rate == self.dst_rate or pcm.size == 0:
            return pcm
        if self._stream is not None:
            return self._stream.resample_chunk(pcm)
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(self.src_rate, self.dst_rate)
        return resample_poly(pcm, self.dst_rate // g, self.src_rate // g).astype(np.float32)


class FrameRechunker:
    """Cuts a stream of audio pieces of any length into exact `frame`-sample frames (480 = 20 ms at 24 kHz)."""

    def __init__(self, frame: int = FRAME_SAMPLES):
        self.frame = frame
        self._buf = np.zeros(0, np.float32)

    @property
    def pending(self) -> int:
        return int(self._buf.size)

    def push(self, pcm: np.ndarray) -> list[np.ndarray]:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        buf = np.concatenate([self._buf, pcm]) if self._buf.size else pcm
        n = buf.size // self.frame
        frames = [buf[i * self.frame:(i + 1) * self.frame].copy() for i in range(n)]
        self._buf = buf[n * self.frame:].copy()
        return frames

    def flush(self) -> np.ndarray | None:
        """The leftover samples zero-padded to one frame, or None if nothing is left."""
        if self._buf.size == 0:
            return None
        out = np.zeros(self.frame, np.float32)
        out[: self._buf.size] = self._buf
        self._buf = np.zeros(0, np.float32)
        return out


def _stretch(wav: np.ndarray, rate: float) -> np.ndarray:
    """librosa phase vocoder, `rate` times faster with pitch kept; any input length."""
    import librosa

    n = wav.size
    padded = wav if n >= 4096 else np.pad(wav, (0, 4096 - n))
    y = librosa.effects.time_stretch(padded.astype(np.float32, copy=False), rate=rate).astype(np.float32)
    return y if n >= 4096 else y[: int(round(n / rate))]


class StreamStretcher:
    """Time-stretches audio that arrives piece by piece, as the constant-delay scheduler's speed-up needs.

    semface.speech.live.scheduler.time_stretch works on whole units. Here each piece is stretched with
    `context` samples of already-emitted audio before it and `hold` samples of itself held back for
    the next call, so only the interior of every stretched buffer is emitted (no edge artefacts), and
    consecutive outputs overlap by `fade` samples that are cross-faded. The total output is
    len(input) / rate to within a few samples. rate 1 passes audio through untouched.
    """

    def __init__(self, rate: float, context: int = 2048, hold: int = 2048, fade: int = 256):
        self.rate = float(rate)
        self.context, self.hold, self.fade = context, hold, fade
        self._ctx = np.zeros(0, np.float32)
        self._held = np.zeros(0, np.float32)
        self._tail = np.zeros(0, np.float32)
        self.consumed = 0  # input samples emitted (as stretched audio)
        self.produced = 0  # output samples emitted

    @property
    def passthrough(self) -> bool:
        return abs(self.rate - 1.0) < 1e-3

    def push(self, pcm: np.ndarray) -> np.ndarray:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if self.passthrough:
            self.consumed += pcm.size
            self.produced += pcm.size
            return pcm
        data = np.concatenate([self._held, pcm])
        if data.size <= self.hold:
            self._held = data
            return np.zeros(0, np.float32)
        emit_in, self._held = data[: -self.hold], data[-self.hold:]
        buf = np.concatenate([self._ctx, emit_in, self._held])
        y = _stretch(buf, self.rate)
        a = int(round(self._ctx.size / self.rate))
        b = int(round((self._ctx.size + emit_in.size) / self.rate))
        extra = min(self.fade, max(0, y.size - b))
        out = self._crossfade(y[a: b + extra].copy())
        self._tail = out[out.size - extra:].copy() if extra else np.zeros(0, np.float32)
        out = out[: out.size - extra]
        self._ctx = np.concatenate([self._ctx, emit_in])[-self.context:]
        self.consumed += emit_in.size
        self.produced += out.size
        return out

    def flush(self) -> np.ndarray:
        if self.passthrough:
            return np.zeros(0, np.float32)
        if self._held.size == 0:
            out, self._tail = self._tail, np.zeros(0, np.float32)
            self.produced += out.size
            return out
        buf = np.concatenate([self._ctx, self._held])
        y = _stretch(buf, self.rate)
        out = self._crossfade(y[int(round(self._ctx.size / self.rate)):].copy())
        self.consumed += self._held.size
        self.produced += out.size
        self._ctx = self._held = self._tail = np.zeros(0, np.float32)
        return out

    def _crossfade(self, out: np.ndarray) -> np.ndarray:
        """Blend the previous call's overlap into the start of this output."""
        n = min(self._tail.size, out.size)
        if n:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            out[:n] = self._tail[:n] * (1 - ramp) + out[:n] * ramp
        return out
