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


class PhaseVocoderStretcher:
    """The relay's stretcher until 25 Dec 2026, kept for comparison: it smears speech. On 48 cloned Spanish clips at
    1.3x, UTMOS 4.41 -> 1.31 and speaker similarity to the unstretched clip 0.74, where WSOLA keeps 4.25 / 0.92
    (tools/stretch_check.py). Use StreamStretcher (WSOLA).

    Time-stretches audio that arrives piece by piece, as the constant-delay scheduler's speed-up needs.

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


class WsolaStretcher:
    """Streaming WSOLA time-stretch (waveform-similarity overlap-add; Verhelst & Roelands, 1993), same interface as
    StreamStretcher.

    Output frames of `frame_ms` (Hann, half overlap, so the windows sum to one) are cut from the input every
    rate x hop samples, each shifted by up to `tol_ms` to where the input best continues the previous frame
    (largest cross-correlation with the previous frame's natural continuation). Whole pitch periods are copied, so
    speech keeps its timbre; the phase vocoder (StreamStretcher) smears it. Audio is emitted as soon as a frame is
    complete; the output length is len(input) / rate after `flush`. rate 1 passes audio through untouched.
    """

    def __init__(self, rate: float, sample_rate: int = 24_000, frame_ms: float = 40.0, tol_ms: float = 10.0):
        self.rate = float(rate)
        self.n = int(round(frame_ms * sample_rate / 1000)) // 2 * 2
        self.hs = self.n // 2
        self.tol = int(round(tol_ms * sample_rate / 1000))
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.n) / self.n)).astype(np.float32)
        self._in = np.zeros(0, np.float32)
        self._in0 = 0                     # input index of _in[0]
        self._pa = 0.0                    # nominal input position of the next frame
        self._prev: int | None = None     # input position of the last frame used
        self._acc = np.zeros(self.n, np.float32)
        self.consumed = 0                 # input samples received
        self.produced = 0                 # output samples emitted

    @property
    def passthrough(self) -> bool:
        return abs(self.rate - 1.0) < 1e-3

    def push(self, pcm: np.ndarray) -> np.ndarray:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self.consumed += pcm.size
        if self.passthrough:
            self.produced += pcm.size
            return pcm
        self._in = np.concatenate([self._in, pcm])
        return self._run(final=False)

    def flush(self) -> np.ndarray:
        if self.passthrough:
            return np.zeros(0, np.float32)
        self._in = np.concatenate([self._in, np.zeros(self.n + 2 * self.tol + self.hs, np.float32)])
        out = [self._run(final=True), self._acc[: self.hs].copy()]
        y = np.concatenate(out)
        want = int(round(self.consumed / self.rate)) - self.produced
        y = y[:want] if y.size >= want else np.concatenate([y, np.zeros(want - y.size, np.float32)])
        self.produced += y.size
        self._in, self._acc = np.zeros(0, np.float32), np.zeros(self.n, np.float32)
        return y

    def _run(self, final: bool) -> np.ndarray:
        n, hs, tol = self.n, self.hs, self.tol
        end = self._in0 + self._in.size
        limit = int(round(self.consumed / self.rate)) if final else None
        out = []
        while True:
            if limit is not None and self.produced + len(out) * hs >= limit:
                break
            nominal = int(round(self._pa))
            if self._prev is None:
                start = nominal
                if start + n > end:
                    break
            else:
                lo = max(self._in0, nominal - tol)
                hi = nominal + tol
                cont = self._prev + hs
                if hi + n > end or cont + n > end:
                    break
                target = self._in[cont - self._in0: cont - self._in0 + n]
                region = self._in[lo - self._in0: hi - self._in0 + n]
                corr = np.correlate(region, target, mode="valid")
                start = lo + int(np.argmax(corr))
            self._acc += self.win * self._in[start - self._in0: start - self._in0 + n]
            out.append(self._acc[:hs].copy())
            self._acc = np.concatenate([self._acc[hs:], np.zeros(hs, np.float32)])
            self._prev = start
            self._pa += hs * self.rate
        keep_from = min(self._prev if self._prev is not None else self._in0, int(self._pa) - tol)
        drop = max(0, keep_from - self._in0)
        if drop:
            self._in, self._in0 = self._in[drop:], self._in0 + drop
        y = np.concatenate(out) if out else np.zeros(0, np.float32)
        if not final:
            self.produced += y.size
        return y


# The relay's stretcher (server/stream.py), WSOLA since 26 Dec 2026: the phase vocoder made every sped-up clause sound
# synthetic (see PhaseVocoderStretcher); WSOLA keeps UTMOS 4.25 at 1.3x, 4.0 at 1.5x (tools/stretch_check.py).
StreamStretcher = WsolaStretcher


def wsola_stretch(wav: np.ndarray, rate: float, sample_rate: int = 24_000) -> np.ndarray:
    """A whole clip `rate` times faster, pitch kept (WSOLA)."""
    st = WsolaStretcher(rate, sample_rate)
    return np.concatenate([st.push(wav), st.flush()])
