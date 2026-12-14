# coding: utf-8
"""Neural noise suppression for the microphone: RNNoise, after the echo canceller.

Why (14 Dec 2026): the first outdoor call, in rain and street noise, was hard to follow. The classic suppressor in
dsp.py (MCRA noise floor + Wiener gain) learns a *steady* background over about a second; rain drops, traffic and
wind change faster than that, so most of them got through. RNNoise (Valin 2018, Xiph) is a small recurrent network
trained on speech in many kinds of noise: it removes non-stationary noise frame by frame and adds 20 ms
(measured 15 Dec 2026).

Where it sits (dsp.VoiceProcessor): mic -> echo canceller (linear filter + residual-echo suppression + comfort
noise; its own stationary NS off) -> RNNoise -> automatic gain. The comfort noise the echo stage puts back is
background-shaped noise, so RNNoise treats it like the rest of the background; nothing fights.

Streaming: RNNoise runs at 48 kHz on 480-sample (10 ms) frames and keeps its state across frames. The mic chunks
(20 ms at the mic's own rate) go through dsp._HopStream: streaming polyphase resamplers both ways, fixed 10 ms
hops, constant latency (10 ms of RNNoise's overlap-add + ~2 ms of resampling, and at most one more hop, once, if
the chunk sizes ever leave the output short). ``latency_ms`` gives the exact figure.

The library: the pyrnnoise wheel (pip install pyrnnoise==0.4.6) ships rnnoise.dll / librnnoise.so /
librnnoise.dylib. We load that file with ctypes ourselves rather than ``import pyrnnoise``, whose package import
pulls in audiolab and its FFmpeg bindings for file I/O we do not use. SEMFACE_RNNOISE_LIB overrides the path.
Missing library -> DenoiserUnavailable, and the caller falls back to the classic suppressor (dsp.py).

DeepFilterNet 3 (--denoise deepfilter) is in denoise_df.py: see there for what it costs and why it is not the
default.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import threading
from typing import Optional

import numpy as np

from .dsp import _HopStream, _sanitize

__all__ = ["DENOISERS", "DEFAULT_DENOISER", "DENOISER_LABELS", "DenoiserUnavailable", "RNNoiseDenoiser", "make_denoiser",
           "rnnoise_available"]

# The mic denoisers a call can use. "classic": dsp.py's stationary suppressor alone; "off": none.
DENOISERS = ("rnnoise", "deepfilter", "classic", "off")
DEFAULT_DENOISER = "rnnoise"
DENOISER_LABELS = {"rnnoise": "Strong (RNNoise)", "deepfilter": "DeepFilterNet (not ready)",
                   "classic": "Light (steady noise only)", "off": "Off"}


class DenoiserUnavailable(RuntimeError):
    """The denoiser's library or model is not installed here."""


_LIB = None
_LIB_LOCK = threading.Lock()


def _rnnoise_lib_path() -> Optional[str]:
    env = os.environ.get("SEMFACE_RNNOISE_LIB")
    if env:
        return env
    spec = importlib.util.find_spec("pyrnnoise")       # finds the package without importing it
    if spec is None or not spec.submodule_search_locations:
        return None
    folder = list(spec.submodule_search_locations)[0]
    name = {"Windows": "rnnoise.dll", "Darwin": "librnnoise.dylib"}.get(platform.system(), "librnnoise.so")
    path = os.path.join(folder, name)
    return path if os.path.exists(path) else None


def _load_rnnoise():
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        path = _rnnoise_lib_path()
        if path is None:
            raise DenoiserUnavailable("RNNoise is not installed (pip install pyrnnoise==0.4.6)")
        try:
            lib = ctypes.CDLL(path)
        except OSError as exc:
            raise DenoiserUnavailable(f"RNNoise library {path} could not be loaded: {exc}") from exc
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_destroy.restype = None
        lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                              ctypes.POINTER(ctypes.c_float)]
        lib.rnnoise_process_frame.restype = ctypes.c_float
        lib.rnnoise_get_frame_size.restype = ctypes.c_int
        if lib.rnnoise_get_frame_size() != RNNoiseDenoiser.FRAME:
            raise DenoiserUnavailable(f"unexpected RNNoise frame size {lib.rnnoise_get_frame_size()}")
        _LIB = lib
        return lib


def rnnoise_available() -> bool:
    try:
        _load_rnnoise()
        return True
    except DenoiserUnavailable:
        return False


class RNNoiseDenoiser:
    """Streaming RNNoise at any io rate: process(chunk) -> same length, noise removed, constant latency.

    ``bypass`` (any thread, read once per 10 ms frame): pass the signal through with the same delay, so the
    output stays continuous and in step when the denoiser is switched off and on mid-call."""

    RATE = 48000
    FRAME = 480                 # 10 ms at 48 kHz
    DELAY_FRAMES = 2            # RNNoise's own output delay (measured)
    SCALE = 32768.0             # RNNoise works on int16-scaled floats

    def __init__(self, io_rate: int):
        self._lib = _load_rnnoise()
        self.io_rate = int(io_rate)
        self._state = self._lib.rnnoise_create(None)
        if not self._state:
            raise DenoiserUnavailable("rnnoise_create failed")
        # RNNoise's output comes 2 frames (20 ms) after its input: measured on 15 Dec 2026 by cross-correlating clean
        # speech with the output (true 32 ms in total against the echo stage's 12). Counted here so the reported
        # latency is the true one (lip sync and the evaluation's alignment rely on it).
        self._stream = _HopStream(self.io_rate, self.RATE, self.FRAME, self.DELAY_FRAMES * self.FRAME)
        self._hist = [np.zeros(self.FRAME) for _ in range(self.DELAY_FRAMES)]   # bypass keeps the same delay
        self._frame = np.zeros(self.FRAME, np.float32)
        self._ptr = self._frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.bypass = False
        self.speech_prob = 0.0                     # RNNoise's voice-activity estimate for the last frame
        self._lock = threading.Lock()

    def process(self, pcm) -> np.ndarray:
        x = _sanitize(pcm)
        with self._lock:
            y = self._stream.run(x, self._hop)
        return y.astype(np.float32)

    def _hop(self, blk: np.ndarray) -> np.ndarray:
        if self.bypass:                             # same delay as RNNoise, so switching never jumps
            self._hist.append(blk.copy())
            return self._hist.pop(0)
        np.multiply(blk, self.SCALE, out=self._frame, casting="unsafe")
        self.speech_prob = float(self._lib.rnnoise_process_frame(self._state, self._ptr, self._ptr))
        return np.clip(self._frame.astype(np.float64) / self.SCALE, -1.0, 1.0)

    @property
    def latency_ms(self) -> float:
        return self._stream.latency * 1000.0 / self.io_rate

    @property
    def latency_samples(self) -> float:
        return self._stream.latency

    def reset(self) -> None:
        with self._lock:
            self._lib.rnnoise_destroy(self._state)
            self._state = self._lib.rnnoise_create(None)
            self._stream.reset()

    def close(self) -> None:
        with self._lock:
            if self._state:
                self._lib.rnnoise_destroy(self._state)
                self._state = None

    def __del__(self):
        try:
            if getattr(self, "_state", None):
                self._lib.rnnoise_destroy(self._state)
                self._state = None
        except Exception:
            pass


def make_denoiser(kind: str, io_rate: int):
    """(denoiser or None, notice or None) for --denoise `kind`. "classic"/"off" -> (None, None): dsp.py's own
    suppressor, or nothing. A neural one that is not installed here falls back to "classic" with a notice."""
    kind = (kind or DEFAULT_DENOISER).lower()
    if kind not in DENOISERS:
        raise ValueError(f"unknown denoiser {kind!r}; choose from {DENOISERS}")
    if kind in ("classic", "off"):
        return None, None
    try:
        if kind == "rnnoise":
            return RNNoiseDenoiser(io_rate), None
        # The streaming DeepFilterNet (denoise_df.py) failed the 15 Dec 2026 check: its output scored at the floor
        # (PESQ ~1.05, ESTOI ~0.10 on public speech in rain and street noise) and it ran slower than real time on
        # one server CPU thread (1.57 s per second). Off until fixed; SEMFACE_DF_EXPERIMENTAL=1 tries it anyway.
        if os.environ.get("SEMFACE_DF_EXPERIMENTAL") != "1":
            raise DenoiserUnavailable("DeepFilterNet is not ready yet (failed the quality check)")
        from .denoise_df import DeepFilterDenoiser
        return DeepFilterDenoiser(io_rate), None
    except Exception as exc:                        # missing or broken install: never take the call down
        return None, f"{kind} noise suppression unavailable ({exc}); using the classic one"
