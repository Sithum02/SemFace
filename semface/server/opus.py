"""Opus voice codec: 24 kHz mono, 20 ms packets.

Adapted from the team's conference app (D:/FYP/FOMM/fomm_conference/opus_codec.py, "identical on the
server and in the app"), so packets are bit-compatible with it. The difference is where libopus is
found, so the server needs no root rights (no `sudo apt install libopus0`):

  1. the file named by the environment variable SEMFACE_LIBOPUS;
  2. PyOgg (`pip install PyOgg`), as the app does;
  3. the system library (ctypes.util.find_library("opus"), or libopus.so.0);
  4. the copy of libopus that PyAV wheels bundle (`pip install av`: site-packages/av.libs/libopus*).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import glob
import importlib.util
import os
import sys

import numpy as np

SAMPLE_RATE = 24_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480
MAX_PACKET = 1500
_MAX_DECODE = SAMPLE_RATE * 120 // 1000  # longest Opus frame (120 ms)

_APPLICATION_VOIP = 2048
_SET_BITRATE = 4002


class _RawOpus:
    """The handful of libopus calls used here, bound by hand."""

    OPUS_APPLICATION_VOIP = _APPLICATION_VOIP
    OPUS_SET_BITRATE_REQUEST = _SET_BITRATE

    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        c = ctypes
        lib.opus_encoder_create.restype = c.c_void_p
        lib.opus_encoder_create.argtypes = [c.c_int32, c.c_int, c.c_int, c.POINTER(c.c_int)]
        lib.opus_decoder_create.restype = c.c_void_p
        lib.opus_decoder_create.argtypes = [c.c_int32, c.c_int, c.POINTER(c.c_int)]
        lib.opus_encode.restype = c.c_int32
        lib.opus_encode.argtypes = [c.c_void_p, c.POINTER(c.c_int16), c.c_int, c.POINTER(c.c_ubyte), c.c_int32]
        lib.opus_decode.restype = c.c_int
        lib.opus_decode.argtypes = [c.c_void_p, c.POINTER(c.c_ubyte), c.c_int32, c.POINTER(c.c_int16), c.c_int, c.c_int]
        lib.opus_encoder_destroy.argtypes = [c.c_void_p]
        lib.opus_decoder_destroy.argtypes = [c.c_void_p]
        self.path = path
        self._lib = lib
        self.opus_encoder_create = lib.opus_encoder_create
        self.opus_decoder_create = lib.opus_decoder_create
        self.opus_encode = lib.opus_encode
        self.opus_decode = lib.opus_decode
        # Variadic, so no argtypes: wrap the handle, which ctypes would otherwise pass as a 32-bit
        # int, truncating the pointer (segfault on 64-bit).
        self.opus_encoder_ctl = lambda enc, request, value: lib.opus_encoder_ctl(c.c_void_p(enc), request, value)
        self.opus_encoder_destroy = lib.opus_encoder_destroy
        self.opus_decoder_destroy = lib.opus_decoder_destroy


def _pyav_libopus() -> list[str]:
    """libopus files bundled inside an installed PyAV wheel (Linux, Windows, macOS layouts)."""
    spec = importlib.util.find_spec("av")
    if spec is None or not spec.origin:
        return []
    pkg = os.path.dirname(spec.origin)
    site = os.path.dirname(pkg)
    patterns = [os.path.join(site, "av.libs", "libopus*"), os.path.join(site, "pyav.libs", "libopus*"),
                os.path.join(pkg, ".dylibs", "libopus*"), os.path.join(pkg, "libopus*")]
    return sorted(p for pat in patterns for p in glob.glob(pat))


def library_candidates() -> list[str]:
    out = []
    env = os.environ.get("SEMFACE_LIBOPUS")
    if env:
        out.append(env)
    found = ctypes.util.find_library("opus")
    if found:
        out.append(found)
    if sys.platform.startswith("linux"):
        out.append("libopus.so.0")
    out.extend(_pyav_libopus())
    return out


_lib = None
_source = None


def _opus():
    global _lib, _source
    if _lib is not None:
        return _lib
    errors = []
    env = os.environ.get("SEMFACE_LIBOPUS")
    if not env:
        try:
            import pyogg.opus as lib  # noqa: F401
            _lib, _source = lib, "PyOgg"
            return _lib
        except Exception as exc:
            errors.append(f"PyOgg: {exc}")
    for path in library_candidates():
        try:
            _lib, _source = _RawOpus(path), path
            return _lib
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    raise RuntimeError(
        "Opus is not available. Any one of: `pip install av` (bundles libopus), `pip install PyOgg`, "
        "`sudo apt install libopus0`, or SEMFACE_LIBOPUS=/path/to/libopus.so. Tried: " + "; ".join(errors))


def opus_source() -> str:
    """Where libopus was loaded from (loads it if needed)."""
    _opus()
    return str(_source)


class OpusEncoder:
    """float32 mono, exactly FRAME_SAMPLES per call -> one Opus packet."""

    def __init__(self, bitrate_kbps: float = 24.0):
        self._op = op = _opus()
        err = ctypes.c_int(0)
        application = getattr(op, "OPUS_APPLICATION_VOIP", _APPLICATION_VOIP)
        self._enc = op.opus_encoder_create(SAMPLE_RATE, 1, application, ctypes.byref(err))
        if err.value != 0 or not self._enc:
            raise RuntimeError(f"Opus encoder creation failed ({err.value})")
        self.bitrate_kbps = 0.0
        self.set_bitrate(bitrate_kbps)
        self._buf = (ctypes.c_ubyte * MAX_PACKET)()

    def set_bitrate(self, kbps: float) -> None:
        """Change the target bitrate between two frames (not from another thread while encoding)."""
        op = self._op
        op.opus_encoder_ctl(self._enc, getattr(op, "OPUS_SET_BITRATE_REQUEST", _SET_BITRATE),
                            ctypes.c_int(int(kbps * 1000)))
        self.bitrate_kbps = float(kbps)

    def encode(self, pcm: np.ndarray) -> bytes:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if pcm.size != FRAME_SAMPLES:
            raise ValueError(f"need {FRAME_SAMPLES} samples per Opus frame, got {pcm.size}")
        s16 = np.ascontiguousarray(np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16))
        ptr = s16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        n = self._op.opus_encode(self._enc, ptr, FRAME_SAMPLES, self._buf, MAX_PACKET)
        if n < 0:
            raise RuntimeError(f"opus_encode failed ({n})")
        return bytes(bytearray(self._buf[:n]))

    def __del__(self):
        try:
            if self._enc and hasattr(self._op, "opus_encoder_destroy"):
                self._op.opus_encoder_destroy(self._enc)
        except Exception:
            pass


class OpusDecoder:
    """One Opus packet -> float32 mono at 24 kHz. Keeps decoder state: one instance per incoming stream."""

    def __init__(self):
        self._op = op = _opus()
        err = ctypes.c_int(0)
        self._dec = op.opus_decoder_create(SAMPLE_RATE, 1, ctypes.byref(err))
        if err.value != 0 or not self._dec:
            raise RuntimeError(f"Opus decoder creation failed ({err.value})")
        self._out = np.zeros(_MAX_DECODE, dtype=np.int16)

    def decode(self, payload: bytes) -> np.ndarray:
        n = len(payload)
        if n == 0:
            return np.zeros(0, np.float32)
        data = (ctypes.c_ubyte * n).from_buffer_copy(payload)
        ptr = self._out.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        got = self._op.opus_decode(self._dec, data, n, ptr, _MAX_DECODE, 0)
        if got < 0:
            raise ValueError(f"bad Opus packet ({got})")
        return self._out[:got].astype(np.float32) / 32768.0

    def __del__(self):
        try:
            if self._dec and hasattr(self._op, "opus_decoder_destroy"):
                self._op.opus_decoder_destroy(self._dec)
        except Exception:
            pass


def peek_available() -> str | None:
    """None when Opus can be used, else the reason it cannot."""
    try:
        _opus()
        return None
    except Exception as exc:
        return str(exc)
