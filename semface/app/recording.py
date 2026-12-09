# coding: utf-8
"""
Call recording: the semantic streams of a SemFace call, written as they
happen, so the call can be redrawn later at any quality
(tools/replay_call.py).

A SemFace call sends faces as motion messages (~1 kbps a face) plus a
one-off reference set, so everything needed to redraw the call is small:
the reference sets and motion messages exactly as they crossed the wire,
plus each participant's voice, re-encoded as Opus (~24 kbps). The renderer
then draws the faces again afterwards (stub, GAGAvatar with or without the
fast refiner, ...).

    rec = CallRecorder("outputs/recordings/demo.semrec", room="demo", me="Alice")
    rec.participant(peer_id, "Bob")        # join, or rename
    rec.reference(peer_id, images)         # reference set as received (list of bytes)
    rec.motion(peer_id, message)           # one motion message as received
    rec.audio(peer_id, pcm, 24000, t_ms=t) # voice, any chunk size and rate
    rec.left(peer_id)
    rec.close()

    call = CallRecording.open("outputs/recordings/demo.semrec")
    call.participants, call.records, call.streams_summary()
    pcm, rate = call.decode_audio(peer_id)

Every method of CallRecorder may be called from any thread and returns at
once: it stamps the item with the recorder's clock and queues it; a writer
thread encodes and writes. The queue is bounded (MAX_QUEUE_BYTES): when it
is full, audio is dropped first (queued audio makes room for motion), and
every drop is counted (CallRecorder.drops, and the file's end record).

File format (.semrec), integers little-endian
---------------------------------------------

    b"SEMREC" | version u8 (1) | header length u32 | header (UTF-8 JSON)
    then records, to the end of the file:

    type u8 | who u8 | dt varint | length varint | payload

varint = unsigned LEB128. t_ms of a record = the sum of dt so far: the
recorder's own monotonic clock (perf_counter), in ms since the recorder was
created, stamped when the app handed the item over; records are in t
order. `who` is an index declared by a 'W' record before its first use;
index 0 is "self", the participant who made the recording.

    'W' who        UTF-8 participant id ("self" or the peer id)
    'N' name       UTF-8 display name (joined, or renamed)
    'L' left       (empty)
    'F' reference  u8 count, then count x (u32 length | bytes): the
                   reference set as sent or received (JPEG/AVIF frames, and
                   maybe a tracked avatar b"SFAV..." and a refiner b"SFRF...")
    'M' motion     one motion-channel message as sent or received
                   (a packet 'S', or a bundle 'Q' / 'R')
    'O' mouth      one audio-driven mouth packet from the relay
    'A' audio      u32 pos | u8 flags | [u32 src_t if flags & 1] | u8 n |
                   n x (varint length | frame): n consecutive 20 ms frames of
                   this participant's voice (Opus packets, or int16 PCM when
                   the header says pcm16). The first frame's first sample
                   plays at sample `pos` of the recording clock (header
                   audio.sample_rate). src_t: the sender's capture-clock t_ms
                   of that sample (the wire stamp), which ties the voice to
                   the motion codes' t_ms for lip sync on replay.
    'E' end        UTF-8 JSON {duration_ms, drops}: written by close()

The header JSON holds room, me, created, the audio format
{codec: "opus" | "pcm16", sample_rate, frame_ms, kbps, lookahead} and the
motion tables tag that 'R' bundles were coded with.

Crash safety: the header is flushed at once, records are flushed every
~0.5 s and fsynced every ~5 s, and an app that exits without close() has
it called at exit. A reader stops at the first record that is cut short or
malformed (a crash leaves at most one), so the recording of a call whose
app died still opens, minus its last moments.

Voice placement: each participant's voice is one stream, resampled
(streaming, soxr) to the codec rate and cut into 20 ms frames. A chunk is
stamped when it is handed over, which is taken as the end of its audio; it
continues the stream when it starts within GAP_MS of where the stream has
got to (jitter and bursts are absorbed, as a speaker's playout buffer
would), otherwise the stream ends (padded to a frame) and a new run starts
at the chunk's own time, leaving silence in between (mute, packet loss,
someone not talking through a translation).
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

log = logging.getLogger("recording")

MAGIC = b"SEMREC"
VERSION = 1
EXTENSION = ".semrec"
SELF = "self"

T_WHO, T_NAME, T_LEFT, T_REFERENCE, T_MOTION, T_MOUTH, T_AUDIO, T_END = (ord(c) for c in "WNLFMOAE")
KINDS = {T_NAME: "name", T_LEFT: "left", T_REFERENCE: "reference", T_MOTION: "motion",
         T_MOUTH: "mouth", T_AUDIO: "audio", T_END: "end"}
_AUDIO_IN = -1                  # queue item: raw pcm, turned into 'A' records by the writer

FRAME_MS = 20
PCM_RATE = 16000                # the fallback when Opus is not available
DEFAULT_AUDIO_KBPS = 24.0
BATCH_FRAMES = 10               # audio frames per 'A' record (200 ms)
GAP_MS = 100.0                  # voice starting this much after the stream's end: new run
IDLE_S = 0.5                    # a voice quiet this long has its run closed and written
MAX_QUEUE_BYTES = 16 << 20
FLUSH_S = 0.5
FSYNC_S = 5.0
MAX_WHO = 256
MAX_RECORD = 256 << 20
_MASK = 0xFFFFFFFF
_OPUS_APPLICATION_AUDIO = 2049
_OPUS_SET_BITRATE = 4002
_OPUS_GET_LOOKAHEAD = 4027


def _diff32(a: int, b: int) -> int:
    d = (int(a) - int(b)) & _MASK
    return d - 0x100000000 if d >= 0x80000000 else d


def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


class _Cut(Exception):
    """A record that is cut short or malformed: the readable part ends here."""


def _read_varint(buf: bytes, o: int, end: int) -> tuple[int, int]:
    v = shift = 0
    while True:
        if o >= end or shift > 35:
            raise _Cut
        b = buf[o]
        o += 1
        v |= (b & 0x7F) << shift
        if not b & 0x80:
            return v, o
        shift += 7


def default_recording_path(room: str, folder: str = os.path.join("outputs", "recordings")) -> str:
    """outputs/recordings/<room>_<YYYYmmdd-HHMMSS>.semrec"""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", room).strip("_") or "call"
    return os.path.join(folder, f"{safe}_{time.strftime('%Y%m%d-%H%M%S')}{EXTENSION}")


# ── audio: resampling and the codecs ─────────────────────────────────────────

class _StreamResampler:
    """mono float32, any rate -> `dst`, carrying filter state across chunks
    (soxr HQ, as audio_relay does; a linear interpolator if soxr is missing)."""

    def __init__(self, src: int, dst: int):
        self.src, self.dst = int(src), int(dst)
        self._soxr = None
        self._hist = np.zeros(1, np.float32)
        self._t = 1.0                                   # next output, in input samples from _hist[0]
        if self.src != self.dst:
            try:
                import soxr
                self._soxr = soxr.ResampleStream(self.src, self.dst, 1, dtype="float32", quality="HQ")
            except Exception:
                log.warning("soxr not available; recording resamples voice linearly")

    def __call__(self, pcm: np.ndarray, last: bool = False) -> np.ndarray:
        if self.src == self.dst:
            return pcm
        if self._soxr is not None:
            return np.asarray(self._soxr.resample_chunk(pcm, last=last), np.float32).reshape(-1)
        x = np.concatenate([self._hist, pcm])
        step = self.src / self.dst
        top = x.size - 1
        if top < self._t:
            self._hist = x[-1:]
            self._t -= x.size - 1
            return np.zeros(0, np.float32)
        n = int(np.floor((top - self._t) / step)) + 1
        pos = self._t + step * np.arange(n)
        i = np.minimum(np.floor(pos).astype(np.int64), top - 1)
        f = (pos - i).astype(np.float32)
        y = x[i] * (1 - f) + x[i + 1] * f
        self._t = pos[-1] + step - top
        self._hist = x[-1:]
        return y.astype(np.float32)


class _OpusFileEncoder:
    """Opus for the archive, through the app's opus_codec library loader:
    24 kHz mono, 20 ms frames. Application AUDIO rather than the call's
    VOIP: the voices are often Opus-decoded already, and AUDIO keeps the
    waveform far closer on a second generation (waveform correlation 0.99
    vs 0.84 on harmonic speech-like test signals at 24 kbps, same size)."""

    def __init__(self, kbps: float):
        from . import opus_codec as oc
        self._oc = oc
        self._op = op = oc._opus()
        err = ctypes.c_int(0)
        app = getattr(op, "OPUS_APPLICATION_AUDIO", _OPUS_APPLICATION_AUDIO)
        self._enc = op.opus_encoder_create(oc.SAMPLE_RATE, 1, app, ctypes.byref(err))
        if err.value != 0 or not self._enc:
            raise RuntimeError(f"Opus encoder creation failed ({err.value})")
        op.opus_encoder_ctl(self._enc, getattr(op, "OPUS_SET_BITRATE_REQUEST", _OPUS_SET_BITRATE),
                            ctypes.c_int(int(kbps * 1000)))
        self.lookahead = oc.SAMPLE_RATE // 400 + oc.SAMPLE_RATE // 250     # libopus: 2.5 + 4 ms
        try:
            got = ctypes.c_int32(0)
            if op.opus_encoder_ctl(self._enc, _OPUS_GET_LOOKAHEAD, ctypes.byref(got)) == 0 \
                    and 0 < got.value < oc.SAMPLE_RATE // 10:
                self.lookahead = int(got.value)
        except Exception:
            pass
        self._buf = (ctypes.c_ubyte * oc.MAX_PACKET)()

    def encode(self, pcm: np.ndarray) -> bytes:
        oc = self._oc
        s16 = np.ascontiguousarray(np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16))
        ptr = s16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        n = self._op.opus_encode(self._enc, ptr, oc.FRAME_SAMPLES, self._buf, oc.MAX_PACKET)
        if n < 0:
            raise RuntimeError(f"opus_encode failed ({n})")
        return bytes(bytearray(self._buf[:n]))

    def close(self) -> None:
        enc, self._enc = self._enc, None
        if enc:
            try:
                self._op.opus_encoder_destroy(enc)
            except Exception:
                pass


class _Pcm16Encoder:
    lookahead = 0

    @staticmethod
    def encode(pcm: np.ndarray) -> bytes:
        return np.clip(np.round(pcm * 32767.0), -32768, 32767).astype("<i2").tobytes()

    def close(self) -> None:
        pass


class _AudioFormat:
    """What the voices are stored as: Opus 24 kHz, or 16 kHz int16 PCM."""

    def __init__(self, codec: str, kbps: float):
        self.codec = codec
        self.kbps = float(kbps) if codec == "opus" else PCM_RATE * 16 / 1000.0
        if codec == "opus":
            from . import opus_codec as oc
            self.rate = oc.SAMPLE_RATE
            probe = _OpusFileEncoder(self.kbps)              # fails here if Opus is missing
            self.lookahead = probe.lookahead
            probe.close()
        elif codec == "pcm16":
            self.rate = PCM_RATE
            self.lookahead = 0
        else:
            raise ValueError(f"audio codec must be opus or pcm16, not {codec!r}")
        self.frame = self.rate * FRAME_MS // 1000

    @classmethod
    def choose(cls, want: str, kbps: float) -> "_AudioFormat":
        if want in ("auto", "opus"):
            try:
                return cls("opus", kbps)
            except Exception as exc:
                if want == "opus":
                    raise
                log.warning("Opus unavailable (%s); recording voices as 16 kHz PCM", exc)
        return cls("pcm16", 0)

    def new_encoder(self):
        return _OpusFileEncoder(self.kbps) if self.codec == "opus" else _Pcm16Encoder()

    def header(self) -> dict:
        return {"codec": self.codec, "sample_rate": self.rate, "channels": 1, "frame_ms": FRAME_MS,
                "kbps": self.kbps, "lookahead": self.lookahead,
                "application": "audio" if self.codec == "opus" else None}


class _AudioTrack:
    """One participant's voice on the writer thread: placement on the
    recording clock, resampling, 20 ms framing, encoding, 'A' payloads."""

    def __init__(self, fmt: _AudioFormat):
        self.fmt = fmt
        self.R, self.N = fmt.rate, fmt.frame
        self.enc = fmt.new_encoder()
        self.active = False
        self.end_pos = 0                # first free sample after the previous run
        self.rate = 0                   # input rate of the current run
        self.seg_pos = 0                # first sample of the run, at R on the recording clock
        self.seg_start_ms = 0.0
        self.seg_in = 0                 # input samples taken in this run
        self.res: Optional[_StreamResampler] = None
        self.buf = np.zeros(0, np.float32)
        self.frames = 0                 # frames emitted in this run
        self.offsets: deque = deque()   # (run-relative output sample, src_t - pos ms, or None)
        self.batch: list[bytes] = []
        self.batch_pos = 0
        self.batch_src: Optional[int] = None
        self.last_t = 0

    def push(self, t_ms: int, pcm: np.ndarray, rate: int, src: Optional[int]) -> list[bytes]:
        out: list[bytes] = []
        self.last_t = t_ms
        start_ms = t_ms - pcm.size * 1000.0 / rate
        if self.active and rate == self.rate:
            expected = self.seg_start_ms + self.seg_in * 1000.0 / rate
            if start_ms - expected > GAP_MS:
                out += self.end_run()
        elif self.active:
            out += self.end_run()
        if not self.active:
            self._start_run(start_ms, rate)
        rel = self.seg_in * self.R / rate
        off = None
        if src is not None:
            off = (int(src) - int(round((self.seg_pos + rel) * 1000.0 / self.R))) & _MASK
        self.offsets.append((rel, off))
        self.seg_in += pcm.size
        self._take(self.res(pcm), out)
        return out

    def _start_run(self, start_ms: float, rate: int) -> None:
        pos = max(int(round(start_ms * self.R / 1000.0)), self.end_pos, 0)
        self.seg_pos, self.seg_start_ms = pos, pos * 1000.0 / self.R
        self.rate, self.seg_in, self.frames = rate, 0, 0
        self.buf = np.zeros(0, np.float32)
        self.offsets.clear()
        self.res = _StreamResampler(rate, self.R)
        self.active = True

    def _take(self, y: np.ndarray, out: list) -> None:
        buf = np.concatenate([self.buf, y]) if self.buf.size else y
        k = buf.size // self.N
        for i in range(k):
            self._frame(buf[i * self.N:(i + 1) * self.N], out)
        self.buf = buf[k * self.N:].copy()

    def _frame(self, frame: np.ndarray, out: list) -> None:
        rel = self.frames * self.N
        while len(self.offsets) > 1 and self.offsets[1][0] <= rel:
            self.offsets.popleft()
        off = self.offsets[0][1] if self.offsets else None
        pos = self.seg_pos + rel
        src = None if off is None else (int(round(pos * 1000.0 / self.R)) + off) & _MASK
        if self.batch:
            expect = None if self.batch_src is None else \
                (self.batch_src + len(self.batch) * FRAME_MS) & _MASK
            if (len(self.batch) >= BATCH_FRAMES or (expect is None) != (src is None)
                    or (src is not None and abs(_diff32(src, expect)) > 2)):
                out.append(self.pack())
        if not self.batch:
            self.batch_pos, self.batch_src = pos, src
        self.batch.append(self.enc.encode(frame))
        self.frames += 1

    def pack(self) -> bytes:
        flags = 1 if self.batch_src is not None else 0
        head = struct.pack("<IB", self.batch_pos & _MASK, flags)
        if flags:
            head += struct.pack("<I", self.batch_src)
        head += bytes([len(self.batch)])
        body = b"".join(_varint(len(f)) + f for f in self.batch)
        self.batch = []
        return head + body

    def end_run(self) -> list[bytes]:
        """Close the run: drain the resampler, push the codec's lookahead out
        with zeros, pad to a whole frame, write what is left."""
        out: list[bytes] = []
        if not self.active:
            return out
        tail = self.res(np.zeros(0, np.float32), last=True)
        pending = self.buf.size + tail.size
        if pending or self.frames:
            pad = self.fmt.lookahead + (-(pending + self.fmt.lookahead)) % self.N
            self._take(np.concatenate([tail, np.zeros(pad, np.float32)]), out)
        if self.batch:
            out.append(self.pack())
        self.end_pos = self.seg_pos + self.frames * self.N
        self.active = False
        return out


# ── the recorder ─────────────────────────────────────────────────────────────

class CallRecorder:
    """Append-only, crash-safe recording of a call's semantic streams."""

    def __init__(self, path: str, *, room: str, me: str, audio_codec: str = "auto",
                 audio_kbps: float = DEFAULT_AUDIO_KBPS, clock: Optional[Callable[[], float]] = None,
                 max_queue_bytes: int = MAX_QUEUE_BYTES):
        """Writes the header at once. `clock` (seconds, monotonic; default
        time.perf_counter) is for tests. `audio_codec`: auto (Opus when it
        works, else 16 kHz PCM), opus or pcm16."""
        self.path = os.path.abspath(path)
        self._clock = clock or time.perf_counter
        self._t0 = self._clock()
        self._audio = _AudioFormat.choose(audio_codec, audio_kbps)
        header = {
            "format": "semface-call-recording", "version": VERSION, "room": room, "me": me,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "created_unix": round(time.time(), 3),
            "clock": "ms since the recorder started (monotonic)",
            "audio": self._audio.header(), "motion_tables": _motion_tables_tag(), "app": _app_version(),
        }
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        blob = json.dumps(header, ensure_ascii=False).encode("utf-8")
        self._f = open(self.path, "wb")
        self._f.write(MAGIC + bytes([VERSION]) + struct.pack("<I", len(blob)) + blob)
        self._f.flush()
        try:
            os.fsync(self._f.fileno())
        except OSError:
            pass
        self.header = header
        self._bytes = self._f.tell()
        self._cv = threading.Condition(threading.Lock())
        self._q: deque = deque()
        self._q_bytes = 0
        self._max_q = int(max_queue_bytes)
        self._who: dict[str, int] = {}
        self._closing = False
        self._closed = False
        self._failed: Optional[str] = None
        self._end_ms: Optional[int] = None
        self.drops = {"audio": 0, "motion": 0, "mouth": 0}
        # writer thread only
        self._last_t = 0
        self._tracks: dict[int, _AudioTrack] = {}
        self._ref_digest: dict[int, bytes] = {}
        self._writer = threading.Thread(target=self._run, name="call-recorder", daemon=True)
        self._writer.start()
        # An app that exits without close() (Ctrl+C) still ends the file cleanly.
        atexit.register(_close_at_exit, weakref.ref(self))
        self.participant(SELF, me)

    # ── public API (any thread, never blocks for long) ──────────────────────

    def participant(self, who: str, name: str) -> None:
        """`who` joined as `name`, or was renamed ("self" is you)."""
        self._submit(T_NAME, who, str(name).encode("utf-8"))

    def left(self, who: str) -> None:
        self._submit(T_LEFT, who, b"")

    def reference(self, who: str, images: list[bytes]) -> None:
        """The reference set exactly as sent or received. A set identical to
        the participant's previous one is not written again."""
        items = [bytes(x) for x in images][:255]
        if items:
            self._submit(T_REFERENCE, who, items)

    def motion(self, who: str, data: bytes) -> None:
        """One motion message exactly as sent or received."""
        self._submit(T_MOTION, who, bytes(data))

    def mouth(self, who: str, packet: bytes) -> None:
        """One audio-driven mouth packet from the relay (translated speech)."""
        self._submit(T_MOUTH, who, bytes(packet))

    def audio(self, who: str, pcm: np.ndarray, sample_rate: int, t_ms: Optional[int] = None) -> None:
        """Mono float32 voice, any chunk size and rate, stamped now = the
        end of the chunk. `t_ms`: the chunk's wire stamp (the sender's
        capture clock at its first sample), if known; it lets the replay
        line faces up with voices exactly."""
        a = np.array(pcm, dtype=np.float32, copy=True)
        if a.ndim == 2:
            a = a.mean(axis=1) if a.shape[1] > 1 else a[:, 0]
        a = a.reshape(-1)
        if a.size == 0 or sample_rate <= 0:
            return
        src = None if t_ms is None else int(t_ms) & _MASK
        self._submit(_AUDIO_IN, who, (a, int(sample_rate), src))

    def close(self, timeout: float = 10.0) -> None:
        """Write what is queued and the end record, and close the file."""
        with self._cv:
            if not self._closing:
                self._closing = True
                self._end_ms = self._now_ms()
                self._cv.notify_all()
        self._writer.join(timeout)

    @property
    def bytes_written(self) -> int:
        return self._bytes

    @property
    def duration_s(self) -> float:
        end = self._end_ms
        return (end if end is not None else self._now_ms()) / 1000.0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def error(self) -> Optional[str]:
        """Why writing stopped (disk full ...), or None."""
        return self._failed

    @property
    def audio_format(self) -> dict:
        return self._audio.header()

    def __enter__(self) -> "CallRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ── queueing ─────────────────────────────────────────────────────────────

    def _now_ms(self) -> int:
        return max(0, int(round((self._clock() - self._t0) * 1000.0)))

    def _index(self, who: str, t: int) -> Optional[int]:
        """Under the lock: who's index, declaring it on first use."""
        idx = self._who.get(who)
        if idx is not None:
            return idx
        if len(self._who) >= MAX_WHO:
            return None
        idx = self._who[who] = len(self._who)
        blob = str(who).encode("utf-8")
        self._q.append((T_WHO, idx, t, blob))
        self._q_bytes += len(blob)
        return idx

    def _submit(self, rtype: int, who: str, payload: Any) -> None:
        if rtype == _AUDIO_IN:
            size, kind = payload[0].nbytes, "audio"
        elif rtype == T_REFERENCE:
            size, kind = sum(map(len, payload)), "reference"
        else:
            size, kind = len(payload), KINDS.get(rtype)
        with self._cv:
            if self._closing or self._failed:
                return
            t = self._now_ms()
            if kind in self.drops and self._q_bytes + size > self._max_q:
                if kind != "audio":
                    self._evict_audio(self._q_bytes + size - self._max_q)
                if self._q_bytes + size > self._max_q:
                    self.drops[kind] += 1
                    return
            idx = self._index(who, t)
            if idx is None:
                return
            self._q.append((rtype, idx, t, payload))
            self._q_bytes += size
            self._cv.notify()

    def _evict_audio(self, need: int) -> None:
        """Under the lock: drop queued audio, oldest first, to free `need` bytes."""
        kept: deque = deque()
        freed = 0
        for item in self._q:
            if item[0] == _AUDIO_IN and freed < need:
                freed += item[3][0].nbytes
                self.drops["audio"] += 1
            else:
                kept.append(item)
        self._q = kept
        self._q_bytes -= freed

    # ── writer thread ────────────────────────────────────────────────────────

    def _run(self) -> None:
        last_flush = last_sync = self._clock()
        while True:
            with self._cv:
                if not self._q and not self._closing:
                    self._cv.wait(timeout=0.25)
                items, self._q, self._q_bytes = self._q, deque(), 0
                closing = self._closing
                # Everything stamped before this instant is in `items`, so a
                # voice silent since well before it really is silent.
                taken_ms = self._now_ms()
            try:
                for item in items:
                    self._process(item)
                self._close_idle_runs(taken_ms)
                now = self._clock()
                if closing:
                    self._finish()
                    return
                if now - last_flush >= FLUSH_S:
                    self._f.flush()
                    last_flush = now
                    if now - last_sync >= FSYNC_S:
                        os.fsync(self._f.fileno())
                        last_sync = now
            except Exception as exc:                     # disk full, ...: stop, never raise into the app
                log.error("call recording stopped: %s", exc)
                with self._cv:
                    self._failed = str(exc)
                    self._q, self._q_bytes = deque(), 0
                try:
                    self._f.close()
                except Exception:
                    pass
                self._closed = True
                return

    def _process(self, item: tuple) -> None:
        rtype, idx, t, payload = item
        if rtype == _AUDIO_IN:
            pcm, rate, src = payload
            track = self._tracks.get(idx)
            if track is None:
                track = self._tracks[idx] = _AudioTrack(self._audio)
            for p in track.push(t, pcm, rate, src):
                self._write(T_AUDIO, idx, t, p)
        elif rtype == T_REFERENCE:
            digest = hashlib.sha1()
            for x in payload:
                digest.update(struct.pack("<I", len(x)))
                digest.update(x)
            if self._ref_digest.get(idx) == digest.digest():
                return                                   # the same set again (sent to a new peer)
            self._ref_digest[idx] = digest.digest()
            parts = [bytes([len(payload)])]
            for x in payload:
                parts.append(struct.pack("<I", len(x)))
                parts.append(x)
            self._write(T_REFERENCE, idx, t, b"".join(parts))
        else:
            self._write(rtype, idx, t, payload)

    def _close_idle_runs(self, now_ms: int) -> None:
        for idx, track in self._tracks.items():
            if track.active and now_ms - track.last_t > IDLE_S * 1000:
                for p in track.end_run():
                    self._write(T_AUDIO, idx, self._last_t, p)

    def _write(self, rtype: int, idx: int, t: int, payload: bytes) -> None:
        t = max(int(t), self._last_t)
        head = bytes([rtype, idx]) + _varint(t - self._last_t) + _varint(len(payload))
        self._last_t = t
        self._f.write(head)
        self._f.write(payload)
        self._bytes += len(head) + len(payload)

    def _finish(self) -> None:
        end = self._end_ms if self._end_ms is not None else self._now_ms()
        for idx, track in self._tracks.items():
            for p in track.end_run():
                self._write(T_AUDIO, idx, end, p)
            track.enc.close()
        summary = {"duration_ms": end, "drops": dict(self.drops)}
        self._write(T_END, 0, end, json.dumps(summary).encode("utf-8"))
        self._f.flush()
        try:
            os.fsync(self._f.fileno())
        except OSError:
            pass
        self._f.close()
        self._closed = True
        if any(self.drops.values()):
            log.warning("call recording dropped %s (the disk could not keep up)", self.drops)


def _close_at_exit(ref: "weakref.ref[CallRecorder]") -> None:
    rec = ref()
    if rec is not None and not rec.closed:
        rec.close(timeout=5.0)


def _motion_tables_tag() -> Optional[int]:
    try:
        from semface.code.static_coder import load_tables
        return int(load_tables().tag)
    except Exception:
        return None


def _app_version() -> Optional[str]:
    try:
        from semface.app import __version__
        return __version__
    except Exception:
        return None


# ── the reader ───────────────────────────────────────────────────────────────

@dataclass
class AudioPacket:
    """One 'A' record: `frames` (20 ms each) whose first sample plays at
    sample `pos` of the recording clock; `src_t` is that sample's wire stamp."""
    pos: int
    src_t: Optional[int]
    frames: list


@dataclass
class Record:
    kind: str                   # name | left | reference | motion | mouth | audio | end
    who: str
    t_ms: int
    data: Any                   # str | None | list[bytes] | bytes | AudioPacket | dict
    size: int                   # bytes in the file, framing included


@dataclass
class Participant:
    who: str
    first_ms: int
    names: list = field(default_factory=list)          # [(t_ms, name)], oldest first
    left_ms: Optional[int] = None

    @property
    def name(self) -> str:
        return self.names[-1][1] if self.names else self.who

    def name_at(self, t_ms: float) -> str:
        name = self.names[0][1] if self.names else self.who
        for t, n in self.names:
            if t > t_ms:
                break
            name = n
        return name


class CallRecording:
    """A .semrec file, read whole (recordings are small: ~0.2 MB a minute
    a participant with Opus voice)."""

    def __init__(self, path: str, header: dict, version: int, records: list, participants: dict,
                 duration_ms: int, header_bytes: int, file_bytes: int, truncated: bool,
                 junk_bytes: int, end: Optional[dict], control_bytes: dict):
        self.path = path
        self.header = header
        self.version = version
        self.records: list[Record] = records
        self.participants: dict[str, Participant] = participants
        self.duration_ms = duration_ms
        self.header_bytes = header_bytes
        self.file_bytes = file_bytes
        self.truncated = truncated          # stopped at a record cut short (a crash)
        self.junk_bytes = junk_bytes        # unreadable bytes at the end
        self.end = end                      # the end record (a clean close), or None
        self._control = control_bytes       # who -> bytes of 'W' records

    @property
    def complete(self) -> bool:
        return self.end is not None and not self.truncated

    @property
    def duration_s(self) -> float:
        return self.duration_ms / 1000.0

    @property
    def audio_format(self) -> dict:
        return dict(self.header.get("audio") or {})

    @property
    def drops(self) -> dict:
        return dict((self.end or {}).get("drops") or {})

    @classmethod
    def open(cls, path: str) -> "CallRecording":
        with open(path, "rb") as f:
            data = f.read()
        if not data.startswith(MAGIC):
            raise ValueError(f"{path}: not a SemFace call recording")
        if len(data) < len(MAGIC) + 5:
            raise ValueError(f"{path}: the header is cut short")
        version = data[len(MAGIC)]
        if version > VERSION:
            raise ValueError(f"{path}: recording format v{version}; this reader knows up to v{VERSION}")
        (hlen,) = struct.unpack_from("<I", data, len(MAGIC) + 1)
        o = len(MAGIC) + 5
        if o + hlen > len(data):
            raise ValueError(f"{path}: the header is cut short")
        try:
            header = json.loads(data[o:o + hlen].decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}: corrupt header ({exc})") from exc
        o += hlen
        header_bytes = o
        end = len(data)
        rate = int((header.get("audio") or {}).get("sample_rate") or PCM_RATE)
        frame = rate * int((header.get("audio") or {}).get("frame_ms") or FRAME_MS) // 1000
        whos: dict[int, str] = {}
        participants: dict[str, Participant] = {}
        control: dict[str, int] = {}
        records: list[Record] = []
        end_rec = None
        truncated = False
        junk = 0
        t = 0
        audio_end = 0
        while o < end:
            start = o
            try:
                if o + 2 > end:
                    raise _Cut
                rtype, idx = data[o], data[o + 1]
                dt, o = _read_varint(data, o + 2, end)
                n, o = _read_varint(data, o, end)
                if n > MAX_RECORD or o + n > end:
                    raise _Cut
                payload = data[o:o + n]
                o += n
                if rtype == T_WHO:
                    who = payload.decode("utf-8")
                    if idx in whos and whos[idx] != who:
                        raise _Cut
                    whos[idx] = who
                    t += dt
                    participants.setdefault(who, Participant(who, t))
                    control[who] = control.get(who, 0) + (o - start)
                    continue
                if rtype not in KINDS or (idx not in whos and rtype != T_END):
                    raise _Cut
                value = _parse(rtype, payload)
            except (_Cut, ValueError, UnicodeDecodeError, struct.error, IndexError):
                truncated, junk = True, end - start
                break
            t += dt
            who = whos.get(idx, SELF)
            kind = KINDS[rtype]
            if rtype == T_END:
                end_rec = value
            elif rtype == T_NAME:
                participants[who].names.append((t, value))
            elif rtype == T_LEFT:
                participants[who].left_ms = t
            elif rtype == T_AUDIO:
                audio_end = max(audio_end, value.pos + len(value.frames) * frame)
            records.append(Record(kind, who, t, value, o - start))
        if end_rec is not None and "duration_ms" in end_rec:
            duration = int(end_rec["duration_ms"])      # the close; runs are padded past it
        else:
            duration = max(t, int(np.ceil(audio_end * 1000.0 / rate)) if audio_end else 0)
        return cls(os.path.abspath(path), header, version, records, participants, duration,
                   header_bytes, end, truncated, junk, end_rec, control)

    # ── queries ──────────────────────────────────────────────────────────────

    def iter_records(self, kinds: Optional[Iterable[str]] = None,
                     who: Optional[str] = None) -> Iterator[Record]:
        """Records in recording-clock order, optionally only some kinds / one participant."""
        want = set(kinds) if kinds is not None else None
        for r in self.records:
            if (want is None or r.kind in want) and (who is None or r.who == who):
                yield r

    def name_of(self, who: str, t_ms: Optional[float] = None) -> str:
        p = self.participants.get(who)
        if p is None:
            return who
        return p.name if t_ms is None else p.name_at(t_ms)

    def present_ms(self, who: str) -> float:
        """How long `who` was in the call (first record to leaving / the end)."""
        p = self.participants.get(who)
        if p is None:
            return 0.0
        stop = p.left_ms if p.left_ms is not None else self.duration_ms
        return float(max(0, stop - p.first_ms))

    def streams_summary(self) -> dict:
        """Bytes and kbps per participant and kind (framing included, so the
        streams plus header add up to the file size)."""
        dur = max(self.duration_s, 1e-3)
        per: dict[tuple, list] = {}
        for r in self.records:
            kind = r.kind if r.kind in ("reference", "motion", "mouth", "audio") else "control"
            entry = per.setdefault((r.who, kind), [0, 0])
            entry[0] += 1
            entry[1] += r.size
        for who, nbytes in self._control.items():
            per.setdefault((who, "control"), [0, 0])[1] += nbytes
        order = {k: i for i, k in enumerate(self.participants)}
        rows = []
        for (who, kind), (count, nbytes) in sorted(
                per.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][1])):
            rows.append({"who": who, "name": self.name_of(who), "kind": kind, "count": count,
                         "bytes": nbytes, "kbps": round(nbytes * 8 / dur / 1000, 3)})
        totals: dict[str, int] = {}
        for row in rows:
            totals[row["kind"]] = totals.get(row["kind"], 0) + row["bytes"]
        return {
            "path": self.path, "duration_s": round(self.duration_s, 3), "file_bytes": self.file_bytes,
            "header_bytes": self.header_bytes, "complete": self.complete, "truncated": self.truncated,
            "junk_bytes": self.junk_bytes, "drops": self.drops, "audio": self.audio_format,
            "participants": [{"who": p.who, "name": p.name, "names": [n for _, n in p.names],
                              "joined_s": round(p.first_ms / 1000, 3),
                              "left_s": None if p.left_ms is None else round(p.left_ms / 1000, 3),
                              "present_s": round(self.present_ms(p.who) / 1000, 3)}
                             for p in self.participants.values()],
            "streams": rows, "totals": totals,
            "total_kbps": round(self.file_bytes * 8 / dur / 1000, 3),
        }

    # ── audio ────────────────────────────────────────────────────────────────

    def audio_anchors(self, who: str) -> tuple[np.ndarray, np.ndarray]:
        """(recording-clock ms, sender t_ms) pairs, one per audio record with
        a wire stamp, in order: where each stretch of `who`'s voice plays and
        which capture instant it is. The replay's lip-sync clock."""
        rate = float(self.audio_format.get("sample_rate") or PCM_RATE)
        pos, src = [], []
        for r in self.iter_records(("audio",), who):
            if r.data.src_t is not None:
                pos.append(r.data.pos * 1000.0 / rate)
                src.append(r.data.src_t)
        return np.asarray(pos, np.float64), np.asarray(src, np.int64)

    def decode_audio(self, who: str) -> tuple[np.ndarray, int]:
        """`who`'s voice as one float32 mono track on the recording clock
        (sample 0 = the start of the recording), silence where nothing was
        recorded, and its sample rate."""
        fmt = self.audio_format
        rate = int(fmt.get("sample_rate") or PCM_RATE)
        frame = rate * int(fmt.get("frame_ms") or FRAME_MS) // 1000
        codec = fmt.get("codec", "pcm16")
        lookahead = int(fmt.get("lookahead") or 0)
        total = int(round(self.duration_ms * rate / 1000.0))
        packets = [r.data for r in self.iter_records(("audio",), who)]
        for p in packets:
            total = max(total, p.pos + len(p.frames) * frame)
        track = np.zeros(total + frame, np.float32)
        decoder = None
        if codec == "opus" and packets:
            from .opus_codec import OpusDecoder
            decoder = OpusDecoder()
        elif codec not in ("opus", "pcm16"):
            raise ValueError(f"unknown audio codec {codec!r} in the recording")
        for p in packets:
            for k, payload in enumerate(p.frames):
                if decoder is not None:
                    try:
                        pcm = decoder.decode(payload)
                    except ValueError:
                        pcm = np.zeros(frame, np.float32)
                else:
                    pcm = np.frombuffer(payload, "<i2").astype(np.float32) / 32767.0
                at = p.pos + k * frame - lookahead
                if at < 0:
                    pcm, at = pcm[-at:], 0
                track[at:at + pcm.size] = pcm[:max(0, track.size - at)]
        return track[:total], rate

    def mix_audio(self, start_ms: float = 0.0, end_ms: Optional[float] = None) -> tuple[np.ndarray, int]:
        """Every participant's voice mixed into one track (soft-limited),
        from `start_ms` to `end_ms` of the recording clock."""
        rate = int(self.audio_format.get("sample_rate") or PCM_RATE)
        end_ms = self.duration_ms if end_ms is None else end_ms
        a, b = int(round(start_ms * rate / 1000.0)), int(round(end_ms * rate / 1000.0))
        mix = np.zeros(max(0, b - a), np.float32)
        for who in self.participants:
            if not any(True for _ in self.iter_records(("audio",), who)):
                continue
            track, _ = self.decode_audio(who)
            piece = track[a:b]
            mix[:piece.size] += piece
        over = np.abs(mix) > 0.9
        if over.any():                                   # soft knee above -1 dBFS
            mix[over] = np.sign(mix[over]) * (0.9 + 0.1 * np.tanh((np.abs(mix[over]) - 0.9) / 0.1))
        return mix, rate


def _parse(rtype: int, payload: bytes) -> Any:
    if rtype in (T_MOTION, T_MOUTH):
        return payload
    if rtype == T_NAME:
        return payload.decode("utf-8")
    if rtype == T_LEFT:
        return None
    if rtype == T_END:
        return json.loads(payload.decode("utf-8"))
    if rtype == T_REFERENCE:
        if not payload:
            raise _Cut
        count, o, items = payload[0], 1, []
        for _ in range(count):
            (n,) = struct.unpack_from("<I", payload, o)
            o += 4
            if o + n > len(payload):
                raise _Cut
            items.append(payload[o:o + n])
            o += n
        if o != len(payload):
            raise _Cut
        return items
    if rtype == T_AUDIO:
        pos, flags = struct.unpack_from("<IB", payload, 0)
        o = 5
        src = None
        if flags & 1:
            (src,) = struct.unpack_from("<I", payload, o)
            o += 4
        count = payload[o]
        o += 1
        frames = []
        for _ in range(count):
            n, o = _read_varint(payload, o, len(payload))
            if o + n > len(payload):
                raise _Cut
            frames.append(payload[o:o + n])
            o += n
        if o != len(payload):
            raise _Cut
        return AudioPacket(pos, src, frames)
    raise _Cut


def audio_playhead(anchors: tuple[np.ndarray, np.ndarray], t_ms: float) -> Optional[float]:
    """The sender-clock instant whose voice is heard at recording time
    `t_ms` (media.AVSync's playhead, from CallRecording.audio_anchors), or
    None before the first stamped voice."""
    pos, src = anchors
    i = int(np.searchsorted(pos, t_ms, side="right")) - 1
    if i < 0:
        return None
    return float((int(src[i]) + (t_ms - float(pos[i]))) % 0x100000000)


__all__ = ["CallRecorder", "CallRecording", "Record", "Participant", "AudioPacket", "SELF",
           "EXTENSION", "default_recording_path", "audio_playhead"]
