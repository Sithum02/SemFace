# coding: utf-8
"""
Peer-to-peer voice, for calls where nobody needs translation (15 Dec 2026).

    mic ─▶ 24 kHz ─▶ 20 ms Opus ─▶ 2 frames per message ─▶ the motion datachannel (UDP, unordered, no retransmits)
                                                  peer ─▶ reorder ─▶ small jitter buffer ─▶ Opus decode / PLC ─▶ speaker

Why: through the relay (audio_relay.py) an untranslated voice went mic -> WebSocket -> relay -> WebSocket. On Wi-Fi
that TCP path delivered it in bursts, and the face, which waits for the voice (AVSync), followed it: 0.56 s late
(p95 1.56 s) on one laptop and 1.66 s on the other in the 14 Dec two-laptop call. Here the voice rides the same UDP
channel as the face codes, stamped with the same capture clock (t_ms), so both arrive together, and a lost or late
packet is concealed (Opus PLC) instead of holding everything behind it.

Message, little-endian, on the motion channel next to the 'S'/'Q'/'R' motion messages:

    'O' | version u8 | seq u16 | t_ms u32 | n u8 | n x (len u16 | Opus packet)

`seq` and `t_ms` are those of the first frame; frame i is seq + i, captured at t_ms + 20 i. Two frames (40 ms) per
message: one Opus frame per message would cost ~93 B of SCTP/DTLS/UDP/IP headers 50 times a second, plus a SACK back
for each (semface/code/bundle.py), more than the voice itself.

Receiver (VoiceReceiver): frames are released in order; a missing one is waited for (the motion channel is unordered,
so a later message may overtake it) until the jitter allowance has passed or the speaker is about to run dry, then
Opus conceals it. The allowance (40-200 ms) covers the measured arrival spread of the voice, and also how much later
the face codes arrive than the voice: the face is drawn at the voice's playhead (AVSync), and a bundle of 3 codes
leaves the sender only when its third code is ready, ~80 ms after its first at 25 fps. Played earlier than that, the
voice runs ahead of codes still on their way, and they are skipped (two headless clients on one laptop, 15 Dec: 42 %
of the codes skipped at a 75 ms voice delay). The playout depth itself lives in the SpeakerMixer: the client pushes
silence to the allowance before a talk spurt that starts from an empty queue, or in a pause when the allowance has
grown, and a backlog left by a burst is shed (media.shed_backlog), so the voice and the face stay close to live.

Older clients drop 'O' messages unread (peer.py only passes on motion magics), and the hello says who can take them.
"""

from __future__ import annotations

import asyncio
import logging
import struct
import threading
from collections import deque
from typing import Callable, Optional

import numpy as np

from . import protocol as P
from .audio_relay import _REANCHOR_MS, _MicResampler
from .opus_codec import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, OpusDecoder, OpusEncoder

log = logging.getLogger("voice_p2p")

VOICE_MAGIC = b"O"
VOICE_VERSION = 1
VOICE_P2P_VERSION = 1                       # announced in the hello as "voice_p2p"
FRAMES_PER_MESSAGE = 2
_HDR = struct.Struct("<BBHIB")              # magic, version, seq, t_ms, n
_LEN = struct.Struct("<H")
_MASK = 0xFFFFFFFF

# Jitter allowance: how much audio is queued before a talk spurt starts, and how long a missing frame is waited for.
TARGET_MIN_MS, TARGET_START_MS, TARGET_MAX_MS = 40.0, 60.0, 200.0
SPREAD_KEEP = 100                           # messages over which the arrival spread is measured
FACE_MARGIN_MS = 10.0                       # a face code is due this long after it has arrived (drawing)
QUIET_RMS = 0.01                            # ~-40 dBFS: a pause, where the queue may grow unheard
MAX_CONCEAL = 5                             # longest gap (frames) filled by PLC; past that, skip ahead
RESET_BEHIND = 50                           # a frame this far behind: the sender started again
LATE_RESET = 4                              # or this many late frames in a row (a restart close to our place)
RESET_AHEAD = 250                           # this far ahead (5 s): jump there, no PLC


def pack_voice(seq: int, t_ms: int, packets: list) -> bytes:
    """One 'O' message: consecutive Opus packets, the first with this seq and capture time."""
    if not 1 <= len(packets) <= 255:
        raise ValueError("1..255 Opus packets per message")
    out = [_HDR.pack(VOICE_MAGIC[0], VOICE_VERSION, seq & 0xFFFF, t_ms & _MASK, len(packets))]
    for p in packets:
        out.append(_LEN.pack(len(p)))
        out.append(bytes(p))
    return b"".join(out)


def unpack_voice(data: bytes) -> Optional[list]:
    """[(seq, t_ms, opus packet), ...] from an 'O' message, or None if it is not a well-formed one."""
    if len(data) < _HDR.size or data[:1] != VOICE_MAGIC:
        return None
    _magic, version, seq, t_ms, n = _HDR.unpack_from(data)
    if version != VOICE_VERSION or n == 0:
        return None
    frames, off = [], _HDR.size
    for i in range(n):
        if off + _LEN.size > len(data):
            return None
        (size,) = _LEN.unpack_from(data, off)
        off += _LEN.size
        if off + size > len(data):
            return None
        frames.append(((seq + i) & 0xFFFF, (t_ms + FRAME_MS * i) & _MASK, bytes(data[off:off + size])))
        off += size
    return frames


def _seq_diff(a: int, b: int) -> int:
    """a - b for u16 sequence numbers."""
    return ((a - b + 0x8000) & 0xFFFF) - 0x8000


# ── sender ───────────────────────────────────────────────────────────────────

class P2PVoice:
    """Your voice to every peer, peer to peer. It stands where the AudioRelay
    stands in the client (the same calls: attach, run, send_mic, set_mic_rate,
    rejoin, close), so mute, device changes and the rest work unchanged; the
    client gives it `send`, which puts one message on every peer's motion
    channel (event loop thread)."""

    url = "peer to peer"
    hear = None                                     # original voices only: nothing to translate

    def __init__(self, name: str, *, send: Callable[[bytes], None], speaks: str = "en",
                 bitrate_kbps: float = 24.0, frames_per_message: int = FRAMES_PER_MESSAGE,
                 on_notice: Optional[Callable[[str], None]] = None):
        self.name, self.speaks = name, speaks
        self._send = send
        self.on_notice = on_notice or (lambda msg: None)
        self.bitrate_kbps = float(bitrate_kbps)
        self.frames_per_message = max(1, int(frames_per_message))
        self._enc = OpusEncoder(self.bitrate_kbps)      # raises early if Opus is missing
        self.mic_rate = SAMPLE_RATE
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.peer_id: Optional[str] = None
        self.connected = threading.Event()
        self._closed: Optional[asyncio.Event] = None
        self._resampler: Optional[_MicResampler] = None
        self._buf = np.zeros(0, np.float32)
        self._buf_t = 0.0
        self._seq = 0
        self._group: list = []                          # (stamp, packet) waiting for its message
        self._group_seq = 0

    # lifecycle (event loop thread)

    def attach(self, loop: asyncio.AbstractEventLoop, peer_id: str):
        self.loop, self.peer_id = loop, peer_id
        self._closed = asyncio.Event()
        self.connected.set()

    async def run(self):
        """Nothing to connect to: wait until the call ends."""
        if self._closed is not None:
            await self._closed.wait()

    def rejoin(self, peer_id: str) -> None:
        self.peer_id = peer_id

    async def close(self):
        self.connected.clear()
        if self._closed is not None:
            self._closed.set()

    def request_translation(self, texts, source, target, callback, timeout_s: float = 15.0) -> bool:
        return False                                    # no server: chat stays untranslated

    def set_mic_rate(self, rate: int) -> None:
        self.mic_rate = int(rate)
        self._resampler = None

    # mic -> peers (audio thread)

    def send_mic(self, pcm: np.ndarray, t_ms: int):
        """One mic chunk at `mic_rate`, `t_ms` the capture time of its first sample. Encodes and hands off."""
        if not self.connected.is_set() or self.loop is None:
            return
        if self._resampler is None:
            self._resampler = _MicResampler(self.mic_rate)
        pcm24 = self._resampler(pcm)
        if pcm24.size == 0:
            return
        if self._buf.size == 0:
            self._buf_t = float(t_ms)
        else:
            expected = int(self._buf_t + self._buf.size * 1000.0 / SAMPLE_RATE) & _MASK
            drift = P.diff_t_ms(t_ms, expected)
            if abs(drift) > _REANCHOR_MS:               # the mic's clock slipped (or we were muted): re-anchor
                self._buf_t += drift
        self._buf = np.concatenate([self._buf, pcm24])
        while self._buf.size >= FRAME_SAMPLES:
            frame, self._buf = self._buf[:FRAME_SAMPLES], self._buf[FRAME_SAMPLES:]
            stamp = int(self._buf_t) & _MASK
            self._buf_t += FRAME_MS
            try:
                packet = self._enc.encode(frame)
            except Exception as exc:
                log.warning("opus encode failed: %s", exc)
                continue
            self._add(stamp, packet)

    def _add(self, stamp: int, packet: bytes) -> None:
        if self._group:
            first = self._group[0][0]
            if abs(P.diff_t_ms(stamp, (first + FRAME_MS * len(self._group)) & _MASK)) > FRAME_MS // 2:
                self._flush()                           # not contiguous (after a mute): its own message
        if not self._group:
            self._group_seq = self._seq
        self._group.append((stamp, packet))
        self._seq = (self._seq + 1) & 0xFFFF
        if len(self._group) >= self.frames_per_message:
            self._flush()

    def _flush(self) -> None:
        group, self._group = self._group, []
        if not group or self.loop is None:
            return
        data = pack_voice(self._group_seq, group[0][0], [p for _, p in group])
        self.loop.call_soon_threadsafe(self._send, data)


# ── receiver ─────────────────────────────────────────────────────────────────

class VoiceReceiver:
    """One peer's P2P voice: reorder, wait a little for late frames, decode, conceal losses.

    Event loop thread. `feed` takes a message, `drain` the periodic check; both
    return [(t_ms, pcm float32 at 24 kHz), ...] to play, in order."""

    def __init__(self, decoder_factory: Callable[[], object] = OpusDecoder):
        self._dec = decoder_factory()
        self.next_seq: Optional[int] = None
        self._held: dict = {}                           # seq -> (t_ms, packet, arrived ms)
        self._transit: deque = deque(maxlen=SPREAD_KEEP)
        self._face_transit: deque = deque(maxlen=SPREAD_KEEP)
        self.target_ms = TARGET_START_MS
        self.frames = 0                                 # decoded from packets
        self.concealed = 0                              # made up by PLC
        self.late = 0                                   # arrived after their turn
        self.skipped = 0                                # gaps too long to conceal
        self.messages = 0
        self._late_run = 0

    @property
    def pending(self) -> bool:
        return bool(self._held)

    def feed(self, data: bytes, now_ms: float, starving: bool = False) -> list:
        frames = unpack_voice(data)
        if frames is None:
            return []
        self.messages += 1
        self._note_transit(P.diff_t_ms(int(now_ms) & _MASK, frames[0][1]))
        for seq, t_ms, packet in frames:
            if self.next_seq is None:
                self.next_seq = seq
            d = _seq_diff(seq, self.next_seq)
            if d < -RESET_BEHIND or d > RESET_AHEAD:     # the sender started again, or a long hole: begin anew
                self._held.clear()
                self.next_seq, d = seq, 0
            if d < 0:
                self.late += 1                          # its place was already played or concealed
                self._late_run += 1
                if self._late_run < LATE_RESET:
                    continue
                self._held.clear()                      # one late frame after another: a new stream
                self.next_seq = seq
            self._late_run = 0
            self._held.setdefault(seq, (t_ms, packet, now_ms))
        return self.drain(now_ms, starving)

    def drain(self, now_ms: float, starving: bool = False) -> list:
        """Release what is due: frames in order, and a missing one once it has
        been waited for long enough (or the speaker is about to run dry)."""
        out = []
        while self._held and self.next_seq is not None:
            item = self._held.pop(self.next_seq, None)
            if item is not None:
                t_ms, packet, _ = item
                try:
                    pcm = self._dec.decode(packet)
                except ValueError as exc:
                    log.debug("bad voice packet: %s", exc)
                    pcm = self._conceal()
                else:
                    self.frames += 1
                out.append((t_ms, pcm))
                self.next_seq = (self.next_seq + 1) & 0xFFFF
                continue
            waited = now_ms - min(a for _, _, a in self._held.values())
            if not (starving or waited >= self.target_ms):
                break
            ahead = min(self._held, key=lambda s: _seq_diff(s, self.next_seq))
            gap = _seq_diff(ahead, self.next_seq)
            t_next = self._held[ahead][0]
            if gap > MAX_CONCEAL:
                self.skipped += gap
                self.next_seq = ahead
                continue
            for k in range(gap):
                out.append(((t_next - FRAME_MS * (gap - k)) & _MASK, self._conceal()))
                self.concealed += 1
            self.next_seq = ahead
        return out

    def _conceal(self) -> np.ndarray:
        lost = getattr(self._dec, "decode_lost", None)
        if lost is None:
            return np.zeros(FRAME_SAMPLES, np.float32)
        try:
            return lost(FRAME_SAMPLES)
        except Exception:
            return np.zeros(FRAME_SAMPLES, np.float32)

    def note_face(self, now_ms: float, t_ms: int) -> None:
        """A motion message from the same peer arrived now; `t_ms` is its first (oldest) code's capture time."""
        self._face_transit.append(float(P.diff_t_ms(int(now_ms) & _MASK, t_ms)))
        self._update_target()

    def _note_transit(self, transit_ms: float) -> None:
        self._transit.append(float(transit_ms))
        self._update_target()

    def _update_target(self) -> None:
        """Arrival minus capture time, for voice and face (the clocks' offset is
        the same for both, so only differences matter). The allowance covers 95 %
        of the voice's spread plus a frame, and 95 % of the face codes' lateness
        behind the earliest voice."""
        if len(self._transit) < 10:
            return
        v = np.asarray(self._transit)
        need = float(np.percentile(v, 95) - v.min()) + FRAME_MS
        if len(self._face_transit) >= 10:
            need = max(need, float(np.percentile(np.asarray(self._face_transit), 95) - v.min()) + FACE_MARGIN_MS)
        self.target_ms = float(np.clip(need, TARGET_MIN_MS, TARGET_MAX_MS))

    def stats(self) -> dict:
        total = self.frames + self.concealed
        return {"messages": self.messages, "frames": self.frames, "concealed": self.concealed,
                "late": self.late, "skipped": self.skipped,
                "concealed_share": round(self.concealed / total, 4) if total else 0.0,
                "jitter_target_ms": round(self.target_ms, 1)}


def is_quiet(pcm: np.ndarray) -> bool:
    """A pause in the voice (below ~-40 dBFS), where silence can be added unheard."""
    return pcm.size == 0 or float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64)))) < QUIET_RMS


__all__ = ["is_quiet", "VOICE_MAGIC", "VOICE_VERSION", "VOICE_P2P_VERSION", "FRAMES_PER_MESSAGE", "pack_voice", "unpack_voice",
           "P2PVoice", "VoiceReceiver"]
