# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
The conference's audio path: Opus through the relay (translation) server.

    mic ─▶ resample 24 kHz ─▶ 20 ms Opus packets ─▶ server ─┬▶ forwarded untouched
                                                            └▶ or translated first
    server ─▶ 'V' Opus packets from every other participant ─▶ decode ─▶ on_voice(...)
           ─▶ 'M' audio-driven mouth for translated speech    ─────────▶ on_mouth(...)

Downstream frames (little-endian; the authority is semface/server/protocol.py):

  'V'  magic | version | flags | id_len | seq u16 | t_ms u32 | speaker id | Opus packet
       flags bit 0 = translated.
  'M'  one semface.code.packet mouth packet (30 bytes: magic 'M', version,
       seq u16, t_ms u32, 22 x uint8) | speaker id (utf-8) | id_len u8.
       The speaker trailer sits at the end so decode_mouth reads the front.
       Its t_ms is on the translated audio's clock, the same axis as the 'V'
       packets it goes with, so the receiver samples it at that peer's audio
       playhead.

Nothing about audio travels over the peer-to-peer datachannels; those carry
the SemanticCode packets and the reference frames only. What keeps lips on the voice is the
`t_ms` every packet carries, the sender's capture clock — the same clock the
motion packets are stamped with. The server preserves it: a pass-through packet
keeps the sender's own stamp, and a translated packet is stamped with when its
source speech began plus the offset into the translation. The receiver feeds it
to AVSync exactly as before, so video renders against the audible voice, and
the 'M' mouth (same t_ms axis as the translated 'V' packets) is sampled at
that same playhead.

Transport: the WebSocket to the server always carries control (join, WebRTC
signaling). Audio starts on it too, then moves to an unreliable
WebRTC datachannel to the server (UDP: a late packet is dropped rather than
stalling everything behind it, as TCP would). If the channel can't be set up —
server without aiortc, UDP blocked — audio simply stays on the WebSocket.

The relay reconnects by itself if the server drops, and the call carries on
(video keeps flowing) while it is away.
"""

import asyncio
import json
import logging
import struct
import threading
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlencode

import numpy as np

from . import protocol as P
from .opus_codec import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, OpusDecoder, OpusEncoder

log = logging.getLogger("audio_relay")

MAGIC_UP = ord("U")
MAGIC_DOWN = ord("V")
MAGIC_MOUTH = ord("M")
VERSION = 1
FLAG_TRANSLATED = 1 << 0
_UP = struct.Struct("<BBHI")                # magic, version, seq, t_ms
_DOWN = struct.Struct("<BBBBHI")            # magic, version, flags, id_len, seq, t_ms
_MASK = 0xFFFFFFFF
_REANCHOR_MS = 30                           # mic clock vs wall clock drift tolerated

# The GPU server is reached through an SSH tunnel:
#   ssh -N -L 8770:127.0.0.1:8770 <user>@<gpu-server>
DEFAULT_SERVER = "ws://127.0.0.1:8770/v1/conf"
RTC_CHANNEL_ID = 1                          # pre-negotiated "voice" channel, both ends
RTC_PACKET_LIFETIME_MS = 300
RTC_BACKPRESSURE_BYTES = 32 * 1024

# The 36 languages the translation server can speak (SPEECH_OUTPUT_LANGS in
# translation_server/src/engine.py), for the lobby's language lists.
LANG_NAMES = {
    "ar": "Arabic", "bn": "Bengali", "ca": "Catalan", "zh": "Chinese",
    "cs": "Czech", "da": "Danish", "nl": "Dutch", "en": "English",
    "et": "Estonian", "fi": "Finnish", "fr": "French", "de": "German",
    "hi": "Hindi", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "mt": "Maltese", "fa": "Persian", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak",
    "es": "Spanish", "sw": "Swahili", "sv": "Swedish", "tl": "Tagalog",
    "te": "Telugu", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian",
    "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "cy": "Welsh",
}


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code, code)


# ── server -> client frames ──────────────────────────────────────────────────

MOUTH_PACKET_BYTES = 30                     # semface.code.packet mouth packet


@dataclass
class DownFrame:
    flags: int
    seq: int
    t_ms: int
    speaker: str            # the speaker's signaling peer id
    payload: bytes          # one Opus packet

    @property
    def translated(self) -> bool:
        return bool(self.flags & FLAG_TRANSLATED)


def parse_down(data: bytes) -> Optional[DownFrame]:
    """A 'V' voice frame, or None if it is not a well-formed one."""
    if len(data) <= _DOWN.size or data[0] != MAGIC_DOWN:
        return None
    _magic, _version, flags, id_len, seq, t_ms = _DOWN.unpack_from(data)
    start = _DOWN.size + id_len
    if len(data) < start:
        return None
    speaker = bytes(data[_DOWN.size:start]).decode(errors="replace")
    return DownFrame(flags, seq, t_ms, speaker, bytes(data[start:]))


def parse_mouth_down(data: bytes) -> Optional[tuple[str, bytes]]:
    """(speaker id, bare mouth packet) from an 'M' frame, or None."""
    if len(data) < MOUTH_PACKET_BYTES + 1 or data[0] != MAGIC_MOUTH:
        return None
    id_len = data[-1]
    end = len(data) - 1 - id_len
    if end < MOUTH_PACKET_BYTES:
        return None
    return bytes(data[end:-1]).decode(errors="replace"), bytes(data[:end])


def pack_down(speaker: str, seq: int, t_ms: int, payload: bytes,
              translated: bool = False) -> bytes:
    """A 'V' frame as the server makes it (for tests and local tools)."""
    sid = speaker.encode()
    flags = FLAG_TRANSLATED if translated else 0
    return _DOWN.pack(MAGIC_DOWN, VERSION, flags, len(sid), seq & 0xFFFF, t_ms & _MASK) + sid + payload


def pack_mouth_down(speaker: str, mouth_packet: bytes) -> bytes:
    """An 'M' frame as the server makes it: packet + speaker id + id_len."""
    sid = speaker.encode()
    return bytes(mouth_packet) + sid + bytes([len(sid)])


class DownlinkRouter:
    """Routes server->client frames by kind and speaker:

      'V' -> decoded PCM to on_voice(speaker, t_ms, pcm, translated)
      'M' -> the mouth packet to on_mouth(speaker, packet_bytes)

    One Opus decoder per (speaker, original|translated): the two are
    different streams and share no codec state."""

    def __init__(self, on_voice: Callable[[str, int, np.ndarray, bool], None],
                 on_mouth: Optional[Callable[[str, bytes], None]] = None,
                 on_rx: Optional[Callable[[str, int], None]] = None,
                 decoder_factory: Callable[[], object] = OpusDecoder):
        self.on_voice, self.on_mouth, self.on_rx = on_voice, on_mouth, on_rx
        self._decoder_factory = decoder_factory
        self._decoders: dict = {}
        self.mouth_frames = 0

    def feed(self, data: bytes) -> Optional[str]:
        """Handle one frame; returns "voice", "mouth" or None (ignored)."""
        if data[:1] == b"M":
            mouth = parse_mouth_down(data)
            if mouth is None or self.on_mouth is None:
                return None
            self.mouth_frames += 1
            self.on_mouth(*mouth)
            return "mouth"
        frame = parse_down(data)
        if frame is None:
            return None
        key = (frame.speaker, frame.translated)
        decoder = self._decoders.get(key)
        if decoder is None:
            decoder = self._decoders[key] = self._decoder_factory()
        try:
            pcm = decoder.decode(frame.payload)
        except ValueError as exc:
            log.debug("bad voice packet from %s: %s", frame.speaker, exc)
            return None
        if self.on_rx is not None:
            self.on_rx(frame.speaker, len(data))
        if pcm.size:
            self.on_voice(frame.speaker, frame.t_ms, pcm, frame.translated)
        return "voice"


class _MicResampler:
    """Native mic rate -> 24 kHz, carrying filter state across chunks."""

    def __init__(self, src_rate: int):
        self.src_rate = int(src_rate)
        self._stream = None
        self._torch = None
        if self.src_rate == SAMPLE_RATE:
            return
        try:
            import soxr
            self._stream = soxr.ResampleStream(self.src_rate, SAMPLE_RATE, 1,
                                               dtype="float32", quality="HQ")
        except Exception:
            import torchaudio.functional as AF          # per-chunk: slight edge artefacts
            self._torch = AF
            log.warning("soxr not installed; resampling the mic per chunk "
                        "(pip install soxr for cleaner audio)")

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        pcm = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        if self.src_rate == SAMPLE_RATE:
            return pcm
        if self._stream is not None:
            return self._stream.resample_chunk(pcm)
        import torch
        out = self._torch.resample(torch.from_numpy(pcm)[None, :], self.src_rate, SAMPLE_RATE)
        return out.squeeze(0).numpy()


class AudioRelay:
    """One participant's audio connection to the translation server."""

    def __init__(self, url: str, room: str, name: str, *, speaks: str = "en",
                 hear: Optional[str] = None, token: Optional[str] = None,
                 bitrate_kbps: float = 24.0, enrol_kbps: Optional[float] = 64.0, enrol_max_s: float = 60.0,
                 transport: str = "rtc",
                 ice_servers: Optional[list] = None,
                 on_voice: Callable[[str, int, np.ndarray, bool], None],
                 on_mouth: Optional[Callable[[str, bytes], None]] = None,
                 on_tx: Optional[Callable[[int], None]] = None,
                 on_rx: Optional[Callable[[str, int], None]] = None,
                 on_caption: Optional[Callable[[str, int, str], None]] = None,
                 on_notice: Optional[Callable[[str], None]] = None):
        self.url, self.room, self.name = url, room, name
        self.speaks, self.hear, self.token = speaks, hear, token
        self.on_tx = on_tx
        self.on_caption = on_caption        # (speaker id, utterance, translated text)
        self.on_notice = on_notice or (lambda msg: None)
        self.transport = transport                      # "rtc" (WebRTC, WebSocket fallback) | "ws"
        self.ice_servers = ice_servers
        self.mic_rate = SAMPLE_RATE
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.peer_id: Optional[str] = None
        self.connected = threading.Event()
        # The relay clones the voice from the first ~15 s it hears. Opus at 24 kbps costs that clone 0.037 ECAPA
        # similarity to the real voice, at 64 kbps 0.008 (60 FLEURS speakers, 10 Dec, train/audio/opus_bitrate.py
        # clone): so the uplink starts at `enrol_kbps` and drops to `bitrate_kbps` when the relay says the voice is
        # final ("voice" notice), or after `enrol_max_s` of audio from a relay that never says so.
        self.bitrate_kbps = float(bitrate_kbps)
        self.enrol_kbps = float(enrol_kbps) if enrol_kbps and enrol_kbps > bitrate_kbps else None
        self.enrol_max_s = float(enrol_max_s)
        self._enc = OpusEncoder(self.enrol_kbps or self.bitrate_kbps)   # raises early if Opus is missing
        self._want_kbps = self._enc.bitrate_kbps       # set by the event loop, applied by the audio thread
        self._enrol_left_s = self.enrol_max_s if self.enrol_kbps else 0.0
        # 'V' voice and 'M' mouth frames, routed per speaker
        self.router = DownlinkRouter(on_voice, on_mouth, on_rx)
        self._resampler: Optional[_MicResampler] = None
        self._buf = np.zeros(0, np.float32)
        self._buf_t = 0.0
        self._seq = 0
        self._q: Optional[asyncio.Queue] = None
        self._closing = False
        self._ws = None
        self._pc = None                                 # aiortc connection to the server
        self._dc = None                                 # its "voice" channel, once open
        self._rtc_notified = False
        self._rtc_task = None
        self._tr_id = 0
        self._tr_pending: dict = {}                     # request id -> callback (chat translation)
        # A voice recorded in the lobby (voice_profile.VoiceProfile.message()): sent after every join, so the relay
        # speaks with it from the first clause and needs no live enrolment (no high-bitrate start either).
        self.voice_profile: Optional[dict] = None

    # ── lifecycle (event loop thread) ────────────────────────────────────────

    def attach(self, loop: asyncio.AbstractEventLoop, peer_id: str):
        """Called once the signaling server has given us our id."""
        self.loop, self.peer_id = loop, peer_id
        self._q = asyncio.Queue(maxsize=100)

    async def run(self):
        import aiohttp
        async with aiohttp.ClientSession() as session:
            failures = 0
            while not self._closing:
                try:
                    async with session.ws_connect(self._url(), heartbeat=20,
                                                  max_msg_size=0) as ws:
                        failures = 0
                        await self._serve(ws)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if failures == 0:
                        self.on_notice(f"Voice server unreachable ({exc}); retrying…")
                    log.warning("voice server: %s", exc)
                    failures += 1
                finally:
                    self.connected.clear()
                    self._ws = None
                if not self._closing:
                    await asyncio.sleep(3.0)

    async def _serve(self, ws):
        from aiohttp import WSMsgType
        self._ws = ws
        self._reset_tx()
        self._begin_enrolment()                         # a new connection: the relay learns the voice again
        self.connected.set()
        sender = asyncio.create_task(self._send_loop(ws))
        if self.transport == "rtc":
            self._rtc_task = asyncio.create_task(self._rtc_start(ws))   # keep a reference
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    self._on_down(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self._on_text(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING,
                                  WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
        finally:
            sender.cancel()
            await self._rtc_close()
        if not self._closing:
            self.on_notice("Voice server disconnected; reconnecting…")

    # ── WebRTC upgrade of the audio path ─────────────────────────────────────

    async def _rtc_start(self, ws):
        """Offer the server a WebRTC connection; audio moves to it once the
        datachannel opens. Any failure just leaves audio on the WebSocket."""
        try:
            from aiortc import RTCConfiguration, RTCPeerConnection
        except ImportError:
            log.warning("aiortc is not installed; voice stays on the WebSocket")
            return
        await self._rtc_close()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=self.ice_servers or []))
        dc = pc.createDataChannel("voice", negotiated=True, id=RTC_CHANNEL_ID, ordered=True,
                                  maxPacketLifeTime=RTC_PACKET_LIFETIME_MS)
        self._pc = pc

        @dc.on("open")
        def _open():
            self._dc = dc
            log.info("voice moved to a WebRTC datachannel")
            if not self._rtc_notified:
                self._rtc_notified = True
                self.on_notice("Voice: WebRTC")

        @dc.on("close")
        def _closed():
            if self._dc is dc:
                self._dc = None

        @dc.on("message")
        def _message(data):
            if isinstance(data, bytes):
                self._on_down(data)

        @pc.on("connectionstatechange")
        async def _state():
            if pc.connectionState in ("failed", "closed") and self._dc is dc:
                self._dc = None
                log.info("WebRTC %s; voice back on the WebSocket", pc.connectionState)

        try:
            await pc.setLocalDescription(await pc.createOffer())
            await ws.send_str(json.dumps({"type": "rtc_offer", "sdp": pc.localDescription.sdp}))
        except Exception as exc:
            log.warning("could not start WebRTC voice (%s); using the WebSocket", exc)
            await self._rtc_close()

    async def _rtc_answer(self, sdp: str):
        from aiortc import RTCSessionDescription
        if self._pc is None:
            return
        try:
            await self._pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))
        except Exception as exc:
            log.warning("WebRTC answer rejected (%s); using the WebSocket", exc)
            await self._rtc_close()

    async def _rtc_close(self):
        pc, self._pc, self._dc = self._pc, None, None
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass

    async def close(self):
        self._closing = True
        ws = self._ws
        if ws is not None and not ws.closed:
            try:
                await ws.send_str(json.dumps({"type": "leave"}))
                await ws.close()
            except Exception:
                pass

    def _url(self) -> str:
        query = {"room": self.room, "peer": self.peer_id, "name": self.name,
                 "speaks": self.speaks or ""}
        if self.hear:
            query["hear"] = self.hear
        if self.token:
            query["token"] = self.token
        sep = "&" if "?" in self.url else "?"
        return f"{self.url}{sep}{urlencode(query)}"

    async def _send_loop(self, ws):
        while True:
            item = await self._q.get()
            dc = self._dc
            if dc is not None and dc.readyState == "open":
                if dc.bufferedAmount > RTC_BACKPRESSURE_BYTES:
                    continue                            # congested: drop, stay live
                try:
                    dc.send(item)
                except Exception:
                    self._dc = None
                    await ws.send_bytes(item)
            else:
                await ws.send_bytes(item)
            if self.on_tx is not None:
                self.on_tx(len(item))

    # ── mic -> server (mic thread) ───────────────────────────────────────────

    def request_translation(self, texts: list, source: str, target: str,
                            callback: Callable[[Optional[list]], None], timeout_s: float = 15.0) -> bool:
        """Chat: have the voice server translate `texts`. `callback(list or None)`
        runs on the event loop thread (None: no answer, e.g. an older server).
        Any thread; False if not connected."""
        ws, loop = self._ws, self.loop
        if ws is None or loop is None or not self.connected.is_set():
            return False
        self._tr_id += 1
        rid = self._tr_id
        msg = json.dumps({"type": "translate", "id": rid, "texts": list(texts), "source": source,
                          "target": target})

        def send():
            self._tr_pending[rid] = callback
            asyncio.ensure_future(ws.send_str(msg))
            loop.call_later(timeout_s, self._translation_done, rid, None)
        loop.call_soon_threadsafe(send)
        return True

    def _translation_done(self, rid, texts) -> None:
        cb = self._tr_pending.pop(rid, None)
        if cb is not None:
            try:
                cb(texts)
            except Exception:
                log.exception("translation callback failed")

    def rejoin(self, peer_id: str) -> None:
        """Our signaling id changed (rejoined after a server restart): the
        voice server must know us by the new one. Event loop thread."""
        self.peer_id = peer_id
        ws = self._ws
        if ws is not None:
            asyncio.ensure_future(ws.close())       # run() reconnects with the new id

    def set_mic_rate(self, rate: int) -> None:
        """A different microphone (settings): resample from its rate from now on."""
        self.mic_rate = int(rate)
        self._resampler = None

    def send_mic(self, pcm: np.ndarray, t_ms: int):
        """One mic chunk at `mic_rate`, `t_ms` being the sender-clock time of its
        first sample. Called on the audio thread: encodes and hands off, never blocks."""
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
            if abs(drift) > _REANCHOR_MS:               # the mic's clock slipped: re-anchor
                self._buf_t += drift
        self._buf = np.concatenate([self._buf, pcm24])
        while self._buf.size >= FRAME_SAMPLES:
            frame, self._buf = self._buf[:FRAME_SAMPLES], self._buf[FRAME_SAMPLES:]
            stamp = int(self._buf_t) & _MASK
            self._buf_t += FRAME_MS
            if self._want_kbps != self._enc.bitrate_kbps:
                self._enc.set_bitrate(self._want_kbps)
            if self._enrol_left_s > 0:
                self._enrol_left_s -= FRAME_MS / 1000.0
                if self._enrol_left_s <= 0:             # no "voice" notice (an older relay): stop anyway
                    self._want_kbps = self.bitrate_kbps
            try:
                packet = self._enc.encode(frame)
            except Exception as exc:
                log.warning("opus encode failed: %s", exc)
                continue
            self._seq = (self._seq + 1) & 0xFFFF
            data = _UP.pack(MAGIC_UP, VERSION, self._seq, stamp) + packet
            self.loop.call_soon_threadsafe(self._put, data)

    def _put(self, item):
        q = self._q
        if q is None:
            return
        if q.full():
            try:
                q.get_nowait()                          # network behind: drop the oldest
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(item)

    def _begin_enrolment(self) -> None:
        if self.enrol_kbps and self.voice_profile is None:
            self._enrol_left_s = self.enrol_max_s
            self._want_kbps = self.enrol_kbps

    def _reset_tx(self):
        self._buf = np.zeros(0, np.float32)
        while self._q is not None and not self._q.empty():
            self._q.get_nowait()

    # ── server -> speaker (event loop thread) ────────────────────────────────

    def _on_down(self, data: bytes):
        self.router.feed(data)

    async def _on_text(self, text: str):
        try:
            ev = json.loads(text)
        except ValueError:
            return
        kind = ev.get("type")
        if kind == "rtc_answer":
            await self._rtc_answer(ev.get("sdp", ""))
        elif kind == "error" and ev.get("code") in ("rtc_unavailable", "rtc_failed"):
            log.warning("voice server: %s", ev.get("message"))     # not worth a toast
            await self._rtc_close()
        elif kind == "error":
            self.on_notice(f"Voice server: {ev.get('message', ev.get('code'))}")
        elif kind in ("text", "utterance_end"):
            # Both carry the utterance's whole translation so far.
            speaker, translation = ev.get("speaker"), ev.get("target_text")
            if kind == "utterance_end":
                log.info("[%s] heard: %s", speaker, translation)
            if speaker and translation and self.on_caption is not None:
                self.on_caption(speaker, ev.get("utterance", 0), translation)
        elif kind == "translation":
            self._translation_done(ev.get("id"), None if ev.get("error") else ev.get("texts"))
        elif kind == "voice":
            if ev.get("final") and ev.get("speaker") in (None, self.peer_id) and self._enrol_left_s > 0:
                self._enrol_left_s = 0.0
                self._want_kbps = self.bitrate_kbps
                log.info("voice relay has our voice (%.1f s reference): Opus %g kbps from now",
                         float(ev.get("seconds") or 0), self.bitrate_kbps)
        elif kind == "joined":
            log.info("voice relay joined room %r", ev.get("room"))
            if self.voice_profile is not None and self._ws is not None:
                await self._ws.send_str(json.dumps(self.voice_profile))
                log.info("sent our recorded voice (%s)", self.voice_profile.get("lang"))
