"""Wire format between the relay server and the conference clients.

This is the protocol the team's conference app already speaks (D:/FYP/FOMM/fomm_conference/
audio_relay.py), so that client works with this server unchanged:

  WebSocket  ws://host:8770/v1/conf?room=&peer=&name=&speaks=&hear=&token=
             carries JSON control both ways, and audio until the WebRTC channel is open.
  WebRTC     an aiortc datachannel "voice", negotiated id 1, ordered, maxPacketLifeTime 300 ms,
             offered by the client ({"type": "rtc_offer"}), answered by the server ({"type": "rtc_answer"}).

Binary messages (all integers little-endian):

  'U' up     <BBHI  magic 'U', version 1, seq u16, t_ms u32  + one 20 ms Opus packet (24 kHz mono)
  'V' down   <BBBBHI magic 'V', version 1, flags (bit 0 = translated), id_len, seq u16, t_ms u32
             + speaker peer id (utf-8, id_len bytes) + one Opus packet
  'M' down   SemFace addition: mouth articulation predicted from the translated audio. It is one
             semface.code.packet mouth packet (magic 'M', version u8, seq u16, t_ms u32, then the 22
             MOUTH_ARTICULATION channels as uint8 = value*255), followed by a trailer naming the
             speaker: peer id (utf-8) + one byte id_len. The trailer is at the END so that a plain
             `decode_mouth(buf)` still reads the packet, and old clients ignore it (magic is not 'V').

t_ms is always the sender's capture clock. A pass-through 'V' keeps the sender's own stamp; a
translated 'V' (and its 'M' packets) is stamped with t_ms(source start of its clause) + offset into
the translation, so the receiver's audio-playhead A/V sync keeps working.

JSON control (server -> client): joined, rtc_answer, error {code, message}, text and utterance_end
{speaker, utterance, target_text, source_text, lang}. (client -> server): rtc_offer, configure
{hear, speaks}, leave, ping.
"""
from __future__ import annotations

import inspect
import json
import struct
from dataclasses import dataclass

import numpy as np

from semface.code.channels import MOUTH_ARTICULATION

VERSION = 1
MAGIC_UP = ord("U")
MAGIC_DOWN = ord("V")
MAGIC_MOUTH = ord("M")
FLAG_TRANSLATED = 1 << 0

SAMPLE_RATE = 24_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480

RTC_LABEL = "voice"
RTC_CHANNEL_ID = 1
RTC_PACKET_LIFETIME_MS = 300

UP = struct.Struct("<BBHI")  # magic, version, seq, t_ms
DOWN = struct.Struct("<BBBBHI")  # magic, version, flags, id_len, seq, t_ms
MASK32 = 0xFFFFFFFF

N_ARTICULATION = len(MOUTH_ARTICULATION)  # 22
_MOUTH_HDR = struct.Struct("<BBHI")  # magic, version, seq, t_ms
MOUTH_PACKET_SIZE = _MOUTH_HDR.size + N_ARTICULATION  # 30


# ── t_ms clock arithmetic (wraps at 2**32 ms, ~49.7 days) ─────────────────────

def diff_t_ms(a: int, b: int) -> int:
    """a - b for two wrapping t_ms clocks, assuming the true gap is under 2**31 ms."""
    d = (a - b) & MASK32
    return d - 0x100000000 if d >= 0x80000000 else d


def add_t_ms(t_ms: int, delta_ms: float) -> int:
    return int(round(t_ms + delta_ms)) & MASK32


# ── 'U' upstream ──────────────────────────────────────────────────────────────

@dataclass
class UpPacket:
    seq: int
    t_ms: int
    payload: bytes  # one Opus packet


def pack_up(seq: int, t_ms: int, payload: bytes) -> bytes:
    return UP.pack(MAGIC_UP, VERSION, seq & 0xFFFF, t_ms & MASK32) + payload


def unpack_up(data: bytes) -> UpPacket:
    if len(data) <= UP.size or data[0] != MAGIC_UP:
        raise ValueError("not an upstream voice packet")
    _, version, seq, t_ms = UP.unpack_from(data)
    if version != VERSION:
        raise ValueError(f"unsupported voice packet version {version}")
    return UpPacket(seq, t_ms, bytes(data[UP.size:]))


# ── 'V' downstream ────────────────────────────────────────────────────────────

@dataclass
class DownPacket:
    peer_id: str
    seq: int
    t_ms: int
    translated: bool
    payload: bytes


def _peer_bytes(peer_id: str) -> bytes:
    raw = peer_id.encode("utf-8")
    if len(raw) > 255:
        raise ValueError("peer id longer than 255 bytes")
    return raw


def pack_down(peer_id: str, seq: int, t_ms: int, payload: bytes, translated: bool) -> bytes:
    pid = _peer_bytes(peer_id)
    flags = FLAG_TRANSLATED if translated else 0
    return DOWN.pack(MAGIC_DOWN, VERSION, flags, len(pid), seq & 0xFFFF, t_ms & MASK32) + pid + payload


def unpack_down(data: bytes) -> DownPacket:
    if len(data) <= DOWN.size or data[0] != MAGIC_DOWN:
        raise ValueError("not a downstream voice packet")
    _, _, flags, id_len, seq, t_ms = DOWN.unpack_from(data)
    start = DOWN.size + id_len
    if len(data) < start:
        raise ValueError("voice packet shorter than its peer id")
    peer_id = bytes(data[DOWN.size:start]).decode("utf-8", errors="replace")
    return DownPacket(peer_id, seq, t_ms, bool(flags & FLAG_TRANSLATED), bytes(data[start:]))


# ── 'M' mouth articulation ────────────────────────────────────────────────────
# The packet itself belongs to semface/code/packet.py (another module's job). It is used when it is
# importable and has the agreed byte format; otherwise this identical local copy is used.

def _local_encode_mouth(seq: int, t_ms: int, articulation: np.ndarray) -> bytes:
    art = np.asarray(articulation, np.float32).reshape(-1)
    if art.size != N_ARTICULATION:
        raise ValueError(f"need {N_ARTICULATION} articulation values, got {art.size}")
    q = np.clip(np.rint(art * 255.0), 0, 255).astype(np.uint8)
    return _MOUTH_HDR.pack(MAGIC_MOUTH, VERSION, seq & 0xFFFF, t_ms & MASK32) + q.tobytes()


def _local_decode_mouth(buf: bytes) -> tuple[int, int, np.ndarray]:
    if len(buf) < MOUTH_PACKET_SIZE or buf[0] != MAGIC_MOUTH:
        raise ValueError("not a mouth packet")
    _, _, seq, t_ms = _MOUTH_HDR.unpack_from(buf)
    art = np.frombuffer(bytes(buf[_MOUTH_HDR.size:MOUTH_PACKET_SIZE]), np.uint8).astype(np.float32) / 255.0
    return seq, t_ms, art


def _shared_mouth_codec():
    """(encode(seq, t_ms, art), decode(buf) -> (seq, t_ms, art)) from semface.code.packet, or None.

    Its argument order is not assumed: it is called by keyword, and the result must decode with the
    local format (magic 'M', seq, t_ms, 22 x uint8) or it is not used.
    """
    try:
        from semface.code import packet as shared
        enc, dec = shared.encode_mouth, shared.decode_mouth
        names = list(inspect.signature(enc).parameters)
    except Exception:
        return None
    if "seq" not in names or "t_ms" not in names:
        return None
    art_name = next(n for n in names if n not in ("seq", "t_ms"))

    def encode(seq: int, t_ms: int, articulation: np.ndarray) -> bytes:
        return enc(**{"seq": seq, "t_ms": t_ms, art_name: articulation})

    def decode(buf: bytes) -> tuple[int, int, np.ndarray]:
        out = dec(buf)
        if isinstance(out, tuple) and len(out) == 3:
            seq, t_ms, art = out
        else:  # an object with fields
            seq, t_ms = out.seq, out.t_ms
            art = getattr(out, "articulation", getattr(out, "values", None))
        return int(seq), int(t_ms), np.asarray(art, np.float32)

    try:  # must match the agreed byte format exactly
        probe = np.linspace(0, 1, N_ARTICULATION, dtype=np.float32)
        raw = encode(7, 123456, probe)
        if raw != _local_encode_mouth(7, 123456, probe):
            return None
        seq, t_ms, art = decode(raw)
        if (seq, t_ms) != (7, 123456) or not np.allclose(art, probe, atol=1 / 255):
            return None
    except Exception:
        return None
    return encode, decode


_shared = _shared_mouth_codec()
MOUTH_CODEC_SOURCE = "semface.code.packet" if _shared else "local fallback"


def encode_mouth(seq: int, t_ms: int, articulation: np.ndarray) -> bytes:
    """One mouth packet: magic 'M', version, seq u16, t_ms u32, 22 x uint8."""
    return _shared[0](seq, t_ms, articulation) if _shared else _local_encode_mouth(seq, t_ms, articulation)


def decode_mouth(buf: bytes) -> tuple[int, int, np.ndarray]:
    """(seq, t_ms, articulation float32[22]) from a mouth packet."""
    return _shared[1](buf) if _shared else _local_decode_mouth(buf)


def pack_mouth_down(peer_id: str, mouth_packet: bytes) -> bytes:
    """A mouth packet for a listener: the packet, then the speaker's id, then one byte id_len."""
    pid = _peer_bytes(peer_id)
    return bytes(mouth_packet) + pid + bytes([len(pid)])


def unpack_mouth_down(data: bytes) -> tuple[str, bytes]:
    """(speaker peer id, the bare mouth packet) from a downstream 'M' message."""
    if len(data) < MOUTH_PACKET_SIZE + 1 or data[0] != MAGIC_MOUTH:
        raise ValueError("not a downstream mouth packet")
    id_len = data[-1]
    end = len(data) - 1 - id_len
    if end < MOUTH_PACKET_SIZE:
        raise ValueError("mouth packet trailer is inconsistent")
    return bytes(data[end:-1]).decode("utf-8", errors="replace"), bytes(data[:end])


# ── JSON control messages ─────────────────────────────────────────────────────

def msg_joined(room: str, peer: str, rtc: bool, delay_s: float, languages: list[str]) -> dict:
    return {"type": "joined", "room": room, "peer": peer, "rtc": rtc, "delay_s": delay_s,
            "languages": languages}


def msg_voice(speaker: str, final: bool, seconds: float) -> dict:
    """To the speaker themself: the relay has their voice reference (provisional, or `final`). A client that sends
    its first seconds at a higher Opus bitrate for the voice clone drops to its normal bitrate on `final`."""
    return {"type": "voice", "speaker": speaker, "final": bool(final), "seconds": round(float(seconds), 2)}


def msg_error(code: str, message: str) -> dict:
    return {"type": "error", "code": code, "message": message}


def msg_caption(kind: str, speaker: str, utterance: int, target_text: str, source_text: str,
                lang: str, t_ms: int | None = None) -> dict:
    """`text` (the utterance's translation so far) or `utterance_end` (its final translation)."""
    if kind not in ("text", "utterance_end"):
        raise ValueError(kind)
    msg = {"type": kind, "speaker": speaker, "utterance": utterance, "target_text": target_text,
           "source_text": source_text, "lang": lang}
    if t_ms is not None:
        msg["t_ms"] = t_ms & MASK32
    return msg


def parse_json(text: str | bytes) -> dict | None:
    try:
        msg = json.loads(text)
    except (ValueError, UnicodeDecodeError):
        return None
    return msg if isinstance(msg, dict) else None
