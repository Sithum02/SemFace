"""Motion bundles: several consecutive motion packets in one datachannel message.

Why bundle. A 74-byte motion packet sent alone over a WebRTC datachannel
pays far more for the transport than for itself. aiortc puts every message in
its own SCTP packet, DTLS record and UDP datagram, and the receiver answers
every one with a SACK (see `datachannel_wire_bytes` for the byte count and the
sources). At 25 codes/s that is ~34 kbps forward plus ~19 kbps of SACKs back,
for ~15 kbps of packets. Sending N consecutive codes per message divides the
per-message cost by N. The price is latency: the first code of a bundle waits
for the other N-1 to be captured, (N-1) x 40 ms at 25 fps, and the receiver
plays the bundle out at capture cadence, so every code is (N-1) x 40 ms later.

Bundles wrap packets: decoding gives back the exact bytes of every packet
(semface.code.packet format, unchanged), so the receiver handles a bundle and
a single packet the same way after `split_message`.

Bundle 'Q' (little-endian):

    offset size field
    0      1    magic b"Q"
    1      1    version << 4 | mode    (version 1; mode 0 plain, 1 delta)
    2      1    count N (1..255)
    3      2    seq u16 of the first packet; packet k has seq + k (mod 2**16)
    5      4    t_ms u32 of the first packet
    9      ...  N entries, each:
                  dt     varint (LEB128), t_ms minus the previous entry's t_ms
                         (mod 2**32); absent in entry 0
                  flags  u8, the packet's flags byte (code flags | bits << 4)
                  n_res  u8, the packet's residual count
                  body   - no face: nothing (the packet is header-only)
                         - plain: the packet's bytes after its 10-byte header
                         - delta: see below

Delta mode. An entry is delta-coded when it has a face, the previous entry in
the bundle has a face, and both use the same blend bit depth; otherwise its
body is plain, so every bundle can be decoded on its own (the motion channel
is lossy, so nothing may depend on an earlier message). A delta body holds
the 6 pose and 52 blend integers of the packet minus those of the previous
entry, zigzag-mapped and written as Exp-Golomb codes (order 3 for pose, 0 for
blend), MSB first, padded to a whole byte; then the 2R residual bytes as they
are. The orders were chosen on the real webcam codes in outputs/codes/: about
18-23 bytes per delta entry against 64 plain (most blend channels do not move
between frames, and a 0 costs one bit).

Bundle 'R' (arithmetic-coded with frozen tables; little-endian header):

    offset size field
    0      1    magic b"R"
    1      1    tag of the probability tables (static_coder.MotionTables.tag);
                a receiver decodes with whichever shipped tables carry that tag
                (static_coder.known_tables) and drops a bundle whose tag it
                does not know
    2      1    count N (1..255)
    3      2    seq u16 of the first packet; packet k has seq + k
    5      4    t_ms u32 of the first packet
    9      ...  one range-coded stream (static_coder.py) of the N entries:
                  dt      entries 1+: t_ms minus the previous entry's (signed,
                          mod 2**32); entry 1 as is, later ones as the change
                          from the previous dt
                  header  one bit "flags byte and n_res as predicted" (entry
                          0: 0 and 0; later: the previous entry's bit depth,
                          face, no keyframe, same n_res); else both raw
                  body    no face: nothing. Intra (first face entry, or the
                          previous one has no face or another bit depth): the
                          6 pose and 52 blend integers as they are. Otherwise
                          pose minus the previous entry's (or minus the linear
                          prediction 2 prev - prev2 when the two previous
                          entries qualify), blend minus the previous entry's,
                          with the blend tables picked by the previous value.
                          Then the 2R residual bytes, raw.
Intra and delta values, pose and blend, have their own tables, one row per
channel. Nothing depends on an earlier message: the tables are static. The
decoded packets are byte-identical to what 'Q' gives.

Tables of layout 3 (static_coder.py; motion_r3.npz) code the same fields after
a transform that the tables carry: the blend values after an integer mid/side
transform of left/right pairs, in a fixed channel order, each row picked also
by a partner channel coded before it and by the channel's own previous change;
the pose in coarser steps (`pose_div` times the packet's). The blend stays
exact; the pose comes back rounded to those steps (`r_received` gives what a
receiver gets), which is the one lossy part. With the default
tables (fitted on public HDTF train clips), 173 bits per code at N=3 against
329 for 'Q' on the 54 HDTF test clips (tools/fit_motion_tables.py); live on
d11 with the first tables, 95 B per 3-code message against 139. The Bundler sends what
'Q' would whenever that is not larger, so 'R' never costs more.
"""
from __future__ import annotations

import struct
from typing import Iterable, Optional, Sequence

import numpy as np

from . import static_coder as sc
from .packet import HEADER_SIZE, N_BLEND, PACKET_MAGIC, _pack_bits, _unpack_bits, packet_size
from .semantic_code import FLAG_KEYFRAME, FLAG_NO_FACE

BUNDLE_MAGIC = b"Q"
RBUNDLE_MAGIC = b"R"
BUNDLE_MAGICS = (BUNDLE_MAGIC, RBUNDLE_MAGIC)
FORMATS = ("Q", "R")
BUNDLE_VERSION = 1
MODE_PLAIN, MODE_DELTA = 0, 1
MAX_BUNDLE = 255

# The 'S' header the bundle rebuilds; bundles carry packet version 1 only.
_PKT_HDR = struct.Struct("<cBHIBB")         # magic, version, seq, t_ms, flags, n_res
_PKT_VERSION = 1
_BUNDLE_HDR = struct.Struct("<cBBHI")       # magic, version|mode, count, seq0, t0
BUNDLE_HEADER_SIZE = _BUNDLE_HDR.size       # 9
# 'R' has the same layout with the table tag in place of version|mode.

N_POSE = 6
POSE_EG_ORDER = 3       # head pose moves a few 0.01-degree / 1/16384 steps per frame
BLEND_EG_ORDER = 0      # most blendshapes do not change between frames
_MASK32 = 0xFFFFFFFF


# ── transport overhead (what bundling saves) ─────────────────────────────────
#
# Bytes on the wire for one datachannel message of n bytes between two aiortc
# peers, over IPv4:
#   SCTP common header           12 B   RFC 4960 s3.1
#   SCTP DATA chunk header       16 B   RFC 4960 s3.3.1; the chunk is padded to 4 B
#   DTLS 1.2 record header       13 B   RFC 6347 s4.1
#   AES-128-GCM nonce + tag   8 + 16 B  RFC 5288 s3 (aiortc offers
#                                       ECDHE-ECDSA-AES128-GCM-SHA256 first)
#   UDP header                    8 B   RFC 768
#   IPv4 header                  20 B   RFC 791, no options (IPv6: 40 B)
# aiortc sends one chunk per SCTP packet (RTCSctpTransport._send_chunk: "no
# bundling for now") and answers every packet carrying DATA with a SACK at
# once (RTCSctpTransport._handle_data -> _send_sack), so each message also
# costs a SACK the other way: 12 + 16 (SACK chunk without gap blocks, RFC 4960
# s3.3.4) + 37 + 28 = 93 B. Browsers delay SACKs (every second packet or
# 200 ms) and bundle chunks, so this is the aiortc-to-aiortc figure. Ethernet
# framing (38 B incl. preamble and gap) is not counted, as is usual for IP
# bitrates. The app measures the DTLS-level bytes too (peer.py), which checks
# this model.

SCTP_COMMON_HEADER = 12
SCTP_DATA_CHUNK_HEADER = 16
SCTP_SACK_CHUNK = 16
DTLS_RECORD_OVERHEAD = 13 + 8 + 16
UDP_IPV4_HEADERS = 8 + 20


def _pad4(n: int) -> int:
    return (n + 3) & ~3


def datachannel_dtls_bytes(message_len: int) -> int:
    """UDP payload (DTLS record) bytes for one datachannel message."""
    return SCTP_COMMON_HEADER + _pad4(SCTP_DATA_CHUNK_HEADER + message_len) + DTLS_RECORD_OVERHEAD


def datachannel_wire_bytes(message_len: int) -> int:
    """IPv4 bytes on the wire for one datachannel message (forward only)."""
    return datachannel_dtls_bytes(message_len) + UDP_IPV4_HEADERS


SACK_DTLS_BYTES = SCTP_COMMON_HEADER + SCTP_SACK_CHUNK + DTLS_RECORD_OVERHEAD    # 65
SACK_WIRE_BYTES = SACK_DTLS_BYTES + UDP_IPV4_HEADERS                              # 93


# ── bit-level helpers ────────────────────────────────────────────────────────

class _BitWriter:
    def __init__(self) -> None:
        self.value = 0
        self.nbits = 0

    def write(self, value: int, nbits: int) -> None:
        self.value = (self.value << nbits) | value
        self.nbits += nbits

    def eg(self, z: int, k: int) -> None:
        """Exp-Golomb of order k for z >= 0."""
        v = z + (1 << k)
        n = v.bit_length()
        self.write(0, n - 1 - k)
        self.write(v, n)

    def to_bytes(self) -> bytes:
        pad = (-self.nbits) % 8
        return (self.value << pad).to_bytes((self.nbits + pad) // 8, "big")


class _BitReader:
    def __init__(self, buf: bytes, offset: int) -> None:
        self.buf = buf
        self.start = offset
        self.pos = offset * 8                       # absolute bit position

    def bit(self) -> int:
        byte = self.pos >> 3
        if byte >= len(self.buf):
            raise ValueError("bundle truncated inside a delta entry")
        b = (self.buf[byte] >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return b

    def bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.bit()
        return v

    def eg(self, k: int) -> int:
        zeros = 0
        while self.bit() == 0:
            zeros += 1
            if zeros > 32:
                raise ValueError("corrupt Exp-Golomb code in bundle")
        v = (1 << (zeros + k)) | self.bits(zeros + k)
        return v - (1 << k)

    def end(self) -> int:
        """Byte offset after the entry (the bits are padded to a byte)."""
        return (self.pos + 7) >> 3


def _zigzag(d: int) -> int:
    return 2 * d if d >= 0 else -2 * d - 1


def _unzigzag(z: int) -> int:
    return z >> 1 if z % 2 == 0 else -((z + 1) >> 1)


def _write_varint(out: bytearray, v: int) -> None:
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)


def _read_varint(buf: bytes, o: int) -> tuple[int, int]:
    v = shift = 0
    for _ in range(5):
        if o >= len(buf):
            raise ValueError("bundle truncated inside a varint")
        b = buf[o]
        o += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            return v, o
        shift += 7
    raise ValueError("varint too long in bundle")


# ── one packet's fields ──────────────────────────────────────────────────────

def _bits_of(flags_byte: int) -> int:
    return (flags_byte >> 4) or 8


def _split_packet(pkt: bytes) -> tuple[int, int, int, int, bytes]:
    """(seq, t_ms, flags byte, n_res, body) of one motion packet, checked."""
    if len(pkt) < HEADER_SIZE or pkt[:1] != PACKET_MAGIC:
        raise ValueError("not a SemFace motion packet")
    _, version, seq, t_ms, fbyte, n_res = _PKT_HDR.unpack_from(pkt, 0)
    if version != _PKT_VERSION:
        raise ValueError(f"bundles carry motion packet version {_PKT_VERSION}, not {version}")
    no_face = bool(fbyte & FLAG_NO_FACE)
    need = packet_size(_bits_of(fbyte), n_res, no_face)
    if len(pkt) != need:
        raise ValueError(f"motion packet is {len(pkt)} bytes, its header says {need}")
    return seq, t_ms, fbyte, n_res, bytes(pkt[HEADER_SIZE:])


def _body_ints(body: bytes, bits: int) -> tuple[list[int], list[int]]:
    pose = np.frombuffer(body, "<i2", N_POSE, 0).astype(np.int64).tolist()
    blend = _unpack_bits(body, 2 * N_POSE, N_BLEND, bits).astype(np.int64).tolist()
    return pose, blend


def _residual(body: bytes, bits: int) -> bytes:
    return body[2 * N_POSE + (N_BLEND * bits + 7) // 8:]


# ── bundle ───────────────────────────────────────────────────────────────────

def encode_bundle(packets: Sequence[bytes], *, delta: bool = True) -> bytes:
    """Consecutive motion packets (seq k+1 follows seq k) -> one 'Q' message.

    Raises ValueError for an empty or too long list, a gap in the sequence
    numbers, or a packet that is not a well-formed version-1 motion packet."""
    if not 1 <= len(packets) <= MAX_BUNDLE:
        raise ValueError(f"a bundle holds 1..{MAX_BUNDLE} packets, got {len(packets)}")
    parts = [_split_packet(p) for p in packets]
    seq0, t0 = parts[0][0], parts[0][1]
    mode = MODE_DELTA if delta else MODE_PLAIN
    out = bytearray(_BUNDLE_HDR.pack(BUNDLE_MAGIC, BUNDLE_VERSION << 4 | mode, len(parts), seq0, t0))
    prev: Optional[tuple[int, list[int], list[int]]] = None     # (bits, pose, blend) of a face entry
    prev_t = t0
    for k, (seq, t_ms, fbyte, n_res, body) in enumerate(parts):
        if seq != (seq0 + k) & 0xFFFF:
            raise ValueError(f"packet {k} has seq {seq}, expected {(seq0 + k) & 0xFFFF}")
        if k > 0:
            _write_varint(out, (t_ms - prev_t) & _MASK32)
        prev_t = t_ms
        out += bytes((fbyte, n_res))
        if fbyte & FLAG_NO_FACE:
            prev = None
            continue
        bits = _bits_of(fbyte)
        pose, blend = _body_ints(body, bits)
        if mode == MODE_DELTA and prev is not None and prev[0] == bits:
            w = _BitWriter()
            for a, b in zip(pose, prev[1]):
                w.eg(_zigzag(a - b), POSE_EG_ORDER)
            for a, b in zip(blend, prev[2]):
                w.eg(_zigzag(a - b), BLEND_EG_ORDER)
            out += w.to_bytes()
            out += _residual(body, bits)
        else:
            out += body
        prev = (bits, pose, blend)
    return bytes(out)


def decode_bundle(buf: bytes) -> list[bytes]:
    """'Q' message -> the motion packets it carries, byte for byte as sent.
    Raises ValueError on anything malformed."""
    buf = bytes(buf)
    if len(buf) < BUNDLE_HEADER_SIZE or buf[:1] != BUNDLE_MAGIC:
        raise ValueError("not a SemFace motion bundle")
    _, vm, count, seq0, t0 = _BUNDLE_HDR.unpack_from(buf, 0)
    version, mode = vm >> 4, vm & 0x0F
    if version != BUNDLE_VERSION or mode not in (MODE_PLAIN, MODE_DELTA):
        raise ValueError(f"unsupported bundle version {version} / mode {mode}")
    if count == 0:
        raise ValueError("empty bundle")
    o = BUNDLE_HEADER_SIZE
    packets: list[bytes] = []
    prev: Optional[tuple[int, list[int], list[int]]] = None
    t_ms = t0
    for k in range(count):
        if k > 0:
            dt, o = _read_varint(buf, o)
            t_ms = (t_ms + dt) & _MASK32
        if o + 2 > len(buf):
            raise ValueError("bundle truncated in an entry header")
        fbyte, n_res = buf[o], buf[o + 1]
        o += 2
        head = _PKT_HDR.pack(PACKET_MAGIC, _PKT_VERSION, (seq0 + k) & 0xFFFF, t_ms, fbyte, n_res)
        if fbyte & FLAG_NO_FACE:
            packets.append(head)
            prev = None
            continue
        bits = _bits_of(fbyte)
        n_body = packet_size(bits, n_res) - HEADER_SIZE
        if mode == MODE_DELTA and prev is not None and prev[0] == bits:
            r = _BitReader(buf, o)
            pose = [b + _unzigzag(r.eg(POSE_EG_ORDER)) for b in prev[1]]
            blend = [b + _unzigzag(r.eg(BLEND_EG_ORDER)) for b in prev[2]]
            o = r.end()
            if any(not -32768 <= v <= 32767 for v in pose):
                raise ValueError("pose out of range after delta decoding")
            top = (1 << bits) - 1
            if any(not 0 <= v <= top for v in blend):
                raise ValueError("blend out of range after delta decoding")
            n_res_bytes = 2 * n_res
            if o + n_res_bytes > len(buf):
                raise ValueError("bundle truncated in a residual")
            body = (np.asarray(pose, "<i2").tobytes()
                    + _pack_bits(np.asarray(blend, np.uint16), bits)
                    + buf[o:o + n_res_bytes])
            o += n_res_bytes
        else:
            if o + n_body > len(buf):
                raise ValueError("bundle truncated in a packet body")
            body = buf[o:o + n_body]
            o += n_body
            pose, blend = _body_ints(body, bits)
        packets.append(head + body)
        prev = (bits, pose, blend)
    if o != len(buf):
        raise ValueError(f"{len(buf) - o} stray bytes after the bundle")
    return packets

# ── bundle 'R': static arithmetic coding ─────────────────────────────────────

_HDR_KEEP = ~(FLAG_NO_FACE | FLAG_KEYFRAME) & 0xFF


# layout 3 (see the module doc)

def _pose_units(v: int, div: int) -> int:
    """v / div rounded half up, so that the result times div stays inside int16."""
    if div == 1:
        return v
    u = (2 * v + div) // (2 * div)
    while u * div > 32767:
        u -= 1
    while u * div < -32768:
        u += 1
    return u


def _ms_forward(blend: list[int], pairs) -> list[int]:
    q = list(blend)
    for a, b in pairs:
        side = q[a] - q[b]
        q[a], q[b] = q[b] + (side >> 1), side          # >> 1 is floor(side / 2), also for side < 0
    return q


def _ms_inverse(q: list[int], pairs) -> list[int]:
    x = list(q)
    for a, b in pairs:
        right = x[a] - (x[b] >> 1)
        x[a], x[b] = x[b] + right, right
    return x


def _put_blend3(enc, T, q: list[int], pq: Optional[list[int]], p2q: Optional[list[int]]) -> None:
    put, K = sc.put_int, sc.K_BLEND
    if pq is None:                                       # intra: by the partner's value
        for c in T.order:
            j = T.partner[c]
            put(enc, T.ib[c][sc.xi_bin(q[j]) if j >= 0 else 0], q[c], K)
        return
    d = [a - b for a, b in zip(q, pq)]
    for c in T.order:
        j = T.partner[c]
        td = 0 if p2q is None else 1 + sc.xd_bin(pq[c] - p2q[c])
        put(enc, T.db[c][sc.blend_ctx(abs(pq[c]))][sc.xd_bin(d[j]) if j >= 0 else 0][td], d[c], K)


def _get_blend3(dec, T, pq: Optional[list[int]], p2q: Optional[list[int]]) -> list[int]:
    get, K = sc.get_int, sc.K_BLEND
    if pq is None:
        q = [0] * N_BLEND
        for c in T.order:
            j = T.partner[c]
            q[c] = get(dec, T.ib[c][sc.xi_bin(q[j]) if j >= 0 else 0], K)
        return q
    d = [0] * N_BLEND
    for c in T.order:
        j = T.partner[c]
        td = 0 if p2q is None else 1 + sc.xd_bin(pq[c] - p2q[c])
        d[c] = get(dec, T.db[c][sc.blend_ctx(abs(pq[c]))][sc.xd_bin(d[j]) if j >= 0 else 0][td], K)
    return [a + b for a, b in zip(pq, d)]


def r_received(packets: Sequence[bytes], tables: Optional[sc.MotionTables] = None) -> list[bytes]:
    """The packets a receiver gets from an 'R' bundle of `packets` coded with `tables`: the same bytes, with the
    pose rounded to the tables' steps (layout 3; earlier layouts change nothing)."""
    T = tables or sc.load_tables()
    if T.pose_div == [1] * N_POSE:
        return [bytes(p) for p in packets]
    out = []
    for p in packets:
        _seq, _t, fbyte, _n, body = _split_packet(p)
        if fbyte & FLAG_NO_FACE:
            out.append(bytes(p))
            continue
        pose = np.frombuffer(body, "<i2", N_POSE, 0).astype(np.int64).tolist()
        pose = [_pose_units(v, d) * d for v, d in zip(pose, T.pose_div)]
        out.append(bytes(p[:HEADER_SIZE]) + np.asarray(pose, "<i2").tobytes() + bytes(p[HEADER_SIZE + 2 * N_POSE:]))
    return out


def _r_entries(enc, parts, T) -> None:
    """Code the entries of one bundle with tables T (encoder or counter)."""
    put, ctx = sc.put_int, sc.blend_ctx
    KP, KB, KT = sc.K_POSE, sc.K_BLEND, sc.K_TIME
    prev = prev2 = None                     # (bits, pose, blend) of the face entries before
    pred_hdr = (0, 0)
    prev_t = parts[0][1]
    prev_dt = None
    for k, (_seq, t_ms, fbyte, n_res, body) in enumerate(parts):
        if k > 0:
            dt = _diff32(t_ms, prev_t)
            if prev_dt is None:
                put(enc, T.dt[0], dt, KT)
            else:
                put(enc, T.dt[1], dt - prev_dt, KT)
            prev_dt = dt
        prev_t = t_ms
        if (fbyte, n_res) == pred_hdr:
            enc.bit(0, T.hdr, 0 if k == 0 else 1)
        else:
            enc.bit(1, T.hdr, 0 if k == 0 else 1)
            enc.raw(fbyte, 8)
            enc.raw(n_res, 8)
        pred_hdr = (fbyte & _HDR_KEEP, n_res)
        if fbyte & FLAG_NO_FACE:
            prev = prev2 = None
            continue
        bits = _bits_of(fbyte)
        pose, blend = _body_ints(body, bits)
        layout3 = T.layout == 3
        if layout3:
            pose = [_pose_units(v, d) for v, d in zip(pose, T.pose_div)]
            blend = _ms_forward(blend, T.ms_pairs)
        if prev is None or prev[0] != bits:
            for c in range(N_POSE):
                put(enc, T.ip[c], pose[c], KP)
            if layout3:
                _put_blend3(enc, T, blend, None, None)
            else:
                for c in range(N_BLEND):
                    put(enc, T.ib[c], blend[c], KB)
            prev2 = None
        else:
            pp, pb = prev[1], prev[2]
            if prev2 is not None:
                p2 = prev2[1]
                for c in range(N_POSE):
                    put(enc, T.dp2[c], pose[c] - 2 * pp[c] + p2[c], KP)
            else:
                for c in range(N_POSE):
                    put(enc, T.dp1[c], pose[c] - pp[c], KP)
            if layout3:
                _put_blend3(enc, T, blend, pb, prev2[2] if prev2 is not None else None)
            else:
                db = T.db
                for c in range(N_BLEND):
                    put(enc, db[c][ctx(pb[c])], blend[c] - pb[c], KB)
            prev2 = prev
        for byte in _residual(body, bits):
            enc.raw(byte, 8)
        prev = (bits, pose, blend)


def encode_bundle_r(packets: Sequence[bytes], tables: Optional[sc.MotionTables] = None) -> bytes:
    """Consecutive motion packets -> one 'R' message (see the module doc).
    Same checks as encode_bundle."""
    if not 1 <= len(packets) <= MAX_BUNDLE:
        raise ValueError(f"a bundle holds 1..{MAX_BUNDLE} packets, got {len(packets)}")
    T = tables or sc.load_tables()
    parts = [_split_packet(p) for p in packets]
    seq0, t0 = parts[0][0], parts[0][1]
    for k, part in enumerate(parts):
        if part[0] != (seq0 + k) & 0xFFFF:
            raise ValueError(f"packet {k} has seq {part[0]}, expected {(seq0 + k) & 0xFFFF}")
    enc = sc.StaticEncoder()
    _r_entries(enc, parts, T)
    return _BUNDLE_HDR.pack(RBUNDLE_MAGIC, T.tag, len(parts), seq0, t0) + enc.finish()


def count_bundle_r(packets: Sequence[bytes], counts: sc.CountTables) -> None:
    """Add the table-slot statistics of one bundle to `counts` (for fitting
    the tables with exactly the encoder's code path)."""
    _r_entries(sc.CountingEncoder(), [_split_packet(p) for p in packets], counts)


def decode_bundle_r(buf: bytes, tables: Optional[sc.MotionTables] = None) -> list[bytes]:
    """'R' message -> the motion packets it carries, byte for byte as sent.
    Raises ValueError on a malformed header, unknown tables or values out of
    range. A cut or corrupted stream is not always detected (it may decode
    to other well-formed packets): datachannel messages arrive whole and
    DTLS authenticates them, so this does not happen on the wire."""
    buf = bytes(buf)
    if len(buf) < BUNDLE_HEADER_SIZE or buf[:1] != RBUNDLE_MAGIC:
        raise ValueError("not a SemFace 'R' motion bundle")
    _, tag, count, seq0, t0 = _BUNDLE_HDR.unpack_from(buf, 0)
    if tables is None:                              # any shipped tables, picked by the bundle's tag
        T = sc.tables_for_tag(tag)
        if T is None:
            raise ValueError(f"'R' bundle coded with unknown tables (tag {tag}, have {sorted(sc.known_tables())})")
    else:
        T = tables
        if tag != T.tag:
            raise ValueError(f"'R' bundle coded with other tables (tag {tag}, given {T.tag})")
    if count == 0:
        raise ValueError("empty bundle")
    get, ctx = sc.get_int, sc.blend_ctx
    KP, KB, KT = sc.K_POSE, sc.K_BLEND, sc.K_TIME
    dec = sc.StaticDecoder(buf[BUNDLE_HEADER_SIZE:])
    layout3 = T.layout == 3
    packets: list[bytes] = []
    prev = prev2 = None
    pred_hdr = (0, 0)
    t_ms, prev_dt = t0, None
    try:
        for k in range(count):
            if k > 0:
                if prev_dt is None:
                    dt = get(dec, T.dt[0], KT)
                else:
                    dt = prev_dt + get(dec, T.dt[1], KT)
                if not -0x80000000 <= dt <= 0x7FFFFFFF:
                    raise ValueError("dt out of range in 'R' bundle")
                t_ms = (t_ms + dt) & _MASK32
                prev_dt = dt
            if dec.bit(T.hdr, 0 if k == 0 else 1):
                fbyte, n_res = dec.raw(8), dec.raw(8)
            else:
                fbyte, n_res = pred_hdr
            pred_hdr = (fbyte & _HDR_KEEP, n_res)
            head = _PKT_HDR.pack(PACKET_MAGIC, _PKT_VERSION, (seq0 + k) & 0xFFFF, t_ms, fbyte, n_res)
            if fbyte & FLAG_NO_FACE:
                packets.append(head)
                prev = prev2 = None
                continue
            bits = _bits_of(fbyte)
            if prev is None or prev[0] != bits:
                pose = [get(dec, T.ip[c], KP) for c in range(N_POSE)]
                if layout3:
                    blend = _get_blend3(dec, T, None, None)
                else:
                    blend = [get(dec, T.ib[c], KB) for c in range(N_BLEND)]
                prev2 = None
            else:
                pp, pb = prev[1], prev[2]
                if prev2 is not None:
                    p2 = prev2[1]
                    pose = [2 * pp[c] - p2[c] + get(dec, T.dp2[c], KP) for c in range(N_POSE)]
                else:
                    pose = [pp[c] + get(dec, T.dp1[c], KP) for c in range(N_POSE)]
                if layout3:
                    blend = _get_blend3(dec, T, pb, prev2[2] if prev2 is not None else None)
                else:
                    db = T.db
                    blend = [pb[c] + get(dec, db[c][ctx(pb[c])], KB) for c in range(N_BLEND)]
                prev2 = prev
            coded = (bits, pose, blend)                 # what the next entry is predicted from
            if layout3:
                pose = [u * d for u, d in zip(pose, T.pose_div)]
                blend = _ms_inverse(blend, T.ms_pairs)
            if any(not -32768 <= v <= 32767 for v in pose):
                raise ValueError("pose out of range in 'R' bundle")
            top = (1 << bits) - 1
            if any(not 0 <= v <= top for v in blend):
                raise ValueError("blend out of range in 'R' bundle")
            res = bytes(dec.raw(8) for _ in range(2 * n_res))
            packets.append(head + np.asarray(pose, "<i2").tobytes()
                           + _pack_bits(np.asarray(blend, np.uint16), bits) + res)
            prev = coded
    except IndexError as exc:                      # cannot happen with valid tables
        raise ValueError(f"corrupt 'R' bundle ({exc})") from exc
    return packets


def is_bundle(buf: bytes) -> bool:
    return bytes(buf[:1]) in BUNDLE_MAGICS


def split_message(buf: bytes) -> list[bytes]:
    """One motion-channel message -> its motion packets. A single packet
    (what senders without bundling send) comes back as a one-item list, so
    receivers accept both. Raises ValueError for anything else."""
    head = bytes(buf[:1])
    if head == PACKET_MAGIC:
        return [bytes(buf)]
    if head == BUNDLE_MAGIC:
        return decode_bundle(buf)
    if head == RBUNDLE_MAGIC:
        return decode_bundle_r(buf)
    raise ValueError("not a motion packet or bundle")


class Bundler:
    """Collects the sender's packets into bundles of up to `n`.

    `add` returns a message to send, or None while a bundle is filling. A
    bundle goes out early, so a code never waits much longer than the bundle
    would take at full rate, when:
      * the next packet does not follow in seq (the run is broken);
      * adding the packet would make the bundle span more than `max_span_ms`
        of capture time (a slow source, e.g. a 10 fps camera);
      * the packet says the face is gone (nothing else is coming soon);
      * `poll` finds the oldest waiting packet older than `max_span_ms`.
    Format 'Q' (the default here): with n = 1 every packet is sent as it is,
    unwrapped, which is the format receivers without bundle support
    understand. Format 'R': every message is an 'R' bundle (also a lone
    packet, which 'R' halves), unless 'Q' would send fewer bytes (then it
    sends that); `delta` does not apply.
    """

    def __init__(self, n: int = 1, *, delta: bool = True, max_span_ms: int = 200,
                 fmt: str = "Q") -> None:
        if not 1 <= n <= MAX_BUNDLE:
            raise ValueError(f"bundle size must be 1..{MAX_BUNDLE}")
        if fmt not in FORMATS:
            raise ValueError(f"bundle format must be one of {FORMATS}")
        self.n = n
        self.fmt = fmt
        self.delta = delta
        self.max_span_ms = max_span_ms
        self._pending: list[bytes] = []
        self._t0 = 0
        self._next_seq = 0

    def __len__(self) -> int:
        return len(self._pending)

    def _pack(self) -> Optional[bytes]:
        if not self._pending:
            return None
        pkts, self._pending = self._pending, []
        return pack_packets(pkts, self.fmt, delta=self.delta)

    def add(self, packet: bytes) -> list[bytes]:
        """Queue one packet; returns the messages to send now (0, 1 or 2)."""
        seq, t_ms, fbyte, _, _ = _split_packet(packet)
        out: list[bytes] = []
        if self._pending and (seq != self._next_seq
                              or _diff32(t_ms, self._t0) > self.max_span_ms):
            out.append(self._pack())
        if not self._pending:
            self._t0 = t_ms
        self._pending.append(bytes(packet))
        self._next_seq = (seq + 1) & 0xFFFF
        if len(self._pending) >= self.n or fbyte & FLAG_NO_FACE:
            out.append(self._pack())
        return [m for m in out if m is not None]

    def poll(self, now_ms: int) -> Optional[bytes]:
        """Send what is waiting if its oldest packet is past the span limit
        (call when a tick produced no packet)."""
        if self._pending and _diff32(now_ms, self._t0) > self.max_span_ms:
            return self._pack()
        return None

    def flush(self) -> Optional[bytes]:
        return self._pack()


def _diff32(a: int, b: int) -> int:
    d = (int(a) - int(b)) & _MASK32
    return d - 0x100000000 if d >= 0x80000000 else d


def pack_packets(pkts: Sequence[bytes], fmt: str = "Q", *, delta: bool = True,
                 tables: Optional[sc.MotionTables] = None) -> bytes:
    """Consecutive packets -> the one message the Bundler sends for them.
    Format 'R' falls back to what 'Q' sends whenever that is not larger
    (codes far from what the tables were fitted on, a lone no-face packet),
    so 'R' never costs more than 'Q'."""
    if fmt == "R":
        msg = encode_bundle_r(pkts, tables)
        alt = pack_packets(pkts, "Q")
        return alt if len(alt) <= len(msg) else msg
    if len(pkts) == 1:
        return bytes(pkts[0])               # a lone packet needs no wrapper
    return encode_bundle(pkts, delta=delta)


def to_legacy(message: bytes) -> bytes:
    """An 'R' message re-coded as 'Q' (delta), for peers that predate 'R'.
    Other messages come back unchanged."""
    if bytes(message[:1]) != RBUNDLE_MAGIC:
        return message
    return pack_packets(decode_bundle_r(message), "Q")


def recode_r(message: bytes, tables: sc.MotionTables) -> bytes:
    """An 'R' message re-coded with other tables, for a peer that holds only those (it may come out as 'Q',
    as pack_packets decides). Messages already coded with `tables`, and non-'R' messages, come back unchanged."""
    if bytes(message[:1]) != RBUNDLE_MAGIC or message[1] == tables.tag:
        return message
    return pack_packets(decode_bundle_r(message), "R", tables=tables)


def bundle_sizes(packets: Iterable[bytes], n: int, *, delta: bool = True, fmt: str = "Q") -> list[int]:
    """Message sizes for a packet stream cut into bundles of n (format 'Q',
    n = 1: the packets themselves). For rate tables; assumes consecutive seqs."""
    pkts = list(packets)
    return [len(pack_packets(pkts[i:i + n], fmt, delta=delta)) for i in range(0, len(pkts), n)]


__all__ = [
    "BUNDLE_MAGIC", "RBUNDLE_MAGIC", "BUNDLE_MAGICS", "FORMATS", "BUNDLE_VERSION", "BUNDLE_HEADER_SIZE",
    "MODE_PLAIN", "MODE_DELTA", "MAX_BUNDLE",
    "encode_bundle", "decode_bundle", "encode_bundle_r", "decode_bundle_r", "count_bundle_r",
    "pack_packets", "to_legacy", "recode_r", "r_received", "split_message", "is_bundle", "Bundler", "bundle_sizes",
    "datachannel_dtls_bytes", "datachannel_wire_bytes", "SACK_DTLS_BYTES", "SACK_WIRE_BYTES",
]
