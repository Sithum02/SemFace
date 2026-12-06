"""Binary packets for the motion stream (one SemanticCode per packet) and for
the server's audio-driven mouth.

Motion packet 'S' (little-endian), 74 bytes with a face at the default 8 bits:

    offset size  field
    0      1     magic  b"S"
    1      1     version (1)
    2      2     seq        u16, wraps
    4      4     t_ms       u32, sender capture clock, wraps
    8      1     flags      low nibble  = SemanticCode.flags (bit 0 no face, bit 1 keyframe)
                            high nibble = blend bit depth (0 means 8)
    9      1     n_residual u8
    10     12    pose       6 x int16 fixed point (steps in POSE_STEPS)
    22     52    blend      52 x uint8 (or bit-packed at `blend_bits`), ARKit order
    74     2R    residual   R x float16

    No-face packets stop after the 10-byte header (decode gives zeros).

Mouth packet 'M' (30 bytes), same header layout as the relay's 'U' packets:

    magic b"M" | version u8 | seq u16 | t_ms u32 | 22 x uint8 (MOUTH_ARTICULATION order)

Quantisation steps and worst-case errors (half a step):
    yaw/pitch/roll  0.01 deg     -> 0.005 deg     (range +-327 deg)
    tx, ty          1/16384      -> 3.1e-5        (range +-2)
    s (log size)    1/4096       -> 1.2e-4        (range +-8)
    blend (8 bits)  1/255        -> 0.00196
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

from .channels import MOUTH_ARTICULATION
from .semantic_code import FLAG_NO_FACE, SemanticCode

PACKET_MAGIC = b"S"
MOUTH_MAGIC = b"M"
PACKET_VERSION = 1
MOUTH_VERSION = 1

# magic, version, seq u16, t_ms u32, flags u8, n_residual u8
_HDR = struct.Struct("<cBHIBB")
HEADER_SIZE = _HDR.size                          # 10
# magic, version, seq u16, t_ms u32
_MOUTH_HDR = struct.Struct("<cBHI")
MOUTH_HEADER_SIZE = _MOUTH_HDR.size              # 8

# Fixed-point steps for yaw, pitch, roll (deg), tx, ty, s.
POSE_STEPS = np.array([0.01, 0.01, 0.01, 1 / 16384, 1 / 16384, 1 / 4096], np.float64)
N_BLEND = 52
N_MOUTH = len(MOUTH_ARTICULATION)                # 22
DEFAULT_BLEND_BITS = 8


def packet_size(blend_bits: int = DEFAULT_BLEND_BITS, n_residual: int = 0, no_face: bool = False) -> int:
    """Size in bytes of one motion packet."""
    if no_face:
        return HEADER_SIZE
    return HEADER_SIZE + 12 + (N_BLEND * blend_bits + 7) // 8 + 2 * n_residual


MOTION_PACKET_BYTES = packet_size()              # 74
MOUTH_PACKET_BYTES = MOUTH_HEADER_SIZE + N_MOUTH  # 30


# ── quantisers (also used by rate.py so the rate numbers match the wire) ─────

def quantise_pose(pose: np.ndarray, steps: np.ndarray = POSE_STEPS) -> np.ndarray:
    """float pose (..., 6) -> int16 fixed point."""
    q = np.rint(np.asarray(pose, np.float64) / steps)
    return np.clip(q, -32768, 32767).astype(np.int16)


def dequantise_pose(q: np.ndarray, steps: np.ndarray = POSE_STEPS) -> np.ndarray:
    return (np.asarray(q, np.float64) * steps).astype(np.float32)


def quantise_blend(blend: np.ndarray, bits: int = DEFAULT_BLEND_BITS) -> np.ndarray:
    """float blend in [0, 1] -> integers 0 .. 2**bits - 1."""
    levels = (1 << bits) - 1
    q = np.rint(np.clip(np.asarray(blend, np.float64), 0.0, 1.0) * levels)
    return q.astype(np.uint16)


def dequantise_blend(q: np.ndarray, bits: int = DEFAULT_BLEND_BITS) -> np.ndarray:
    return (np.asarray(q, np.float64) / ((1 << bits) - 1)).astype(np.float32)


def _pack_bits(values: np.ndarray, bits: int) -> bytes:
    """Unsigned ints -> MSB-first bit stream, padded to whole bytes."""
    if bits == 8:
        return values.astype(np.uint8).tobytes()
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint16)
    b = ((values.astype(np.uint16)[:, None] >> shifts) & 1).astype(np.uint8).ravel()
    return np.packbits(b).tobytes()


def _unpack_bits(buf: bytes, offset: int, count: int, bits: int) -> np.ndarray:
    nbytes = (count * bits + 7) // 8
    raw = np.frombuffer(buf, np.uint8, nbytes, offset)
    if bits == 8:
        return raw.astype(np.uint16)
    b = np.unpackbits(raw)[: count * bits].reshape(count, bits).astype(np.uint16)
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint16)
    return (b * weights).sum(axis=1).astype(np.uint16)


# ── motion packet ────────────────────────────────────────────────────────────

def encode(code: SemanticCode, seq: int, *, blend_bits: int = DEFAULT_BLEND_BITS) -> bytes:
    """One SemanticCode -> packet bytes. `blend_bits` 1..15 (8 = one byte per channel)."""
    if not 1 <= blend_bits <= 15:
        raise ValueError("blend_bits must be 1..15")
    flags = int(code.flags) & 0x0F
    if flags != (int(code.flags) & 0xFF):
        raise ValueError("SemanticCode.flags bits 4-7 are reserved for the packet")
    bits_nibble = 0 if blend_bits == 8 else blend_bits
    residual = np.asarray(code.residual, np.float32).reshape(-1)
    if residual.size > 255:
        raise ValueError("at most 255 residual values")
    no_face = bool(flags & FLAG_NO_FACE)
    n_res = 0 if no_face else residual.size
    head = _HDR.pack(PACKET_MAGIC, PACKET_VERSION, seq & 0xFFFF, int(code.t_ms) & 0xFFFFFFFF,
                     flags | (bits_nibble << 4), n_res)
    if no_face:
        return head                                  # header only: nothing to draw
    pose = quantise_pose(code.pose).astype("<i2").tobytes()
    blend = _pack_bits(quantise_blend(code.blend, blend_bits), blend_bits)
    res = residual.astype("<f2").tobytes()
    return head + pose + blend + res


def decode(buf: bytes) -> tuple[int, SemanticCode]:
    """Packet bytes -> (seq, SemanticCode). Raises ValueError on a bad packet."""
    buf = bytes(buf)
    if len(buf) < HEADER_SIZE or buf[:1] != PACKET_MAGIC:
        raise ValueError("not a SemFace motion packet")
    _, version, seq, t_ms, fbyte, n_res = _HDR.unpack_from(buf, 0)
    if version != PACKET_VERSION:
        raise ValueError(f"unsupported motion packet version {version}")
    flags = fbyte & 0x0F
    bits = (fbyte >> 4) or 8
    if flags & FLAG_NO_FACE:
        return seq, SemanticCode(t_ms, np.zeros(6, np.float32), np.zeros(N_BLEND, np.float32), flags=flags)
    need = packet_size(bits, n_res)
    if len(buf) < need:
        raise ValueError(f"motion packet too short ({len(buf)} < {need} bytes)")
    o = HEADER_SIZE
    pose = dequantise_pose(np.frombuffer(buf, "<i2", 6, o))
    o += 12
    blend = dequantise_blend(_unpack_bits(buf, o, N_BLEND, bits), bits)
    o += (N_BLEND * bits + 7) // 8
    residual = np.frombuffer(buf, "<f2", n_res, o).astype(np.float32)
    return seq, SemanticCode(t_ms, pose, blend, residual, flags)


# ── mouth packet (server -> receiver, audio-driven articulation) ─────────────

class MouthPacket(NamedTuple):
    seq: int
    t_ms: int
    articulation: np.ndarray                      # float32[22], MOUTH_ARTICULATION order


def encode_mouth(t_ms: int, seq: int, articulation: np.ndarray) -> bytes:
    """22 MOUTH_ARTICULATION values in [0, 1] -> 30-byte 'M' packet.

    Note the argument order (t_ms, seq, ...); keywords are safest:
    encode_mouth(t_ms=..., seq=..., articulation=...)."""
    art = np.asarray(articulation, np.float32).reshape(-1)
    if art.size != N_MOUTH:
        raise ValueError(f"expected {N_MOUTH} articulation values, got {art.size}")
    q = quantise_blend(art, 8).astype(np.uint8)
    return _MOUTH_HDR.pack(MOUTH_MAGIC, MOUTH_VERSION, seq & 0xFFFF, int(t_ms) & 0xFFFFFFFF) + q.tobytes()


def decode_mouth(buf: bytes) -> MouthPacket:
    """'M' packet -> (seq, t_ms, articulation float32[22]); a NamedTuple."""
    buf = bytes(buf)
    if len(buf) < MOUTH_PACKET_BYTES or buf[:1] != MOUTH_MAGIC:
        raise ValueError("not a SemFace mouth packet")
    _, version, seq, t_ms = _MOUTH_HDR.unpack_from(buf, 0)
    if version != MOUTH_VERSION:
        raise ValueError(f"unsupported mouth packet version {version}")
    art = np.frombuffer(buf, np.uint8, N_MOUTH, MOUTH_HEADER_SIZE).astype(np.float32) / 255.0
    return MouthPacket(seq, t_ms, art)


def peek_kind(buf: bytes) -> str | None:
    """'S' (motion), 'M' (mouth) or None, from the first byte."""
    if not buf:
        return None
    m = bytes(buf[:1])
    return {PACKET_MAGIC: "S", MOUTH_MAGIC: "M"}.get(m)


__all__ = [
    "PACKET_MAGIC", "MOUTH_MAGIC", "PACKET_VERSION", "MOUTH_VERSION", "HEADER_SIZE",
    "POSE_STEPS", "MOTION_PACKET_BYTES", "MOUTH_PACKET_BYTES", "MouthPacket",
    "encode", "decode", "encode_mouth", "decode_mouth", "packet_size", "peek_kind",
    "quantise_pose", "dequantise_pose", "quantise_blend", "dequantise_blend",
]
