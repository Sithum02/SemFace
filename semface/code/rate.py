"""Bitrate of a SemanticCode sequence, measured three ways.

All numbers use the *same quantiser as the wire packet* (packet.py), so they
describe the same information at the same precision. They are application
payload rates: transport overhead (UDP/IP 28 B, plus DTLS+SCTP for WebRTC data
channels, roughly 60-90 B per packet in total) is NOT included. At 25
packets/s that overhead alone is about 12-18 kbps, so a real low-rate link
must bundle several frames per packet or ride on the audio packets.

1. raw_kbps        - the fixed-size packets of packet.py as they are sent now
                     (mean packet bytes x 8 x fps). No prediction, no entropy coding.
2. entropy_kbps    - an *estimate*: for every channel, the empirical entropy
                     (bits/sample) of the quantised temporal deltas
                     d[t] = q[t] - q[t-1] (first-order prediction), summed over
                     the 58 channels, plus the entropy of the face/no-face flag.
                     It is what an ideal static entropy coder would reach if it
                     knew each channel's delta histogram in advance, treating
                     channels and frames as independent. It ignores the cost of
                     sending the model and is optimistic for short clips.
                     The same with no prediction (q[t] itself) is reported as
                     entropy_kbps_no_prediction.
3. arithmetic_kbps - a *real* lossless bitstream: the same deltas coded with an
                     adaptive binary range coder (CABAC-like contexts per
                     channel; range_coder.py). The decoder is run and checked,
                     so this is an achievable number. Adaptive state runs over
                     the whole clip, so it assumes in-order, lossless delivery
                     (or periodic resets at keyframes).
   zlib_kbps / lzma_kbps - crude bounds: generic compressors run over the delta
                     symbols of the whole clip (channel-major int16).
"""
from __future__ import annotations

import lzma
import zlib

import numpy as np

from . import packet
from .channels import ARKIT_52, POSE_FIELDS
from .range_coder import IntContextSet, RangeDecoder, RangeEncoder
from .sequence import CodesLike, as_arrays

CHANNEL_NAMES: tuple[str, ...] = tuple(POSE_FIELDS) + tuple(ARKIT_52)   # 58


def quantised_symbols(codes: CodesLike, blend_bits: int = packet.DEFAULT_BLEND_BITS,
                      pose_steps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(q, face): q is (T, 58) int64 = 6 pose + 52 blend integers, exactly as
    the packet quantises them; face is (T,) bool."""
    a = as_arrays(codes)
    steps = packet.POSE_STEPS if pose_steps is None else np.asarray(pose_steps, np.float64)
    qp = packet.quantise_pose(a.pose, steps).astype(np.int64)
    qb = packet.quantise_blend(a.blend, blend_bits).astype(np.int64)
    return np.concatenate([qp, qb], axis=1), a.face


def _deltas(q: np.ndarray, face: np.ndarray) -> np.ndarray:
    """First-order prediction over face frames only: each face frame is
    predicted from the previous face frame (the first one from zero).
    No-face frames carry no channel data."""
    qf = q[face]
    if len(qf) == 0:
        return qf
    return np.diff(qf, axis=0, prepend=np.zeros((1, qf.shape[1]), qf.dtype))


def _entropy_bits(x: np.ndarray) -> float:
    """Empirical entropy in bits/sample of a 1-D integer array."""
    if x.size == 0:
        return 0.0
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _duration_s(n_frames: int, fps: float) -> float:
    return max(n_frames, 1) / fps


def raw_rate(codes: CodesLike, fps: float, blend_bits: int = packet.DEFAULT_BLEND_BITS) -> dict:
    """Fixed-size packets as sent today (packet.encode)."""
    a = as_arrays(codes)
    sizes = np.array([packet.packet_size(blend_bits, 0, no_face=not f) for f in a.face], np.float64)
    mean = float(sizes.mean()) if sizes.size else 0.0
    return {"bytes_per_packet": mean, "bytes_with_face": float(packet.packet_size(blend_bits)),
            "kbps": mean * 8 * fps / 1000.0}


def entropy_rate(codes: CodesLike, fps: float, blend_bits: int = packet.DEFAULT_BLEND_BITS,
                 pose_steps: np.ndarray | None = None) -> dict:
    """Per-channel empirical entropy of the temporal deltas (see module doc)."""
    q, face = quantised_symbols(codes, blend_bits, pose_steps)
    T = len(face)
    d = _deltas(q, face)
    per_ch = np.array([_entropy_bits(d[:, c]) for c in range(q.shape[1])])
    per_ch_raw = np.array([_entropy_bits(q[face][:, c]) for c in range(q.shape[1])])
    flag_bits = _entropy_bits(face.astype(np.int8)) * T
    n_face = int(face.sum())
    total = n_face * per_ch.sum() + flag_bits
    total_raw = n_face * per_ch_raw.sum() + flag_bits
    dur = _duration_s(T, fps)
    return {
        "bits_per_face_frame": float(per_ch.sum()),
        "bits_per_frame": total / max(T, 1),
        "kbps": total / dur / 1000.0,
        "kbps_no_prediction": total_raw / dur / 1000.0,
        "pose_bits_per_frame": float(per_ch[:6].sum()),
        "blend_bits_per_frame": float(per_ch[6:].sum()),
        "per_channel_bits": dict(zip(CHANNEL_NAMES, map(float, per_ch))),
    }


def arithmetic_code(codes: CodesLike, blend_bits: int = packet.DEFAULT_BLEND_BITS,
                    pose_steps: np.ndarray | None = None) -> bytes:
    """Lossless bitstream of the quantised deltas plus face flags."""
    q, face = quantised_symbols(codes, blend_bits, pose_steps)
    enc = RangeEncoder()
    flag_probs = [1024, 1024]
    ctx = [IntContextSet() for _ in range(q.shape[1])]
    prev = np.zeros(q.shape[1], np.int64)
    prev_face = 1
    for t in range(len(face)):
        f = int(face[t])
        enc.encode_bit(flag_probs, prev_face, f)
        prev_face = f
        if not f:
            continue
        d = (q[t] - prev).tolist()
        for c, v in enumerate(d):
            ctx[c].encode(enc, v)
        prev = q[t]
    return enc.finish()


def arithmetic_decode(data: bytes, n_frames: int, n_channels: int = 58) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of arithmetic_code: (q (T, 58) for face frames, zeros elsewhere; face)."""
    dec = RangeDecoder(data)
    flag_probs = [1024, 1024]
    ctx = [IntContextSet() for _ in range(n_channels)]
    q = np.zeros((n_frames, n_channels), np.int64)
    face = np.zeros(n_frames, bool)
    prev = [0] * n_channels
    prev_face = 1
    for t in range(n_frames):
        f = dec.decode_bit(flag_probs, prev_face)
        prev_face = f
        face[t] = bool(f)
        if not f:
            continue
        prev = [p + ctx[c].decode(dec) for c, p in enumerate(prev)]
        q[t] = prev
    return q, face


def arithmetic_rate(codes: CodesLike, fps: float, blend_bits: int = packet.DEFAULT_BLEND_BITS,
                    pose_steps: np.ndarray | None = None, verify: bool = True) -> dict:
    """Real adaptive-arithmetic-coded size (see module doc)."""
    data = arithmetic_code(codes, blend_bits, pose_steps)
    q, face = quantised_symbols(codes, blend_bits, pose_steps)
    T = len(face)
    if verify:
        q2, face2 = arithmetic_decode(data, T, q.shape[1])
        ok = bool(np.array_equal(face2, face) and np.array_equal(q2[face], q[face]))
        if not ok:
            raise AssertionError("range coder round trip failed")
    bits = 8 * len(data)
    return {"bytes": len(data), "bits_per_frame": bits / max(T, 1),
            "kbps": bits / _duration_s(T, fps) / 1000.0, "verified": verify}


def generic_rate(codes: CodesLike, fps: float, blend_bits: int = packet.DEFAULT_BLEND_BITS,
                 pose_steps: np.ndarray | None = None) -> dict:
    """zlib (raw deflate, level 9) and lzma (raw LZMA2, preset 9e) over the
    delta symbols, channel-major int16, plus the face flags as bytes."""
    q, face = quantised_symbols(codes, blend_bits, pose_steps)
    d = _deltas(q, face)
    blob = np.clip(d, -32768, 32767).astype("<i2").T.tobytes() + face.astype(np.uint8).tobytes()
    co = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    z = co.compress(blob) + co.flush()
    x = lzma.compress(blob, format=lzma.FORMAT_RAW,
                      filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    dur = _duration_s(len(face), fps)
    return {"zlib_bytes": len(z), "zlib_kbps": 8 * len(z) / dur / 1000.0,
            "lzma_bytes": len(x), "lzma_kbps": 8 * len(x) / dur / 1000.0}


def rate_report(codes: CodesLike, fps: float | None = None,
                blend_bits: int = packet.DEFAULT_BLEND_BITS,
                pose_steps: np.ndarray | None = None, arithmetic: bool = True) -> dict:
    """All rate numbers for one sequence (see module doc for meanings)."""
    a = as_arrays(codes, fps)
    fps = a.fps
    raw = raw_rate(a, fps, blend_bits)
    ent = entropy_rate(a, fps, blend_bits, pose_steps)
    gen = generic_rate(a, fps, blend_bits, pose_steps)
    rep = {
        "frames": len(a), "fps": fps, "blend_bits": blend_bits,
        "pose_steps": (packet.POSE_STEPS if pose_steps is None else np.asarray(pose_steps)).tolist(),
        "face_fraction": float(a.face.mean()) if len(a) else 0.0,
        "raw_bytes_per_packet": raw["bytes_per_packet"],
        "raw_kbps": raw["kbps"],
        "entropy_kbps": ent["kbps"],
        "entropy_kbps_no_prediction": ent["kbps_no_prediction"],
        "entropy_bits_per_face_frame": ent["bits_per_face_frame"],
        "entropy_pose_bits_per_frame": ent["pose_bits_per_frame"],
        "entropy_blend_bits_per_frame": ent["blend_bits_per_frame"],
        "zlib_kbps": gen["zlib_kbps"],
        "lzma_kbps": gen["lzma_kbps"],
        "per_channel_entropy_bits": ent["per_channel_bits"],
    }
    if arithmetic:
        ac = arithmetic_rate(a, fps, blend_bits, pose_steps)
        rep["arithmetic_kbps"] = ac["kbps"]
        rep["arithmetic_bytes"] = ac["bytes"]
    return rep


def format_report(rep: dict) -> str:
    lines = [
        f"frames {rep['frames']} at {rep['fps']:.2f} fps, face in {100 * rep['face_fraction']:.1f} %",
        f"  raw packets      {rep['raw_kbps']:7.2f} kbps  ({rep['raw_bytes_per_packet']:.1f} B/packet)",
        f"  entropy estimate {rep['entropy_kbps']:7.2f} kbps  ({rep['entropy_bits_per_face_frame']:.1f} bits/face frame:"
        f" pose {rep['entropy_pose_bits_per_frame']:.1f}, blend {rep['entropy_blend_bits_per_frame']:.1f};"
        f" no prediction {rep['entropy_kbps_no_prediction']:.2f} kbps)",
    ]
    if "arithmetic_kbps" in rep:
        lines.append(f"  arithmetic coded {rep['arithmetic_kbps']:7.2f} kbps  ({rep['arithmetic_bytes']} B total, lossless, verified)")
    lines.append(f"  zlib / lzma      {rep['zlib_kbps']:7.2f} / {rep['lzma_kbps']:.2f} kbps")
    return "\n".join(lines)


__all__ = ["rate_report", "format_report", "raw_rate", "entropy_rate", "arithmetic_rate",
           "generic_rate", "arithmetic_code", "arithmetic_decode", "quantised_symbols", "CHANNEL_NAMES"]
