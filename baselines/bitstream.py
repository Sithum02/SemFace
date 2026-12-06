"""Count the bytes a decoder actually needs, independent of the file framing.

The elementary-stream files written by ffmpeg carry framing that a real-time
transport (RTP) does not send: Annex-B start codes (H.264/HEVC/VVC), AV1
temporal-delimiter OBUs and OBU size fields. They also carry optional
informational data (x264 writes ~0.6 kB of settings text in an SEI). At 2-10 kbps
over 10 s these few hundred bytes matter, so we report two sizes:

  bytes_file    : size of the elementary-stream file as written;
  bytes_payload : sum of the NAL units / OBUs (header + payload, emulation-prevention
                  bytes included) that the decoder needs, *excluding* start codes,
                  OBU size fields, access-unit delimiters, temporal delimiters, SEI /
                  metadata and filler / padding. This approximates the RTP payload.

`kbps` in every CSV is computed from bytes_payload; `kbps_file` from bytes_file.
SemFace's own stream must be counted the same way (all bytes the receiver needs,
reference/key frame included, no transport headers).
"""
from __future__ import annotations

from pathlib import Path

# NAL unit types that are not needed for decoding (dropped from the payload count)
_H264_DROP = {6, 9, 12}            # SEI, AUD, filler
_HEVC_DROP = {35, 38, 39, 40}      # AUD, filler, prefix SEI, suffix SEI
_VVC_DROP = {20, 23, 24, 25}       # AUD, prefix SEI, suffix SEI, filler
# AV1 OBU types dropped: temporal delimiter, metadata, padding
_AV1_DROP = {2, 5, 15}


def _annexb_nals(data: bytes) -> list[bytes]:
    """Split an Annex-B byte stream into NAL units (start codes removed)."""
    starts = []
    i, n = 0, len(data)
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    nals = []
    for k, s in enumerate(starts):
        e = (starts[k + 1] - 3) if k + 1 < len(starts) else n
        # trailing zero bytes belong to the next 4-byte start code / trailing_zero_8bits
        while e > s and data[e - 1] == 0:
            e -= 1
        if e > s:
            nals.append(data[s:e])
    return nals


def _nal_type(nal: bytes, syntax: str) -> int:
    if syntax == "h264":
        return nal[0] & 0x1F
    if syntax == "hevc":
        return (nal[0] >> 1) & 0x3F
    if syntax == "vvc":
        return (nal[1] >> 3) & 0x1F if len(nal) > 1 else -1
    raise ValueError(syntax)


def _leb128(data: bytes, pos: int) -> tuple[int, int]:
    value, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return value, pos


def _av1_obus(data: bytes) -> list[tuple[int, int]]:
    """Parse a low-overhead AV1 OBU stream (ffmpeg `-f obu`).
    Returns (obu_type, bytes without the size field) per OBU."""
    out = []
    pos, n = 0, len(data)
    while pos < n:
        hdr = data[pos]
        obu_type = (hdr >> 3) & 0x0F
        has_ext = (hdr >> 2) & 1
        has_size = (hdr >> 1) & 1
        hlen = 1 + has_ext
        p = pos + hlen
        if has_size:
            size, p = _leb128(data, p)
        else:                                   # last OBU fills the rest
            size = n - p
        out.append((obu_type, hlen + size))
        pos = p + size
    return out


def count_payload(path: str | Path, syntax: str) -> dict:
    """Return bytes_file, bytes_payload and a per-type breakdown for one bitstream.

    syntax: 'h264' | 'hevc' | 'vvc' | 'av1'.
    """
    data = Path(path).read_bytes()
    total, kept = len(data), 0
    by_type: dict[int, int] = {}
    if syntax == "av1":
        for t, size in _av1_obus(data):
            by_type[t] = by_type.get(t, 0) + size
            if t not in _AV1_DROP:
                kept += size
    else:
        drop = {"h264": _H264_DROP, "hevc": _HEVC_DROP, "vvc": _VVC_DROP}[syntax]
        for nal in _annexb_nals(data):
            t = _nal_type(nal, syntax)
            by_type[t] = by_type.get(t, 0) + len(nal)
            if t not in drop:
                kept += len(nal)
    return {"bytes_file": total, "bytes_payload": kept,
            "bytes_by_unit_type": {str(k): v for k, v in sorted(by_type.items())}}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Count decoder-relevant bytes in an elementary stream.")
    ap.add_argument("bitstream")
    ap.add_argument("syntax", choices=["h264", "hevc", "vvc", "av1"])
    a = ap.parse_args()
    print(json.dumps(count_payload(a.bitstream, a.syntax), indent=2))
