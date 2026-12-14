# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
Wire format for the SemFace app's peer-to-peer datachannels.

Two payload families, each self-describing by its first byte:

  'S' motion — one SemanticCode, packed by semface.code.packet (PACKET_MAGIC).
               This module does not parse it; codec.py does.
  'B' blob   — one chunk of the reference-frame set (several JPEGs), on the
               reliable, ordered blob channel.

Voice: through the relay server as Opus (audio_relay.py) when it is to be
translated; without translation, as 'O' messages on the motion channel
(voice_p2p.py, since 15 Dec 2026). Either way it is stamped with the same
`t_ms` capture clock as the motion packets. All integers are little-endian.

Reference set ("enrollment") framing, version 2:

    magic 'B' | version 2 | set_id u8 | index u8 | count u8 | chunk u16 | total u16 | bytes

A set is `count` images (index 0..count-1); each image is split into `total`
chunks. A chunk with a new set_id starts a new set and drops any half-received
older one, so a mid-call change can never mix two sets.
"""

import struct
from typing import Iterator, Optional

MAGIC_BLOB = ord("B")
BLOB_VERSION = 2                       # v1 was fomm_conference's single portrait

_BLOB_HEADER = struct.Struct("<BBBBBHH")   # magic, version, set_id, index, count, chunk, total
BLOB_HEADER_SIZE = _BLOB_HEADER.size       # 9
BLOB_CHUNK_BYTES = 8 * 1024
MAX_REFERENCE_FRAMES = 8


def pack_reference_set(set_id: int, images: list[bytes],
                       chunk_bytes: int = BLOB_CHUNK_BYTES) -> Iterator[bytes]:
    """Yield every chunk frame for one reference set, image by image."""
    count = len(images)
    if not 1 <= count <= MAX_REFERENCE_FRAMES:
        raise ValueError(f"a reference set needs 1..{MAX_REFERENCE_FRAMES} images, got {count}")
    for index, payload in enumerate(images):
        total = max(1, (len(payload) + chunk_bytes - 1) // chunk_bytes)
        if total > 0xFFFF:
            raise ValueError("reference image too large")
        for chunk in range(total):
            piece = payload[chunk * chunk_bytes:(chunk + 1) * chunk_bytes]
            yield _BLOB_HEADER.pack(MAGIC_BLOB, BLOB_VERSION, set_id & 0xFF,
                                    index, count, chunk, total) + piece


class ReferenceSetAssembler:
    """Collects blob chunks; `feed` returns the list of images (in index order)
    once every chunk of every image in the current set has arrived."""

    def __init__(self):
        self._reset(None, 0)

    def _reset(self, set_id: Optional[int], count: int):
        self._id = set_id
        self._count = count
        self._parts: dict[int, dict[int, bytes]] = {}   # index -> chunk -> bytes
        self._totals: dict[int, int] = {}               # index -> chunk count

    def feed(self, data: bytes) -> Optional[list[bytes]]:
        if len(data) < BLOB_HEADER_SIZE:
            raise ValueError("blob chunk too short")
        magic, version, set_id, index, count, chunk, total = _BLOB_HEADER.unpack_from(data, 0)
        if magic != MAGIC_BLOB or version != BLOB_VERSION:
            raise ValueError("not a reference-set chunk")
        if not (1 <= count <= MAX_REFERENCE_FRAMES and index < count
                and total >= 1 and chunk < total):
            raise ValueError("malformed reference-set chunk")
        if set_id != self._id or count != self._count:
            self._reset(set_id, count)          # a newer set replaces a half-received one
        if self._totals.get(index, total) != total:
            self._parts.pop(index, None)        # inconsistent: restart this image
        self._totals[index] = total
        self._parts.setdefault(index, {})[chunk] = data[BLOB_HEADER_SIZE:]
        if not self._complete():
            return None
        images = [b"".join(self._parts[i][c] for c in range(self._totals[i]))
                  for i in range(self._count)]
        self._reset(None, 0)
        return images

    def _complete(self) -> bool:
        return (len(self._totals) == self._count
                and all(len(self._parts.get(i, ())) == self._totals[i]
                        for i in range(self._count)))

    @property
    def pending(self) -> tuple[int, int]:
        """(images complete, images in the set) for a progress readout."""
        done = sum(1 for i, t in self._totals.items() if len(self._parts.get(i, ())) == t)
        return done, self._count


def peek_magic(data: bytes) -> int:
    return data[0] if data else 0


def diff_t_ms(a: int, b: int) -> int:
    """a - b for two t_ms clocks that wrap at 2**32, assuming the true gap is
    under ~24 days (2**31 ms) so the wrap direction is unambiguous."""
    d = (int(a) - int(b)) & 0xFFFFFFFF
    return d - 0x100000000 if d >= 0x80000000 else d
