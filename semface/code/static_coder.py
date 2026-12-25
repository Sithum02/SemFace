"""Static-model binary arithmetic coding for the 'R' motion bundles (bundle.py).

The motion channel is unreliable and unordered, so every bundle must decode
on its own: no probability may adapt from one message to the next. This
module therefore codes with FROZEN tables, fitted once offline
(tools/fit_motion_tables.py) and shipped with the code in
semface/code/tables/. Sender and receiver must hold the same tables; every
'R' bundle carries an 8-bit tag of them (MotionTables.tag) and receivers
drop bundles with a tag they do not know.

Coder. The LZMA-style binary range coder of range_coder.py, with each bit
coded at a fixed probability (12 bits) from the table instead of an adaptive
one. Two byte savers, both exact:
  * the coder's first output byte is always 0 (the code value is < 1), so it
    is not sent and the decoder puts it back;
  * the stream ends at the value with the most trailing zero bits inside the
    final interval, and trailing zero bytes are dropped (the decoder reads
    zeros past the end). Termination costs about one byte, not five.
    A run of very likely bits at the end (all blendshapes still) also codes
    as zero bytes, so a decoder may legitimately read many bytes past the
    end; there is no over-read limit. Decoding work is bounded anyway (at
    most 255 entries, K unary bins and a 40-bit escape prefix per value).
    The stream has no checksum: DTLS authenticates every datachannel
    message, and the table tag catches mismatched tables.

Integers. A signed integer v is binarised as
    [v != 0]  [v < 0]  bucket of |v| in unary (K bins)  mantissa bits (raw)
with buckets 1, 2, 3, 4, 5-6, 7-8, 9-12, 13-16, 17-24, ... (two per octave).
Each table row holds the probabilities of those 2 + K bins, so a row is an
exact model of the bucket distribution. A |v| past the K modelled buckets is
an escape: all K unary bins are 1, then |v| - BUCKET_LO[K] in Exp-Golomb
order 0 (raw bits). Any int16-range value can therefore be coded, whatever
the tables say.

Probabilities are stored as one byte each, an index into a 256-entry table of
12-bit probabilities spaced evenly in the logit domain (`lut` in the file);
the table is shipped too, so no floating point is involved at load time.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from .range_coder import _MASK32, _TOP, RangeDecoder, RangeEncoder

P_BITS = 12
P_ONE = 1 << P_BITS                  # probabilities are of a 0 bit, in 1/4096
MAX_EG_ZEROS = 40                    # longest Exp-Golomb prefix a decoder accepts

TABLES_DIR = Path(__file__).resolve().parent / "tables"
# Every tables/motion_r*.npz ships, and a receiver decodes a bundle with whichever of them its tag names
# (known_tables). A sender codes with DEFAULT_TABLES when the peer holds them, else with tables both hold.
#   motion_r1.npz  tag 88:  1,313 webcam codes of one person (7 Dec); what every client before 10 Dec has
#   motion_r2.npz  tag 167: 1.08 M codes of the 342 public HDTF train clips (10 Dec); -9.4 % bits at N=3 on
#                           the 54 HDTF test clips, -6 % on 3 public clips of other people
#   motion_r3.npz  tag 8:   layout 3 (below), the same HDTF train clips (25 Dec, tools/fit_motion_tables.py --layout 3
#                           --pose-div 10,10,10,32,32,32; server ~/semface_data/hdtf/rtables3_run.sh). On the 54 test
#                           clips of 32 unseen people at N=3: 137.2 bits per code against 172.6 with motion_r2
#                           (-20.5 %); exact pose steps cost 159.2 (-7.8 %, the blend transform alone). Angles in
#                           0.1 deg, tx/ty/s in 32 steps (GAGAvatar ignores them; 0.6 px at 640 px for the 2D
#                           fallback): the pose comes back within 0.05 deg.
LEGACY_TABLES = TABLES_DIR / "motion_r1.npz"
DEFAULT_TABLES = TABLES_DIR / "motion_r3.npz"

# Group name -> number of modelled buckets K. Blend values are 8-bit (0..255),
# pose int16, dt in ms.
K_POSE = 30                          # |v| up to 32768 before the escape
K_BLEND = 16                         # |v| up to 256
K_TIME = 16
N_CTX = 5                            # blend-delta contexts: previous value 0, 1-7, 8-31, 32-127, 128+

# Layout 3 (idea A, 25 Dec; tools/decorrelation_coding.py measured it on HDTF). The coded values are
#   blend: after a mid/side transform of left/right pairs (FLAC's stereo trick, integer and exact:
#          m = R + floor((L - R) / 2), s = L - R), channel by channel in a fixed order; each table row is
#          picked also by one earlier "partner" channel's value (intra) or change this frame (delta), and,
#          for a change, by the channel's own previous change in the bundle. Exact.
#   pose:  in steps `pose_div` times today's (e.g. 0.1 deg instead of 0.01): the one lossy part, applied
#          by the coder, so a receiver gets the pose rounded to those steps.
N_XI = 4                             # partner's intra |value|: 0, 1-7, 8-31, 32+
N_XD = 5                             # partner's change this frame: < -2, -2..-1, 0, 1..2, 3+
N_TD = 1 + N_XD                      # own previous change in the bundle: none (first change), then as N_XD
LAYOUTS = (2, 3)


def _make_buckets(n: int = 40) -> tuple[list[int], list[int]]:
    lo, eb = [1, 2, 3, 4], [0, 0, 0, 0]
    k = 2
    while len(lo) < n:
        lo += [(1 << k) + 1, (1 << k) + 1 + (1 << (k - 1))]
        eb += [k - 1, k - 1]
        k += 1
    return lo, eb


BUCKET_LO, BUCKET_EB = _make_buckets()


def bucket_of(a: int) -> int:
    """Bucket index of a magnitude a >= 1."""
    if a <= 4:
        return a - 1
    k = (a - 1).bit_length() - 1
    return 4 + 2 * (k - 2) + (((a - 1) >> (k - 1)) & 1)


# ── coders ───────────────────────────────────────────────────────────────────

class StaticEncoder(RangeEncoder):
    """Range encoder with fixed probabilities. `bit(b, row, j)` codes bit b
    with P(0) = row[j] / 4096."""

    def bit(self, b: int, row, j: int) -> None:
        bound = (self.range >> P_BITS) * row[j]
        if b:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        while self.range < _TOP:
            self.range = (self.range << 8) & _MASK32
            self._shift_low()

    def raw(self, value: int, nbits: int) -> None:
        self.encode_direct(value, nbits)

    def finish(self) -> bytes:
        hi = self.low + self.range - 1                # last value inside the interval
        for k in range(40, -1, -1):                   # most trailing zero bits wins
            m = (1 << k) - 1
            v = (self.low + m) & ~m
            if v <= hi:
                break
        self.low = v
        for _ in range(5):
            self._shift_low()
        out = bytes(self.out)
        if out[:1] != b"\0":                          # the value is < 1: cannot happen
            raise AssertionError("range coder: first byte is not zero")
        return out[1:].rstrip(b"\0")


class StaticDecoder(RangeDecoder):
    def __init__(self, data: bytes) -> None:
        super().__init__(b"\0" + bytes(data))

    def bit(self, row, j: int) -> int:
        bound = (self.range >> P_BITS) * row[j]
        if self.code < bound:
            self.range = bound
            b = 0
        else:
            self.code -= bound
            self.range -= bound
            b = 1
        while self.range < _TOP:
            self.range = (self.range << 8) & _MASK32
            self.code = ((self.code << 8) | self._byte()) & _MASK32
        return b

    def raw(self, nbits: int) -> int:
        return self.decode_direct(nbits)


class CountingEncoder:
    """Same interface as StaticEncoder, but counts the bits each table slot
    sees (slots are [n0, n1] lists). Used to fit the tables with exactly the
    code path the encoder runs."""

    def bit(self, b: int, row, j: int) -> None:
        row[j][b] += 1

    def raw(self, value: int, nbits: int) -> None:
        pass


# ── integers ─────────────────────────────────────────────────────────────────

def put_int(enc, row, v: int, K: int) -> None:
    if v == 0:
        enc.bit(0, row, 0)
        return
    enc.bit(1, row, 0)
    if v < 0:
        enc.bit(1, row, 1)
        a = -v
    else:
        enc.bit(0, row, 1)
        a = v
    b = bucket_of(a)
    if b < K:
        for j in range(2, 2 + b):
            enc.bit(1, row, j)
        enc.bit(0, row, 2 + b)
        if BUCKET_EB[b]:
            enc.raw(a - BUCKET_LO[b], BUCKET_EB[b])
        return
    for j in range(2, 2 + K):
        enc.bit(1, row, j)
    x = a - BUCKET_LO[K] + 1                          # Exp-Golomb order 0, raw bits
    n = x.bit_length()
    enc.raw(0, n - 1)
    enc.raw(x, n)


def get_int(dec: StaticDecoder, row, K: int) -> int:
    if not dec.bit(row, 0):
        return 0
    neg = dec.bit(row, 1)
    b = 0
    while b < K and dec.bit(row, 2 + b):
        b += 1
    if b < K:
        eb = BUCKET_EB[b]
        a = BUCKET_LO[b] + (dec.raw(eb) if eb else 0)
    else:
        zeros = 0
        while dec.raw(1) == 0:
            zeros += 1
            if zeros > MAX_EG_ZEROS:
                raise ValueError("corrupt escape code in motion bundle")
        x = (1 << zeros) | (dec.raw(zeros) if zeros else 0)
        a = BUCKET_LO[K] + x - 1
    return -a if neg else a


# ── tables ───────────────────────────────────────────────────────────────────

# name -> shape without the bins axis, and K. Order matters for the tag.
GROUPS: dict[str, tuple[tuple[int, ...], int]] = {
    "ip": ((6,), K_POSE),              # intra pose (absolute)
    "ib": ((52,), K_BLEND),            # intra blend (absolute)
    "dp1": ((6,), K_POSE),             # pose minus previous
    "dp2": ((6,), K_POSE),             # pose minus linear prediction from the two previous
    "db": ((52, N_CTX), K_BLEND),      # blend minus previous, by context of the previous value
    "dt": ((2,), K_TIME),              # first dt in the bundle; change of dt
}
HDR_SLOTS = 2                          # entry header "as predicted" bit: entry 0, entries 1+


GROUPS3: dict[str, tuple[tuple[int, ...], int]] = {
    "ip": ((6,), K_POSE),
    "ib": ((52, N_XI), K_BLEND),                    # by the partner's intra bin
    "dp1": ((6,), K_POSE),
    "dp2": ((6,), K_POSE),
    "db": ((52, N_CTX, N_XD, N_TD), K_BLEND),       # by own previous value, partner's change, own last change
    "dt": ((2,), K_TIME),
}


def groups_for(layout: int) -> dict[str, tuple[tuple[int, ...], int]]:
    return GROUPS if layout == 2 else GROUPS3


def blend_ctx(prev: int) -> int:
    return 0 if prev == 0 else 1 if prev <= 7 else 2 if prev <= 31 else 3 if prev <= 127 else 4


def xi_bin(v: int) -> int:
    a = abs(v)
    return 0 if a == 0 else 1 if a < 8 else 2 if a < 32 else 3


def xd_bin(d: int) -> int:
    return 0 if d < -2 else 1 if d < 0 else 2 if d == 0 else 3 if d < 3 else 4


def _set_layout(obj, meta: Optional[dict]) -> None:
    """Layout attributes (layout, pose_div, ms_pairs, order, partner) from `meta`, checked."""
    meta = dict(meta or {})
    obj.layout = int(meta.get("layout", 2))
    if obj.layout not in LAYOUTS:
        raise ValueError(f"unknown motion table layout {obj.layout}")
    obj.pose_div = [int(v) for v in np.asarray(meta.get("pose_div", [1] * 6)).ravel()]
    obj.ms_pairs = [tuple(int(x) for x in row) for row in np.asarray(meta.get("ms_pairs", np.zeros((0, 2))), np.int64).reshape(-1, 2)]
    obj.order = [int(v) for v in np.asarray(meta.get("order", np.arange(52))).ravel()]
    obj.partner = [int(v) for v in np.asarray(meta.get("partner", [-1] * 52)).ravel()]
    if len(obj.pose_div) != 6 or min(obj.pose_div) < 1 or max(obj.pose_div) > 4096:
        raise ValueError("bad pose steps in motion tables")
    if sorted(obj.order) != list(range(52)) or len(obj.partner) != 52:
        raise ValueError("bad channel order in motion tables")
    pos = {c: i for i, c in enumerate(obj.order)}
    if any(j != -1 and not (0 <= j < 52 and pos[j] < pos[c]) for c, j in enumerate(obj.partner)):
        raise ValueError("a partner channel must be coded before its channel")
    flat = [c for pair in obj.ms_pairs for c in pair]
    if len(set(flat)) != len(flat) or any(not 0 <= c < 52 for c in flat):
        raise ValueError("bad mid/side pairs in motion tables")
    if obj.layout == 2 and (obj.pose_div != [1] * 6 or obj.ms_pairs or obj.order != list(range(52))
                            or any(j != -1 for j in obj.partner)):
        raise ValueError("layout 2 tables have no transform")


def layout_meta(obj) -> dict:
    return {"layout": obj.layout, "pose_div": list(obj.pose_div), "ms_pairs": [list(p) for p in obj.ms_pairs],
            "order": list(obj.order), "partner": list(obj.partner)}


def _nested(arr: np.ndarray):
    return arr.tolist()


class MotionTables:
    """Frozen probability tables. Attributes ip, ib, dp1, dp2, db, dt, hdr are
    nested lists (rows of 12-bit P(0)) for speed in the coder; layout, pose_div,
    ms_pairs, order and partner describe the transform (layout 2: none)."""

    def __init__(self, arrays: dict[str, np.ndarray], lut: np.ndarray, info: str = "",
                 meta: Optional[dict] = None) -> None:
        lut = np.asarray(lut, np.uint16)
        if lut.shape != (256,) or lut.min() < 1 or lut.max() >= P_ONE:
            raise ValueError("bad probability table")
        _set_layout(self, meta)
        self.arrays = {k: np.asarray(v, np.uint8) for k, v in arrays.items()}
        self.lut = lut
        self.info = info
        groups = groups_for(self.layout)
        for name, (shape, K) in groups.items():
            a = self.arrays[name]
            if a.shape != shape + (2 + K,):
                raise ValueError(f"table {name} has shape {a.shape}, expected {shape + (2 + K,)}")
            setattr(self, name, _nested(lut[a]))
        if self.arrays["hdr"].shape != (HDR_SLOTS,):
            raise ValueError("bad header table")
        self.hdr = lut[self.arrays["hdr"]].tolist()
        h = hashlib.sha256(lut.astype("<u2").tobytes())
        for name in list(groups) + ["hdr"]:
            h.update(name.encode() + self.arrays[name].tobytes())
        if self.layout != 2:                        # layout 2 keeps the tags it always had
            for name, v in self._meta_arrays().items():
                h.update(name.encode() + v.tobytes())
        self.tag = h.digest()[0]

    def _meta_arrays(self) -> dict[str, np.ndarray]:
        return {"layout": np.array(self.layout, "<i2"), "pose_div": np.asarray(self.pose_div, "<i2"),
                "ms_pairs": np.asarray(self.ms_pairs, "<i2").reshape(-1, 2), "order": np.asarray(self.order, "<i2"),
                "partner": np.asarray(self.partner, "<i2")}

    # file

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = self._meta_arrays() if self.layout != 2 else {}
        np.savez_compressed(path, lut=self.lut, info=np.array(self.info), **self.arrays, **meta)
        return path

    @classmethod
    def load(cls, path=DEFAULT_TABLES) -> "MotionTables":
        with np.load(path, allow_pickle=False) as z:
            meta = {k: z[k] for k in ("layout", "pose_div", "ms_pairs", "order", "partner") if k in z.files}
            layout = int(meta.get("layout", 2))
            arrays = {k: z[k] for k in list(groups_for(layout)) + ["hdr"]}
            info = str(z["info"]) if "info" in z.files else ""
            return cls(arrays, z["lut"], info, meta)

    # fitting

    @staticmethod
    def count_tables() -> "CountTables":
        return CountTables()


class CountTables:
    """Same layout as MotionTables, with [n0, n1] counters in every slot. `meta`: the layout and transform the
    counts are for (layout_meta of tables; default layout 2)."""

    def __init__(self, meta: Optional[dict] = None) -> None:
        _set_layout(self, meta)
        for name, (shape, K) in groups_for(self.layout).items():
            setattr(self, name, _zeros(shape, 2 + K))
        self.hdr = [[0, 0] for _ in range(HDR_SLOTS)]

    def add_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        """Add counts from another CountTables' arrays (as `arrays()` gives them), e.g. from worker processes."""
        for name in list(groups_for(self.layout)) + ["hdr"]:
            setattr(self, name, (self.array(name) + np.asarray(arrays[name], np.int64)).tolist())

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: self.array(name) for name in list(groups_for(self.layout)) + ["hdr"]}

    def array(self, name: str) -> np.ndarray:
        """(..., bins, 2) int64 counts."""
        return np.asarray(getattr(self, name), np.int64)


def _zeros(shape: tuple[int, ...], bins: int):
    if not shape:
        return [[0, 0] for _ in range(bins)]
    return [_zeros(shape[1:], bins) for _ in range(shape[0])]


def make_lut() -> np.ndarray:
    """256 12-bit P(0) values, evenly spaced in logit from 1/4096 to 4095/4096."""
    lo = np.log(1 / (P_ONE - 1))
    x = np.linspace(lo, -lo, 256)
    p = np.rint(P_ONE / (1 + np.exp(-x)))
    return np.clip(p, 1, P_ONE - 1).astype(np.uint16)


def quantise_probs(p0: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Float P(0) -> nearest lut index in the logit domain."""
    p0 = np.clip(np.asarray(p0, np.float64), 0.5 / P_ONE, 1 - 0.5 / P_ONE)
    lg = np.log(p0 / (1 - p0))
    ll = np.log(lut / (P_ONE - lut.astype(np.float64)))
    return np.abs(lg[..., None] - ll).argmin(axis=-1).astype(np.uint8)


def fit_tables(counts: CountTables, *, alpha: float = 0.5, beta: float = 30.0,
               beta_ctx: float = 10.0, info: str = "") -> MotionTables:
    """Counts -> tables. Every slot's P(0) is shrunk toward a pooled estimate,
    so channels with few samples borrow from their group:
      pooled (all rows of a group, per bin): (n0 + alpha) / (n + 2 alpha)
      row:            (n0 + beta p_pooled) / (n + beta)
      blend-delta row by context: toward the channel's row, with beta_ctx.
    Pose rows pool angles (yaw, pitch, roll) and position (tx, ty, s) apart."""
    lut = make_lut()

    def shrink(c: np.ndarray, prior: np.ndarray, b: float) -> np.ndarray:
        return (c[..., 0] + b * prior) / (c.sum(-1) + b)

    out: dict[str, np.ndarray] = {}
    layout = getattr(counts, "layout", 2)
    for name, (shape, K) in groups_for(layout).items():
        c = counts.array(name).astype(np.float64)              # shape + (bins, 2)
        if layout == 3 and name == "db":                       # all -> channel -> own value -> partner -> own change
            pc = c.sum(axis=(0, 1, 2, 3))
            pooled = (pc[:, 0] + alpha) / (pc.sum(-1) + 2 * alpha)
            ch = shrink(c.sum(axis=(1, 2, 3)), pooled, beta)
            own = shrink(c.sum(axis=(2, 3)), ch[:, None, :], beta_ctx)
            ox = shrink(c.sum(axis=3), own[:, :, None, :], beta_ctx)
            p = shrink(c, ox[:, :, :, None, :], beta_ctx)
        elif layout == 3 and name == "ib":                     # all -> channel -> partner bin
            pc = c.sum(axis=(0, 1))
            pooled = (pc[:, 0] + alpha) / (pc.sum(-1) + 2 * alpha)
            ch = shrink(c.sum(axis=1), pooled, beta)
            p = shrink(c, ch[:, None, :], beta_ctx)
        elif name == "db":
            pooled_c = c.sum(axis=(0, 1))
            pooled = (pooled_c[:, 0] + alpha) / (pooled_c.sum(-1) + 2 * alpha)
            ch = shrink(c.sum(axis=1), pooled, beta)            # (52, bins)
            p = shrink(c, ch[:, None, :], beta_ctx)
        elif name in ("ip", "dp1", "dp2"):
            p = np.empty(c.shape[:-1])
            for sl in (slice(0, 3), slice(3, 6)):
                pc = c[sl].sum(axis=0)
                pooled = (pc[:, 0] + alpha) / (pc.sum(-1) + 2 * alpha)
                p[sl] = shrink(c[sl], pooled, beta)
        else:
            pc = c.reshape(-1, *c.shape[-2:]).sum(axis=0)
            pooled = (pc[:, 0] + alpha) / (pc.sum(-1) + 2 * alpha)
            p = shrink(c, pooled, beta)
        out[name] = quantise_probs(p, lut)
    h = np.asarray(counts.hdr, np.float64)
    out["hdr"] = quantise_probs((h[:, 0] + alpha) / (h.sum(-1) + 2 * alpha), lut)
    return MotionTables(out, lut, info, layout_meta(counts) if layout != 2 else None)


@lru_cache(maxsize=4)
def load_tables(path: Optional[str] = None) -> MotionTables:
    """The default tables a sender codes with, or the tables in `path` (cached)."""
    return MotionTables.load(DEFAULT_TABLES if path is None else path)


@lru_cache(maxsize=1)
def known_tables() -> dict[int, MotionTables]:
    """Every shipped table set (TABLES_DIR/motion_r*.npz) by tag: what a receiver decodes. Two files with one tag
    would make a bundle ambiguous, so that is an error."""
    out: dict[int, MotionTables] = {}
    for path in sorted(TABLES_DIR.glob("motion_r*.npz")):
        T = MotionTables.load(path)
        if T.tag in out:
            raise ValueError(f"{path.name} has tag {T.tag}, like another shipped table file")
        out[T.tag] = T
    return out


def tables_for_tag(tag: int) -> Optional[MotionTables]:
    """The shipped tables with this tag, or None."""
    return known_tables().get(tag)


__all__ = ["StaticEncoder", "StaticDecoder", "CountingEncoder", "put_int", "get_int", "bucket_of",
           "BUCKET_LO", "BUCKET_EB", "MotionTables", "CountTables", "fit_tables", "load_tables",
           "make_lut", "quantise_probs", "blend_ctx", "GROUPS", "K_POSE", "K_BLEND", "K_TIME",
           "N_CTX", "GROUPS3", "groups_for", "xi_bin", "xd_bin", "layout_meta", "N_XI", "N_XD", "N_TD", "DEFAULT_TABLES", "LEGACY_TABLES", "TABLES_DIR", "known_tables", "tables_for_tag"]
