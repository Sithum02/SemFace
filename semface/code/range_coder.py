"""A small adaptive binary range coder (the LZMA design) in pure Python, plus
a CABAC-style binarisation of integer residuals.

Used by rate.py to measure the *real* size of a losslessly coded code stream.
It is slow-ish (about 1 us per binary decision) but fine for offline
measurements of a few thousand frames. Encoder and decoder are exact
mirrors, so tests can check the round trip.
"""
from __future__ import annotations

_TOP = 1 << 24
_MASK32 = 0xFFFFFFFF
PROB_BITS = 11
PROB_ONE = 1 << PROB_BITS            # probabilities are of a 0 bit, in 1/2048
PROB_INIT = PROB_ONE // 2
ADAPT_SHIFT = 4                      # faster than LZMA's 5: short sequences


class RangeEncoder:
    def __init__(self) -> None:
        self.low = 0
        self.range = _MASK32
        self.cache = 0
        self.cache_size = 1
        self.out = bytearray()

    def _shift_low(self) -> None:
        if self.low < 0xFF000000 or self.low > _MASK32:
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def encode_bit(self, probs: list[int], i: int, bit: int) -> None:
        """Code one bit with the adaptive probability probs[i]."""
        p = probs[i]
        bound = (self.range >> PROB_BITS) * p
        if bit:
            self.low += bound
            self.range -= bound
            probs[i] = p - (p >> ADAPT_SHIFT)
        else:
            self.range = bound
            probs[i] = p + ((PROB_ONE - p) >> ADAPT_SHIFT)
        while self.range < _TOP:
            self.range = (self.range << 8) & _MASK32
            self._shift_low()

    def encode_direct(self, value: int, nbits: int) -> None:
        """Code `nbits` raw bits (probability 1/2), MSB first."""
        for k in range(nbits - 1, -1, -1):
            self.range >>= 1
            if (value >> k) & 1:
                self.low += self.range
            while self.range < _TOP:
                self.range = (self.range << 8) & _MASK32
                self._shift_low()

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.range = _MASK32
        self.code = 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & _MASK32

    def _byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
        else:
            b = 0
        self.pos += 1
        return b

    def decode_bit(self, probs: list[int], i: int) -> int:
        p = probs[i]
        bound = (self.range >> PROB_BITS) * p
        if self.code < bound:
            self.range = bound
            probs[i] = p + ((PROB_ONE - p) >> ADAPT_SHIFT)
            bit = 0
        else:
            self.code -= bound
            self.range -= bound
            probs[i] = p - (p >> ADAPT_SHIFT)
            bit = 1
        while self.range < _TOP:
            self.range = (self.range << 8) & _MASK32
            self.code = ((self.code << 8) | self._byte()) & _MASK32
        return bit

    def decode_direct(self, nbits: int) -> int:
        v = 0
        for _ in range(nbits):
            self.range >>= 1
            if self.code >= self.range:
                self.code -= self.range
                bit = 1
            else:
                bit = 0
            v = (v << 1) | bit
            while self.range < _TOP:
                self.range = (self.range << 8) & _MASK32
                self.code = ((self.code << 8) | self._byte()) & _MASK32
        return v


# ── integer residual binarisation (CABAC-like) ───────────────────────────────
# Per value v: [v == 0 ?] then [sign] then |v|-1 as truncated unary with one
# adaptive context per position, escaping to Exp-Golomb (raw bits) past UNARY_MAX.

UNARY_MAX = 12
BINS = 2 + UNARY_MAX                 # zero flag, sign, unary positions


class IntContextSet:
    """Adaptive contexts for one integer channel, split by whether the
    previous value in that channel was zero."""

    def __init__(self) -> None:
        self.probs = [PROB_INIT] * (2 * BINS)
        self.prev_zero = 1

    def encode(self, enc: RangeEncoder, v: int) -> None:
        base = self.prev_zero * BINS
        p = self.probs
        if v == 0:
            enc.encode_bit(p, base, 0)
            self.prev_zero = 1
            return
        enc.encode_bit(p, base, 1)
        enc.encode_bit(p, base + 1, 1 if v < 0 else 0)
        m = abs(v) - 1
        for k in range(UNARY_MAX):
            bit = 1 if m > k else 0
            enc.encode_bit(p, base + 2 + k, bit)
            if not bit:
                break
        else:
            _encode_eg0(enc, m - UNARY_MAX)
        self.prev_zero = 0

    def decode(self, dec: RangeDecoder) -> int:
        base = self.prev_zero * BINS
        p = self.probs
        if not dec.decode_bit(p, base):
            self.prev_zero = 1
            return 0
        neg = dec.decode_bit(p, base + 1)
        m = 0
        for k in range(UNARY_MAX):
            if not dec.decode_bit(p, base + 2 + k):
                break
            m += 1
        if m == UNARY_MAX:
            m += _decode_eg0(dec)
        self.prev_zero = 0
        v = m + 1
        return -v if neg else v


def _encode_eg0(enc: RangeEncoder, n: int) -> None:
    """Exp-Golomb order 0 of n >= 0, in raw bits."""
    x = n + 1
    length = x.bit_length()
    enc.encode_direct(0, length - 1)
    enc.encode_direct(x, length)


def _decode_eg0(dec: RangeDecoder) -> int:
    zeros = 0
    while dec.decode_direct(1) == 0:
        zeros += 1
        if zeros > 40:
            raise ValueError("corrupt Exp-Golomb code")
    x = 1
    if zeros:
        x = (1 << zeros) | dec.decode_direct(zeros)
    return x - 1
