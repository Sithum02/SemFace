"""Motion bundles (semface/code/bundle.py): byte-exact round trips, the
delta coder, malformed input, the Bundler's flush rules and the wire model.

numpy only. Run with pytest, or directly:

    python tests/test_code_bundle.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.code import bundle as B  # noqa: E402
from semface.code import packet  # noqa: E402
from semface.code.semantic_code import FLAG_KEYFRAME, FLAG_NO_FACE, SemanticCode  # noqa: E402


def smooth_codes(n: int, t0: int = 1000, step: int = 40, seed: int = 0, n_res: int = 0) -> list[SemanticCode]:
    """A slowly moving face, like real webcam codes (small frame-to-frame deltas)."""
    rng = np.random.default_rng(seed)
    pose = np.cumsum(rng.normal(0, [0.3, 0.3, 0.2, 2e-4, 2e-4, 1e-3], (n, 6)), axis=0)
    blend = np.clip(0.2 + np.cumsum(rng.normal(0, 0.01, (n, 52)), axis=0), 0, 1)
    blend[:, 20:] = 0.0                                  # many channels sit still
    res = rng.normal(0, 1, (n, n_res))
    return [SemanticCode(t0 + i * step, pose[i], blend[i], res[i], flags=FLAG_KEYFRAME if i == 0 else 0)
            for i in range(n)]


def packets(codes, seq0: int = 0, bits: int = 8) -> list[bytes]:
    return [packet.encode(c, seq0 + i, blend_bits=bits) for i, c in enumerate(codes)]


@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 25])
def test_round_trip_is_byte_exact(n, delta):
    pkts = packets(smooth_codes(n))
    assert B.decode_bundle(B.encode_bundle(pkts, delta=delta)) == pkts


def test_delta_entries_are_much_smaller_than_plain():
    pkts = packets(smooth_codes(5))
    plain, delta = B.encode_bundle(pkts, delta=False), B.encode_bundle(pkts, delta=True)
    assert len(plain) == B.BUNDLE_HEADER_SIZE + 5 * (2 + 64) + 4      # 4 one-byte dt varints
    assert len(delta) < 0.6 * len(plain)
    assert len(delta) < sum(map(len, pkts)) * 0.6


def test_no_face_residual_and_bit_depth_mix():
    codes = smooth_codes(8, n_res=3)
    codes[2] = SemanticCode.empty(codes[2].t_ms)          # face lost mid-bundle
    codes[3] = SemanticCode.empty(codes[3].t_ms)
    pkts = packets(codes[:5]) + [packet.encode(c, 5 + i, blend_bits=6) for i, c in enumerate(codes[5:])]
    assert len(pkts[2]) == packet.HEADER_SIZE
    for delta in (False, True):
        back = B.decode_bundle(B.encode_bundle(pkts, delta=delta))
        assert back == pkts
        for a, b in zip(back, pkts):
            sa, ca = packet.decode(a)
            sb, cb = packet.decode(b)
            assert sa == sb and ca.t_ms == cb.t_ms and np.array_equal(ca.blend, cb.blend)


def test_large_jumps_and_extremes_survive_delta_coding():
    lo = SemanticCode(0, np.array([-327, -327, -327, -2, -2, -8]), np.zeros(52))
    hi = SemanticCode(40, np.array([327, 327, 327, 1.99, 1.99, 7.99]), np.ones(52))
    pkts = packets([lo, hi, lo, hi])
    assert B.decode_bundle(B.encode_bundle(pkts)) == pkts


def test_seq_and_t_ms_wrap_inside_a_bundle():
    codes = smooth_codes(4, t0=0xFFFFFFFF - 50)
    for c in codes:
        c.t_ms &= 0xFFFFFFFF
    pkts = packets(codes, seq0=0xFFFE)
    back = B.decode_bundle(B.encode_bundle(pkts))
    assert back == pkts
    assert [packet.decode(p)[0] for p in back] == [0xFFFE, 0xFFFF, 0, 1]


def test_seq_gap_is_rejected():
    pkts = packets(smooth_codes(3))
    with pytest.raises(ValueError):
        B.encode_bundle([pkts[0], pkts[2]])


def test_bad_packets_are_rejected():
    pkt = packets(smooth_codes(1))[0]
    with pytest.raises(ValueError):
        B.encode_bundle([])
    with pytest.raises(ValueError):
        B.encode_bundle([pkt[:-1]])                       # shorter than its header says
    with pytest.raises(ValueError):
        B.encode_bundle([pkt[:1] + bytes([2]) + pkt[2:]])  # another packet version
    with pytest.raises(ValueError):
        B.encode_bundle([b"M" + pkt[1:]])


def test_truncated_and_padded_bundles_raise_value_error():
    msg = B.encode_bundle(packets(smooth_codes(4)))
    for cut in range(len(msg)):
        with pytest.raises(ValueError):
            B.decode_bundle(msg[:cut])
    with pytest.raises(ValueError):
        B.decode_bundle(msg + b"\0")


def test_random_corruption_only_ever_raises_value_error():
    rng = np.random.default_rng(1)
    msg = bytearray(B.encode_bundle(packets(smooth_codes(5))))
    for _ in range(500):
        bad = bytearray(msg)
        for i in rng.integers(1, len(bad), 3):
            bad[i] = int(rng.integers(0, 256))
        try:
            out = B.decode_bundle(bytes(bad))
        except ValueError:
            continue
        for p in out:                                     # if it parses, the packets do too
            packet.decode(p)


def test_split_message_accepts_packets_and_bundles():
    pkts = packets(smooth_codes(3))
    assert B.split_message(pkts[0]) == [pkts[0]]
    assert B.split_message(B.encode_bundle(pkts)) == pkts
    with pytest.raises(ValueError):
        B.split_message(b"M" + bytes(29))
    with pytest.raises(ValueError):
        B.split_message(b"")


def test_bundler_of_one_sends_plain_packets():
    b = B.Bundler(1)
    pkts = packets(smooth_codes(3))
    assert [b.add(p) for p in pkts] == [[p] for p in pkts]


def test_bundler_fills_then_sends():
    b = B.Bundler(3)
    pkts = packets(smooth_codes(7))
    sent = [m for p in pkts for m in b.add(p)]
    assert len(sent) == 2 and len(b) == 1
    assert [p for m in sent for p in B.split_message(m)] == pkts[:6]
    assert b.flush() == pkts[6]                           # a lone packet goes unwrapped
    assert b.flush() is None


def test_bundler_flushes_on_seq_gap_and_no_face():
    b = B.Bundler(5)
    pkts = packets(smooth_codes(6))
    assert b.add(pkts[0]) == [] and b.add(pkts[1]) == []
    out = b.add(pkts[3])                                  # pkts[2] was never sent
    assert len(out) == 1 and B.split_message(out[0]) == pkts[:2]
    gone = packet.encode(SemanticCode.empty(1000 + 4 * 40), 4)
    out = b.add(gone)
    assert len(out) == 1 and B.split_message(out[0]) == [pkts[3], gone]


def test_bundler_caps_the_span_for_slow_sources():
    b = B.Bundler(5, max_span_ms=150)
    pkts = packets(smooth_codes(5, step=100))             # a 10 fps camera
    out = [m for p in pkts for m in b.add(p)]
    assert [len(B.split_message(m)) for m in out] == [2, 2]
    assert b.poll(1000 + 4 * 100 + 100) is None           # 100 ms old: still waits
    late = b.poll(1000 + 4 * 100 + 151)
    assert late == pkts[4]


def test_bundle_sizes_helper():
    pkts = packets(smooth_codes(7))
    assert B.bundle_sizes(pkts, 1) == [74] * 7
    sizes = B.bundle_sizes(pkts, 3, delta=False)
    assert sizes[-1] == 74 and sizes[0] == B.BUNDLE_HEADER_SIZE + 3 * 66 + 2


def test_wire_model_numbers():
    # 74 B message: SCTP 12 + DATA chunk (16 + 74 -> padded 92) + DTLS 37 = 141; + UDP/IPv4 28.
    assert B.datachannel_dtls_bytes(74) == 141
    assert B.datachannel_wire_bytes(74) == 169
    assert B.SACK_WIRE_BYTES == 93
    # Bundling 3 codes into one message costs one header set instead of three.
    three = 3 * B.datachannel_wire_bytes(74)
    one = B.datachannel_wire_bytes(len(B.encode_bundle(packets(smooth_codes(3)))))
    assert three - one > 2 * 93


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
