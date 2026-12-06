"""Motion ('S') and mouth ('M') packet round trips. Numpy only.

Run:  python -m tests.test_code_packet     (or pytest tests/test_code_packet.py)
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code import packet as P  # noqa: E402
from semface.code.channels import MOUTH_ARTICULATION_IDX  # noqa: E402
from semface.code.semantic_code import FLAG_KEYFRAME, FLAG_NO_FACE, SemanticCode  # noqa: E402

EPS = 1e-6


def random_code(rng, t_ms=1234, flags=0, n_res=0) -> SemanticCode:
    pose = np.concatenate([rng.uniform(-90, 90, 3), rng.uniform(-1, 1, 2), rng.uniform(-4, 0.5, 1)])
    return SemanticCode(t_ms, pose, rng.uniform(0, 1, 52), rng.normal(0, 1, n_res), flags)


def test_sizes():
    rng = np.random.default_rng(0)
    assert P.MOTION_PACKET_BYTES == 74 and P.HEADER_SIZE == 10
    assert len(P.encode(random_code(rng), 0)) == 74
    assert len(P.encode(SemanticCode.empty(5), 1)) == 10
    assert P.MOUTH_PACKET_BYTES == 30
    assert P.packet_size(7) == 68 and P.packet_size(6) == 61 and P.packet_size(8, 4) == 82


def test_round_trip_max_error():
    rng = np.random.default_rng(1)
    worst = np.zeros(7)
    for k in range(500):
        c = random_code(rng, t_ms=int(rng.integers(0, 2**32)), flags=FLAG_KEYFRAME if k % 7 == 0 else 0)
        seq, d = P.decode(P.encode(c, k))
        assert seq == k and d.t_ms == c.t_ms and d.flags == c.flags
        e = np.abs(d.pose - c.pose)
        worst[:6] = np.maximum(worst[:6], e)
        worst[6] = max(worst[6], float(np.abs(d.blend - c.blend).max()))
    assert worst[:3].max() <= 0.005 + 1e-4, worst            # 0.01 deg steps (float32 input)
    assert worst[3:5].max() <= 0.5 / 16384 + EPS, worst
    assert worst[5] <= 0.5 / 4096 + EPS, worst
    assert worst[6] <= 0.5 / 255 + EPS, worst
    print(f"    max errors: angles {worst[:3].max():.5f} deg, tx/ty {worst[3:5].max():.2e}, "
          f"s {worst[5]:.2e}, blend {worst[6]:.5f}")


def test_blend_bits_option():
    rng = np.random.default_rng(2)
    for bits in range(1, 16):
        c = random_code(rng)
        buf = P.encode(c, 3, blend_bits=bits)
        assert len(buf) == P.packet_size(bits)
        _, d = P.decode(buf)
        err = np.abs(d.blend - c.blend).max()
        assert err <= 0.5 / ((1 << bits) - 1) + EPS, (bits, err)
    for bad in (0, 16):
        try:
            P.encode(c, 0, blend_bits=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("bad blend_bits accepted")


def test_exact_grid_values_survive():
    blend = np.arange(52) / 255.0
    pose = np.array([12.34, -5.67, 0.01, 0.5, -0.25, -1.0])
    _, d = P.decode(P.encode(SemanticCode(0, pose, blend), 0))
    assert np.allclose(d.blend, blend, atol=1e-6) and np.allclose(d.pose, pose, atol=1e-5)


def test_wraps_and_clipping():
    rng = np.random.default_rng(3)
    c = random_code(rng, t_ms=2**32 + 5)
    c.t_ms = 2**32 + 5
    seq, d = P.decode(P.encode(c, 70000))
    assert seq == 70000 & 0xFFFF and d.t_ms == 5
    seq, _ = P.decode(P.encode(c, -1))
    assert seq == 0xFFFF
    c2 = SemanticCode(0, [400, -400, 0, 3, -3, 9], np.linspace(-1, 2, 52))
    _, d2 = P.decode(P.encode(c2, 0))
    assert np.isclose(d2.pose[0], 327.67, atol=1e-3) and np.isclose(d2.pose[1], -327.68, atol=1e-3)
    assert d2.blend.min() == 0.0 and d2.blend.max() == 1.0


def test_no_face_is_header_only():
    for flags in (FLAG_NO_FACE, FLAG_NO_FACE | FLAG_KEYFRAME):
        c = SemanticCode(777, np.ones(6), np.ones(52) * 0.5, flags=flags)
        buf = P.encode(c, 9)
        assert len(buf) == P.HEADER_SIZE
        seq, d = P.decode(buf)
        assert seq == 9 and d.t_ms == 777 and d.flags == flags and d.no_face
        assert not d.pose.any() and not d.blend.any()


def test_residual():
    rng = np.random.default_rng(4)
    c = random_code(rng, n_res=8)
    buf = P.encode(c, 1)
    assert len(buf) == 74 + 16
    _, d = P.decode(buf)
    assert np.allclose(d.residual, c.residual.astype(np.float16).astype(np.float32))


def test_bad_packets_raise():
    rng = np.random.default_rng(5)
    good = P.encode(random_code(rng), 0)
    bads = [b"", b"X" + good[1:], good[:40], good[:1] + bytes([99]) + good[2:],
            P.encode_mouth(0, 0, np.zeros(22))]
    for b in bads:
        try:
            P.decode(b)
        except ValueError:
            continue
        raise AssertionError(f"accepted a bad packet: {b[:12]!r}")
    try:
        SemanticCode(0, np.zeros(6), np.zeros(52), flags=0x10)
        P.encode(SemanticCode(0, np.zeros(6), np.zeros(52), flags=0x10), 0)
    except ValueError:
        pass
    else:
        raise AssertionError("reserved flag bits accepted")


def test_mouth_round_trip():
    rng = np.random.default_rng(6)
    for k in range(100):
        art = rng.uniform(0, 1, 22).astype(np.float32)
        t = int(rng.integers(0, 2**32))
        buf = P.encode_mouth(t_ms=t, seq=k, articulation=art)
        assert len(buf) == 30 and buf[:1] == P.MOUTH_MAGIC
        seq, t_ms, out = P.decode_mouth(buf)                 # positional unpack (as the app does)
        m = P.decode_mouth(buf)
        assert (seq, t_ms) == (k, t) and m.seq == k and m.t_ms == t
        assert np.abs(out - art).max() <= 0.5 / 255 + EPS
    # positional order of encode_mouth is (t_ms, seq, articulation)
    seq, t_ms, _ = P.decode_mouth(P.encode_mouth(5000, 3, np.zeros(22)))
    assert (seq, t_ms) == (3, 5000)
    # the decoded mouth drops into a code
    code = SemanticCode(0, np.zeros(6), np.full(52, 0.3))
    merged = code.with_mouth(out)
    assert np.allclose(merged.blend[list(MOUTH_ARTICULATION_IDX)], out)
    for bad in (b"M\x01", P.encode(code, 0), b"S" + buf[1:]):
        try:
            P.decode_mouth(bad)
        except ValueError:
            continue
        raise AssertionError("bad mouth packet accepted")
    try:
        P.encode_mouth(0, 0, np.zeros(21))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong articulation length accepted")


def test_peek_kind():
    assert P.peek_kind(P.encode(SemanticCode.empty(0), 0)) == "S"
    assert P.peek_kind(P.encode_mouth(0, 0, np.zeros(22))) == "M"
    assert P.peek_kind(b"") is None and P.peek_kind(b"V...") is None


def _run(ns: dict) -> int:
    fails = 0
    for name, fn in list(ns.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                fails += 1
                traceback.print_exc()
                print(f"FAIL {name}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run(globals()) else 0)
