"""Rate measurement and the range coder. Numpy only.

Run:  python -m tests.test_code_rate
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code import rate as R  # noqa: E402
from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.range_coder import PROB_INIT, IntContextSet, RangeDecoder, RangeEncoder  # noqa: E402
from semface.code.semantic_code import FLAG_NO_FACE, SemanticCode  # noqa: E402
from semface.code.sequence import CodeArrays, as_arrays, load_npz, save_npz  # noqa: E402


def synthetic(T=250, fps=25.0, seed=0, no_face=(100, 125)) -> CodeArrays:
    """A talking-head-like sequence: slow head random walk, jaw at ~4 Hz,
    a smile, blinks every ~3 s, small noise; a no-face gap."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    pose = np.zeros((T, 6))
    pose[:, :3] = np.cumsum(rng.normal(0, 0.3, (T, 3)), axis=0)
    pose[:, 3:5] = 0.05 * np.sin(t[:, None] * [0.7, 0.5])
    pose[:, 5] = -1.0 + 0.02 * np.sin(0.3 * t)
    # slowly drifting expression (AR(1) noise), like real tracker output
    drift = np.zeros((T, 52))
    for k in range(1, T):
        drift[k] = 0.9 * drift[k - 1] + rng.normal(0, 0.01, 52)
    blend = np.clip(0.1 + drift, 0, 1)
    blend[:, ARKIT_INDEX["jawOpen"]] = 0.3 * np.clip(np.sin(2 * np.pi * 4 * t), 0, None)
    blend[:, ARKIT_INDEX["mouthSmileLeft"]] = 0.4
    blink = (t % 3.0) < 0.12
    blend[blink, ARKIT_INDEX["eyeBlinkLeft"]] = 0.9
    blend[blink, ARKIT_INDEX["eyeBlinkRight"]] = 0.9
    flags = np.zeros(T, np.uint8)
    if no_face:
        flags[no_face[0]:no_face[1]] = FLAG_NO_FACE
    return CodeArrays((t * 1000).astype(np.int64), pose.astype(np.float32), blend.astype(np.float32), flags, fps)


def test_raw_rate():
    a = synthetic(no_face=None)
    r = R.raw_rate(a, 25.0)
    assert r["bytes_per_packet"] == 74 and abs(r["kbps"] - 14.8) < 1e-9
    b = synthetic(no_face=(0, 125))                   # half the frames are 10-byte packets
    assert abs(R.raw_rate(b, 25.0)["bytes_per_packet"] - 42.0) < 1e-9


def test_range_coder_round_trip():
    rng = np.random.default_rng(1)
    vals = np.concatenate([rng.integers(-3, 4, 3000), rng.integers(-40000, 40000, 300),
                           np.zeros(2000, np.int64), rng.geometric(0.3, 500) * rng.choice([-1, 1], 500)])
    rng.shuffle(vals)
    enc = RangeEncoder()
    ctx = IntContextSet()
    raw = [PROB_INIT] * 4
    for k, v in enumerate(vals.tolist()):
        ctx.encode(enc, v)
        enc.encode_bit(raw, k % 4, k & 1)
        enc.encode_direct(k & 0x3F, 6)
    data = enc.finish()
    dec = RangeDecoder(data)
    ctx2 = IntContextSet()
    raw2 = [PROB_INIT] * 4
    for k, v in enumerate(vals.tolist()):
        assert ctx2.decode(dec) == v, (k, v)
        assert dec.decode_bit(raw2, k % 4) == (k & 1)
        assert dec.decode_direct(6) == (k & 0x3F)


def test_all_zero_stream_is_tiny():
    enc = RangeEncoder()
    ctx = IntContextSet()
    for _ in range(10000):
        ctx.encode(enc, 0)
    assert len(enc.finish()) < 40


def test_rate_report_numbers():
    a = synthetic()
    rep = R.rate_report(a)
    assert rep["frames"] == 250 and abs(rep["face_fraction"] - 0.9) < 1e-9
    assert rep["arithmetic_kbps"] < rep["raw_kbps"]
    assert rep["entropy_kbps"] < rep["entropy_kbps_no_prediction"]       # prediction helps on smooth motion
    assert 0 < rep["lzma_kbps"] and 0 < rep["zlib_kbps"]
    assert len(rep["per_channel_entropy_bits"]) == 58
    print("    " + R.format_report(rep).replace("\n", "\n    "))


def test_arithmetic_is_lossless():
    a = synthetic(seed=3)
    data = R.arithmetic_code(a)
    q, face = R.quantised_symbols(a)
    q2, face2 = R.arithmetic_decode(data, len(face))
    assert np.array_equal(face, face2) and np.array_equal(q[face], q2[face])
    assert R.arithmetic_rate(a, 25.0)["verified"]


def test_static_face_costs_almost_nothing():
    T = 250
    a = CodeArrays(np.arange(T) * 40, np.tile([5, 2, 1, 0.1, 0.0, -1], (T, 1)).astype(np.float32),
                   np.full((T, 52), 0.2, np.float32), np.zeros(T, np.uint8), 25.0)
    rep = R.rate_report(a)
    assert rep["arithmetic_kbps"] < 0.5 and rep["entropy_kbps"] < 1.0, rep


def test_inputs_accepted():
    a = synthetic(T=60, no_face=(10, 20))
    codes = a.codes()
    assert isinstance(codes[0], SemanticCode)
    r1 = R.rate_report(a, arithmetic=False)
    r2 = R.rate_report(codes, fps=25.0, arithmetic=False)
    assert abs(r1["entropy_kbps"] - r2["entropy_kbps"]) < 1e-9
    out = ROOT / "outputs" / "tests" / "rate_seq.npz"
    save_npz(out, a, extra_thing=np.arange(3))
    b = load_npz(out)
    assert np.array_equal(b.blend, a.blend) and np.array_equal(b.flags, a.flags) and b.fps == 25.0
    assert np.array_equal(b.extra["extra_thing"], np.arange(3))
    assert len(as_arrays([])) == 0


def test_coarser_blend_bits_cost_less():
    a = synthetic(seed=5)
    hi = R.rate_report(a, blend_bits=8)["arithmetic_kbps"]
    lo = R.rate_report(a, blend_bits=5)["arithmetic_kbps"]
    assert lo < hi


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
