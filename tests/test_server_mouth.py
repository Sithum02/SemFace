"""Mouth drivers: NullMouthDriver at 25 fps, name mapping of LAM's ARKit output, the LAM adapter
with a stand-in model (no GPU, no LAM checkout needed).

Run: python -m pytest tests/test_server_mouth.py   or   python tests/test_server_mouth.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from semface.code.channels import ARKIT_52, MOUTH_ARTICULATION
from semface.server.mouth import (LAM_ARKIT_ORDER, Lam2ExpressionMouthDriver, MouthFactory, NullMouthDriver,
                                  articulation_from_named, resample_frames)

SR = 24_000
JAW = MOUTH_ARTICULATION.index("jawOpen")


def _feed(driver, audio, t0=5000, piece=480):
    out = []
    for k in range(0, audio.size, piece):
        out += driver(audio[k:k + piece], t0 + k * 1000 // SR)
    return out + driver.flush()


def test_null_driver_25fps_and_t_ms_on_window_centres():
    t = np.arange(SR) / SR
    loud = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    frames = _feed(NullMouthDriver(), np.concatenate([loud, np.zeros(SR // 2 + 480, np.float32)]))
    assert len(frames) == 38  # 1.52 s = 37 full 40 ms windows + 1 padded by flush
    assert [f[0] for f in frames[:3]] == [5020, 5060, 5100]  # centre of each 40 ms window
    assert all(f[1].shape == (22,) and f[1].dtype == np.float32 for f in frames)
    jaw = np.array([f[1][JAW] for f in frames])
    assert jaw[5:25].min() > 0.3  # open while speaking
    assert jaw[-1] < 0.05  # closed again in the silence
    assert np.all((0 <= np.stack([f[1] for f in frames])) & (np.stack([f[1] for f in frames]) <= 1))


def test_null_driver_flush_pads_partial_window():
    d = NullMouthDriver()
    assert d(np.full(500, 0.2, np.float32), 0) == []
    out = d.flush()
    assert len(out) == 1 and out[0][0] == 20


def test_lam_order_maps_by_name():
    assert len(LAM_ARKIT_ORDER) == 52 and set(LAM_ARKIT_ORDER) == set(ARKIT_52)
    values = np.arange(52, dtype=np.float32)[None, :] / 100.0
    art = articulation_from_named(values, LAM_ARKIT_ORDER)
    expected = [LAM_ARKIT_ORDER.index(n) / 100.0 for n in MOUTH_ARTICULATION]
    assert np.allclose(art[0], expected)


def test_resample_30_to_25_fps_keeps_a_ramp():
    t30 = (np.arange(12) + 0.5) / 30
    ramp = np.stack([t30, 2 * t30], axis=1)
    out = resample_frames(ramp, 30, 25, 10)
    t25 = (np.arange(10) + 0.5) / 25
    assert np.allclose(out[:, 0], t25, atol=1e-6) and np.allclose(out[:, 1], 2 * t25, atol=1e-6)


class _FakeLam:
    """Stands in for LamAudio2Expression: jawOpen follows loudness, 30 fps, LAM column order."""

    names = LAM_ARKIT_ORDER

    def __init__(self):
        self.calls = []

    def __call__(self, audio, sample_rate, context):
        self.calls.append((audio.size, context))
        n = int(np.ceil(audio.size / sample_rate * 30))
        exp = np.zeros((n, 52), np.float32)
        exp[:, LAM_ARKIT_ORDER.index("jawOpen")] = min(1.0, 3 * float(np.sqrt(np.mean(audio ** 2))))
        return exp, {"n": len(self.calls)}


def test_lam_adapter_chunks_frames_and_context():
    fake = _FakeLam()
    driver = Lam2ExpressionMouthDriver(fake, chunk_s=0.4)
    audio = np.full(int(1.0 * SR), 0.2, np.float32)
    frames = _feed(driver, audio, t0=0)
    assert len(frames) == 25  # 2 full 0.4 s chunks (10 frames each) + 0.2 s flushed (5 frames)
    assert [c[0] for c in fake.calls] == [9600, 9600, 4800]
    assert fake.calls[0][1] is None and fake.calls[1][1] == {"n": 1}  # streaming context carried over
    assert frames[0][0] == 20 and frames[-1][0] == 980
    assert all(abs(f[1][JAW] - 0.6) < 1e-6 for f in frames)


def test_lam_adapter_falls_back_on_model_error():
    class Broken(_FakeLam):
        def __call__(self, audio, sample_rate, context):
            raise RuntimeError("boom")

    frames = _feed(Lam2ExpressionMouthDriver(Broken()), np.full(SR, 0.2, np.float32))
    assert len(frames) == 25 and frames[10][1][JAW] > 0


def test_factory_without_lam_checkout_falls_back_to_null():
    f = MouthFactory("lam", lam_dir="does/not/exist")
    assert isinstance(f(), NullMouthDriver)
    assert MouthFactory("none")() is None


if __name__ == "__main__":
    import traceback

    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                failed += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)
