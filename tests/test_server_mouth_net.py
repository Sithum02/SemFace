"""Our audio -> mouth driver (semface/server/mouth.py NetMouthDriver): streaming windows, frame timing, flush, and
that the relay builds the same windows the model was trained on (train/audio/mouth_train.py)."""
import numpy as np
import pytest

pytest.importorskip("scipy")

from semface.server import mouth_net as mn  # noqa: E402
from semface.server.mouth import MouthFactory, NetMouthDriver, NullMouthDriver  # noqa: E402

SR24 = 24000


class FakeRunner:
    """Records each 16 kHz window; frame k of the chunk = the mean of the window over that frame's 40 ms."""

    def __init__(self, fail=False):
        self.windows, self.fail = [], fail

    def __call__(self, w):
        if self.fail:
            raise RuntimeError("boom")
        assert w.shape == (1, mn.WINDOW)
        self.windows.append(w[0].copy())
        core = w[0, mn.LEFT:mn.LEFT + mn.CHUNK].reshape(mn.CHUNK_FRAMES, mn.FRAME).mean(1)
        return np.repeat(core[None, :, None], mn.N_OUT, axis=2).astype(np.float32)


def feed(driver, audio, t_ms, piece=480):
    out = []
    for i in range(0, len(audio), piece):
        out += driver(audio[i:i + piece], t_ms + int(i / 24))
    return out


def test_chunks_go_out_after_their_lookahead_and_flush_ends_the_clause():
    run = FakeRunner()
    d = NetMouthDriver(run)
    chunk, right = int(0.4 * SR24), int(0.2 * SR24)
    assert d(np.ones(chunk + right - 1, np.float32), 1000) == []  # the chunk is complete, its lookahead not yet
    frames = d(np.ones(1, np.float32), 1000)
    assert len(frames) == 10 and [t for t, _ in frames] == [1020 + 40 * k for k in range(10)]
    rest = d.flush()  # 0.2 s left: 5 frames, with silence after them
    assert [t for t, _ in rest] == [1420 + 40 * k for k in range(5)]
    assert len(run.windows) == 2
    w0 = run.windows[0]
    assert np.abs(w0[:mn.LEFT - 50]).max() < 1e-3          # nothing before the clause: silence
    assert np.allclose(w0[mn.LEFT + 50:mn.WINDOW - 50], 1, atol=0.02)
    assert d.flush() == []                                 # reset after a flush


def test_long_clause_windows_hold_the_right_audio():
    """A ramp clause, fed in uneven pieces: each chunk's frames read back the ramp at their own time."""
    run = FakeRunner()
    d = NetMouthDriver(run)
    n = int(5.3 * SR24)
    ramp = (np.arange(n) / n).astype(np.float32)
    frames = feed(d, ramp, 0, piece=777) + d.flush()
    assert len(frames) == -(-n // 960)
    t = np.array([f[0] for f in frames])
    assert np.all(np.diff(t) == 40) and t[0] == 20
    got = np.array([f[1][0] for f in frames[:-2]])
    want = np.array([ramp[k * 960:(k + 1) * 960].mean() for k in range(len(got))])
    assert np.abs(got - want).max() < 2e-3
    assert d._buf.size == 0 and d._off == 0  # reset


def test_training_and_relay_build_the_same_window():
    from train.audio.mouth_train import Clips
    rng = np.random.default_rng(0)
    sec = 4.0
    w16 = (0.3 * rng.standard_normal(int(sec * mn.SR))).astype(np.float32)
    from scipy.signal import resample_poly
    w24 = resample_poly(w16, 3, 2).astype(np.float32)
    clips = Clips.__new__(Clips)
    clips.audio = [np.round(w16 * 32768).clip(-32768, 32767).astype(np.int16)]
    run = FakeRunner()
    d = NetMouthDriver(run)
    feed(d, w24, 0)
    d.flush()
    for k, w in enumerate(run.windows[:6]):
        f = k * mn.CHUNK_FRAMES
        ref = clips.window(0, f, right=min(mn.RIGHT, max(0, len(w16) - f * mn.FRAME - mn.CHUNK)))
        inner = slice(200, mn.WINDOW - 200)  # resampling edges aside
        assert np.corrcoef(w[inner], ref[inner])[0, 1] > 0.99, k


def test_model_error_falls_back_to_loudness():
    d = NetMouthDriver(FakeRunner(fail=True))
    frames = d(np.full(int(0.6 * SR24), 0.3, np.float32), 0)
    assert len(frames) == 10 and all(np.isfinite(a).all() for _, a in frames)


def test_factory_without_a_model_file_falls_back_to_null():
    f = MouthFactory("a2m", a2m_path=None, device="cpu")
    assert isinstance(f(), NullMouthDriver) and f.failed
    with pytest.raises(ValueError):
        MouthFactory("nope")
