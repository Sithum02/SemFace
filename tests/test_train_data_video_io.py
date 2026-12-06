"""train/data/video_io.py: nearest-frame 25 fps conversion, the constant-rate
reader on a real (synthetic) mp4, H.264 writing, audio extraction and
alignment. CPU only; needs PyAV.

Run:  python -m tests.test_train_data_video_io
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import test_train_data_helpers as H  # noqa: E402
from train.data.video_io import (ConstantRateReader, H264Writer, NearestFrameResampler,  # noqa: E402
                                 count_frames, probe, read_audio, read_wav, tmp_path, write_wav)


def _resample(times: list[float], fps: float = 25.0, dur: float | None = None) -> list[int]:
    """Source index used for each output frame, via the streaming class."""
    r = NearestFrameResampler(fps)
    out: list[int] = []
    for i, t in enumerate(times):
        out += [i - 1] * len(r.push(t))
    out += [len(times) - 1] * len(r.flush(dur))
    return out


def _brute(times: list[float], fps: float, end: float) -> list[int]:
    t = np.asarray(times) - times[0]
    ks = np.arange(int(np.ceil(end * fps - 1e-9)))
    return [int(np.argmin(np.abs(t - k / fps) + 1e-12 * np.arange(len(t)))) for k in ks]


def test_resampler_identity_at_25():
    times = [i / 25 for i in range(50)]
    assert _resample(times) == list(range(50))


def test_resampler_30_to_25_is_nearest():
    times = [0.5 + i / 30 for i in range(90)]                 # 3 s, with a non-zero start time
    got = _resample(times)
    assert len(got) == 75
    assert got == _brute(times, 25.0, 3.0)
    assert len(set(got)) == 75 and got[-1] <= 89             # 15 of 90 source frames dropped


def test_resampler_10_to_25_repeats_and_vfr():
    times = [i / 10 for i in range(20)]
    got = _resample(times)
    assert len(got) == 50 and got == _brute(times, 25.0, 2.0)
    jitter = [i / 10 + (0.004 if i % 3 == 1 else 0.0) for i in range(20)]
    assert len(_resample(jitter)) in (50, 51)                 # the last frame ends at 2.004 s


def test_resampler_handles_repeated_stamps():
    times = [0.0, 0.04, 0.04, 0.12]
    got = _resample(times)
    assert got[0] == 0 and len(got) >= 3


def test_reader_on_a_30fps_file():
    with tempfile.TemporaryDirectory() as td:
        p = H.make_video(Path(td) / "v.mp4", 30, 30.0, audio=False)
        reader = ConstantRateReader(p, 25)
        frames = list(reader)
        assert len(frames) == 25
        assert [k for k, _, _ in frames] == list(range(25))
        expect = _brute([i / 30 for i in range(30)], 25.0, 1.0)
        assert [si for _, si, _ in frames] == expect
        for _, si, rgb in frames:                              # the pixels really are that source frame
            assert abs(int(rgb[4:12, 4:12].mean()) - H.index_level(si)) <= 5
        assert reader.t0 is not None and reader.source_frames == 30
        assert len(list(ConstantRateReader(p, 25, max_frames=7))) == 7


def test_probe_and_h264_writer_atomic():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "c.mp4"
        w = H264Writer(out, 25, crf=18, gop=5)
        for i in range(12):
            w.write(np.full((64, 64, 3), 10 * i, np.uint8))
        assert tmp_path(out).is_file() and not out.exists()        # only the temp file until close
        w.close()
        assert out.is_file() and not tmp_path(out).exists()
        info = probe(out)
        assert (info.width, info.height, info.fps, info.has_audio) == (64, 64, 25.0, False)
        assert count_frames(out) == 12
        bad = Path(td) / "bad.mp4"
        try:
            with H264Writer(bad, 25) as w2:
                w2.write(np.zeros((64, 64, 3), np.uint8))
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert not bad.exists() and not tmp_path(bad).exists()     # aborted: nothing left


def test_audio_is_16k_mono_aligned_and_exact_length():
    with tempfile.TemporaryDirectory() as td:
        p = H.make_video(Path(td) / "v.mp4", 50, 25.0, audio=True)
        n = 50 * 640
        x = read_audio(p, start_s=0.0, n_samples=n)
        assert x is not None and x.dtype == np.int16 and len(x) == n
        spec = np.abs(np.fft.rfft(x[3200:3200 + 16000].astype(np.float64)))
        assert abs(int(np.argmax(spec)) - 440) <= 2                     # 1 Hz bins over 1 s
        shifted = read_audio(p, start_s=0.5, n_samples=n)              # video starting 0.5 s later
        assert np.array_equal(shifted[:n - 8000], x[8000:])
        assert not shifted[n - 6000:].any()            # padded with silence (AAC adds < 50 ms of tail)
        assert read_audio(H.make_video(Path(td) / "silent.mp4", 5, 25.0, audio=False),
                          start_s=0.0, n_samples=100) is None
        wav = write_wav(Path(td) / "a.wav", x)
        y, rate = read_wav(wav)
        assert rate == 16000 and np.array_equal(x, y)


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
