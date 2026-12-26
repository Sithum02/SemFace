"""Exact 20 ms framing, streaming time-stretch, resampling and Opus (Opus tests skip without libopus).

Run: python -m pytest tests/test_server_audio.py   or   python tests/test_server_audio.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from semface.server.audio import FrameRechunker, Resampler, StreamStretcher

SR = 24_000


def _tone(seconds, f=220.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_rechunker_gives_exact_480_sample_frames_in_order():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(10_007).astype(np.float32)
    ch = FrameRechunker(480)
    frames, i = [], 0
    for size in [1, 479, 480, 481, 2000, 3, 6563]:  # adds up to 10_007
        frames += ch.push(signal[i:i + size])
        i += size
    assert all(f.shape == (480,) for f in frames)
    assert len(frames) == 10_007 // 480 and ch.pending == 10_007 % 480
    last = ch.flush()
    assert last.shape == (480,) and np.all(last[10_007 % 480:] == 0)
    out = np.concatenate(frames + [last])[:10_007]
    assert np.array_equal(out, signal)
    assert ch.flush() is None


def test_stretcher_passthrough_at_rate_one():
    st = StreamStretcher(1.0)
    pieces = np.array_split(_tone(1.0), 7)
    out = np.concatenate([st.push(p) for p in pieces] + [st.flush()])
    assert np.array_equal(out, np.concatenate(pieces))


def test_stretcher_output_length_is_input_over_rate():
    for rate in (1.1, 1.3):
        x = _tone(2.0)
        st = StreamStretcher(rate)
        sizes = [7680, 15360, 15360, 9600]  # first piece of 4 TTS frames, then 8-frame pieces
        out, i = [], 0
        for s in sizes:
            out.append(st.push(x[i:i + s]))
            i += s
        out.append(st.flush())
        y = np.concatenate(out)
        assert abs(y.size - x.size / rate) < 0.01 * x.size, (rate, y.size, x.size / rate)
        # still a 220 Hz tone (pitch kept), no silence holes
        spectrum = np.abs(np.fft.rfft(y[2000:-2000]))
        peak = np.argmax(spectrum) * SR / (y.size - 4000)
        assert abs(peak - 220) < 15, peak
        assert np.sqrt(np.mean(y[2000:-2000] ** 2)) > 0.1


def test_resampler_24k_to_16k_streaming():
    rs = Resampler(24_000, 16_000)
    x = _tone(1.0, 300)
    y = np.concatenate([rs(p) for p in np.array_split(x, 50)])
    assert 0 <= 16_000 - y.size < 400  # soxr holds back its filter delay (~20 ms) until the stream ends
    assert np.isclose(np.sqrt(np.mean(y[1000:-1000] ** 2)), 0.3 / np.sqrt(2), atol=0.03)


def test_opus_round_trip():
    from semface.server import opus

    if opus.peek_available() is not None:
        print("skipped: no libopus", opus.peek_available())
        return
    enc, dec = opus.OpusEncoder(24.0), opus.OpusDecoder()
    x = _tone(0.6, 440)
    out = []
    for k in range(x.size // 480):
        packet = enc.encode(x[k * 480:(k + 1) * 480])
        assert 0 < len(packet) < 400
        pcm = dec.decode(packet)
        assert pcm.shape == (480,)
        out.append(pcm)
    y = np.concatenate(out)
    # Opus adds a short delay; compare levels after it settles
    assert abs(np.sqrt(np.mean(y[4800:] ** 2)) - 0.3 / np.sqrt(2)) < 0.05
    try:
        enc.encode(np.zeros(479, np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("encoded a short frame")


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


def test_wsola_is_the_relay_stretcher_and_piece_sizes_do_not_matter():
    from semface.server.audio import PhaseVocoderStretcher, WsolaStretcher
    assert StreamStretcher is WsolaStretcher
    rng = np.random.default_rng(0)
    x = (_tone(1.5) + 0.05 * rng.standard_normal(int(1.5 * SR))).astype(np.float32)
    for rate in (1.2, 1.3):
        whole = WsolaStretcher(rate)
        ref = np.concatenate([whole.push(x), whole.flush()])
        st, out, i = WsolaStretcher(rate), [], 0
        for s in (480, 7680, 3, 15360, 9000):
            out.append(st.push(x[i:i + s]))
            i += s
        out.append(st.push(x[i:]))
        out.append(st.flush())
        assert np.array_equal(np.concatenate(out), ref)
        assert ref.size == round(x.size / rate)
    pv = PhaseVocoderStretcher(1.3)                    # the old one still works, for comparisons
    y = np.concatenate([pv.push(x), pv.flush()])
    assert abs(y.size - x.size / 1.3) < 0.01 * x.size
