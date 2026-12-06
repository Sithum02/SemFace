# Copied from D:/FYP/SemCon/Speech/tests/test_fast_tts.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

from semface.speech.fast_tts import (
    CAP_EXTRA_S,
    CAP_FACTOR,
    FRAME_RATE,
    SilenceTrimmer,
    StreamingDecoder,
    max_frames_for_text,
    speech_level_db,
    speech_seconds,
    trim_silence,
)

SR = 24_000


def _tone(seconds: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _quiet(seconds: float) -> np.ndarray:
    return np.full(int(seconds * SR), 0.003, dtype=np.float32)  # about -50 dBFS: the model's noise floor


def test_speech_seconds_counts_words_cjk_and_pauses():
    assert speech_seconds("Hola a todos.") == pytest.approx(3 * 0.35 + 0.15)
    assert speech_seconds("你好。") == pytest.approx(2 * 0.22 + 0.15)
    assert speech_seconds("") == 0.0


def test_frame_cap_grows_with_text_and_leaves_room_for_silence():
    short, long = max_frames_for_text("Hola."), max_frames_for_text("palabra " * 40)
    assert short >= 2 * FRAME_RATE  # at least the 2 s allowance
    assert long > short
    assert long < 8192  # far below the stock default
    assert max_frames_for_text("palabra " * 40) == pytest.approx(FRAME_RATE * (CAP_FACTOR * 40 * 0.35 + CAP_EXTRA_S), abs=1)


def test_trims_leading_and_trailing_silence():
    wav = np.concatenate([_quiet(1.0), _tone(1.0), _quiet(1.0)])
    out = trim_silence(wav, SR)
    assert len(out) == pytest.approx(SR * (0.1 + 1.0 + 0.15), abs=SR // 50)


def test_keeps_short_pause_and_shortens_long_one():
    short = np.concatenate([_tone(0.5), _quiet(0.3), _tone(0.5)])
    assert len(trim_silence(short, SR)) == len(short)
    long = np.concatenate([_tone(0.5), _quiet(2.0), _tone(0.5)])
    assert len(trim_silence(long, SR)) == pytest.approx(SR * 1.5, abs=SR // 50)


def test_streaming_matches_whole():
    rng = np.random.default_rng(0)
    wav = np.concatenate([_quiet(0.7), _tone(0.4), _quiet(0.9), _tone(0.6), _quiet(0.5)])
    trimmer = SilenceTrimmer(SR, threshold_db=-40.0)
    pieces, i = [], 0
    while i < len(wav):
        n = int(rng.integers(100, 9000))
        pieces.append(trimmer.push(wav[i : i + n]))
        i += n
    pieces.append(trimmer.flush())
    np.testing.assert_array_equal(np.concatenate(pieces), trim_silence(wav, SR, threshold_db=-40.0))


def test_gate_follows_the_speech_level():
    # A voice 40 dB quieter (as FLEURS recordings are) is trimmed exactly like a loud one.
    wav = np.concatenate([_quiet(1.0), _tone(0.5), _quiet(0.3), _tone(0.5), _quiet(1.0)])
    assert len(trim_silence(0.01 * wav, SR)) == len(trim_silence(wav, SR)) == pytest.approx(SR * 1.55, abs=SR // 50)
    assert speech_level_db(_tone(1.0), SR) == pytest.approx(20 * np.log10(0.3 / np.sqrt(2)), abs=0.1)
    assert speech_level_db(np.zeros(10), SR) == -100.0


def test_all_quiet_audio_is_kept():
    wav = _quiet(1.0)
    np.testing.assert_array_equal(trim_silence(wav, SR), wav)


HOP = 4


def _fake_decode(calls):
    """Each frame's first code becomes HOP samples; records (frames given, context)."""

    def decode(frames: torch.Tensor, context: int) -> np.ndarray:
        calls.append((len(frames), context))
        return frames[context:, 0].float().repeat_interleave(HOP).numpy()

    return decode


def _frame(i: int) -> torch.Tensor:
    return torch.full((16,), i, dtype=torch.long)


def test_chunks_cover_every_frame_once_with_bounded_context():
    calls = []
    dec = StreamingDecoder(_fake_decode(calls), HOP, first_chunk=2, chunk=3, context=4)
    out = [w for w in (dec.push(_frame(i)) for i in range(10)) if w is not None]
    out.append(dec.flush())
    np.testing.assert_array_equal(np.concatenate(out), np.repeat(np.arange(10), HOP))
    assert dec.chunks == [(0, 0, 2), (0, 2, 5), (1, 5, 8), (4, 8, 10)]
    assert calls == [(2, 0), (5, 2), (7, 4), (6, 4)]
    assert dec.flush() is None


def test_reference_codes_are_context_but_not_output():
    calls = []
    prefix = torch.stack([_frame(100 + i) for i in range(6)])
    dec = StreamingDecoder(_fake_decode(calls), HOP, prefix=prefix, first_chunk=2, chunk=8, context=3)
    out = [dec.push(_frame(i)) for i in range(2)]
    assert out[0] is None
    np.testing.assert_array_equal(out[1], np.repeat([0, 1], HOP))
    assert calls == [(5, 3)]
    assert dec.chunks == [(-3, 0, 2)]
    assert dec.frames == 2


def test_rejects_empty_chunks():
    with pytest.raises(ValueError):
        StreamingDecoder(_fake_decode([]), HOP, first_chunk=0)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
