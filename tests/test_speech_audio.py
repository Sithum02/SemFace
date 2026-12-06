# Copied from D:/FYP/SemCon/Speech/tests/test_audio.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from semface.speech.audio import VoiceReference, condition_reference, select_reference
from semface.speech.segments import TimedText

SR = 16_000


def _wav(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR), dtype=np.float32)


def test_picks_longest_window_within_max():
    segments = [
        TimedText(0.0, 2.0, "a"),
        TimedText(2.0, 5.0, "b"),
        TimedText(5.0, 9.0, "c"),
        TimedText(9.0, 14.0, "d"),
    ]
    ref = select_reference(_wav(14), SR, segments, min_seconds=3, max_seconds=10)
    assert ref.text == "a b c"
    assert ref.duration == pytest.approx(9.0)


def test_audio_slice_matches_segment_boundaries():
    wav = _wav(10)
    ref = select_reference(wav, SR, [TimedText(1.0, 5.0, "x")], min_seconds=3, max_seconds=10)
    assert ref.wav[0] == wav[1 * SR]
    assert len(ref.wav) == 4 * SR


def test_overlong_segments_fall_back_to_shortest_whole_segment():
    segments = [TimedText(0.0, 15.0, "long"), TimedText(15.0, 27.0, "shorter")]
    ref = select_reference(_wav(27), SR, segments, min_seconds=3, max_seconds=10)
    assert ref.text == "shorter"
    assert ref.duration == pytest.approx(12.0)


def test_too_little_speech_raises():
    with pytest.raises(ValueError, match="Not enough clean speech"):
        select_reference(_wav(2), SR, [TimedText(0.0, 2.0, "hi")], min_seconds=3)


def test_empty_transcript_raises():
    with pytest.raises(ValueError, match="no segments"):
        select_reference(_wav(5), SR, [])


def _speech_like(seconds: float, amplitude: float, seed: int = 0) -> np.ndarray:
    """Noise under a 4 Hz syllable envelope: speech-like crest factor, never silent for 50 ms."""
    t = np.arange(int(seconds * SR)) / SR
    noise = np.random.default_rng(seed).standard_normal(len(t))
    return (amplitude * noise * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _dbfs(wav: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))


def _padded(lead: float, speech: np.ndarray, tail: float, hiss: float = 1e-4) -> np.ndarray:
    silence = lambda s: (hiss * np.random.default_rng(1).standard_normal(int(s * SR))).astype(np.float32)
    return np.concatenate([silence(lead), speech, silence(tail)])


def test_conditioning_trims_end_silence_and_keeps_text():
    speech = _speech_like(3.0, 0.02)
    ref = VoiceReference(_padded(1.0, speech, 1.5), SR, "hello there")
    out = condition_reference(ref, pad_seconds=0.1)
    assert out.text == "hello there"
    assert out.sample_rate == SR
    # 3 s of speech plus at most 0.1 s padding and one 50 ms frame of slack on each side
    assert 3.0 <= out.duration <= 3.0 + 2 * 0.15


@pytest.mark.parametrize("amplitude", [0.003, 0.05, 0.4])
def test_conditioning_hits_target_loudness_without_clipping(amplitude):
    ref = VoiceReference(_padded(0.5, _speech_like(4.0, amplitude), 0.5), SR, "x")
    out = condition_reference(ref, target_dbfs=-20.0, peak_dbfs=-1.0)
    assert _dbfs(out.wav) == pytest.approx(-20.0, abs=0.5)
    assert np.abs(out.wav).max() <= 10 ** (-1.0 / 20)
    assert out.wav.dtype == np.float32


def test_conditioning_limits_isolated_peaks():
    """A click far above the speech would cap the gain if the whole clip were scaled down to fit it."""
    wav = _speech_like(4.0, 0.01)
    wav[SR] = 0.9
    out = condition_reference(VoiceReference(wav, SR, "x"), target_dbfs=-20.0, peak_dbfs=-1.0)
    assert _dbfs(out.wav) == pytest.approx(-20.0, abs=0.5)
    assert np.abs(out.wav).max() <= 10 ** (-1.0 / 20)


def test_conditioning_leaves_digital_silence_alone():
    ref = VoiceReference(np.zeros(SR, dtype=np.float32), SR, "x")
    out = condition_reference(ref)
    assert not out.wav.any()


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
