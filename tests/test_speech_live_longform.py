# Copied from D:/FYP/SemCon/Speech/tests/test_live_longform.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from semface.speech.audio import save_audio
from semface.speech.live.longform import concatenate

SR = 16_000


def _clips(tmp_path, n=6, seconds=2.0):
    paths = []
    for i in range(n):
        wav = np.full(int(seconds * SR), 0.1 * (i + 1), dtype=np.float32)
        paths.append(save_audio(tmp_path / f"{i}.wav", wav, SR))
    return paths


def test_clips_are_joined_with_pauses_in_range_until_long_enough(tmp_path):
    paths = _clips(tmp_path)
    wav, placed = concatenate(paths, seconds=7.0, pause_s=(0.3, 1.5), seed=1, texts={"0.wav": "zero"})
    assert len(placed) == 3  # 2 s clips: three reach 7 s with the pauses
    for a, b in zip(placed, placed[1:]):
        assert 0.3 - 1e-3 <= b.start - a.end <= 1.5 + 1e-3
    assert len(wav) / SR == pytest.approx(placed[-1].end, abs=1e-3)
    for p in placed:  # each clip is where the list says
        middle = wav[int((p.start + 1.0) * SR)]
        assert middle == pytest.approx(0.1 * (int(p.file[0]) + 1), abs=1e-3)
        assert p.text == ("zero" if p.file == "0.wav" else None)


def test_same_seed_same_recording(tmp_path):
    paths = _clips(tmp_path)
    a, pa = concatenate(paths, 20.0, seed=3)
    b, pb = concatenate(list(reversed(paths)), 20.0, seed=3)
    c, pc = concatenate(paths, 20.0, seed=4)
    assert np.array_equal(a, b) and pa == pb
    assert pa != pc
    assert len(pa) == 6  # ran out of clips before 20 s


def test_no_clips_is_an_error():
    with pytest.raises(ValueError):
        concatenate([], 10.0)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
