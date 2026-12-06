# Copied from D:/FYP/SemCon/Speech/tests/test_live_simulate.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from semface.speech.live.simulate import LiveConfig, side_by_side, simulate
from semface.speech.live.streaming_asr import LocalAgreementTranscriber
from semface.speech.live.stubs import FakeClock, ScriptedRecognizer, StubSynthesizer, StubTranslator, script_audio, script_words

SR = 16_000
D = 5.0


def _scene():
    """Two utterances with a 6 s pause between them, on a synthetic noise signal."""
    first = script_words("Hello there. We are testing the system. It works well.", 0.5)
    second = script_words("Thank you all. See you soon.", first[-1].end + 6.0)
    words = first + second
    return words, script_audio(words, words[-1].end + 2.0, SR)


def _run(tts_cost_s, delay_s=D, asr_cost_s=0.05, mt_cost_s=0.05):
    words, wav = _scene()
    clock = FakeClock()
    asr = LocalAgreementTranscriber(ScriptedRecognizer(words, SR, clock, asr_cost_s), SR)
    run = simulate(wav, asr, StubTranslator(clock, mt_cost_s), StubSynthesizer(SR, clock=clock, cost_s=tts_cost_s),
                   LiveConfig(delay_s=delay_s), timer=clock)
    return words, wav, run


def test_fast_models_keep_every_unit_exactly_on_schedule():
    words, wav, run = _run(tts_cost_s=0.2)
    assert [s.unit.unit.text for s in run.schedule] == [
        "Hello there.", "We are testing the system.", "It works well.", "Thank you all.", "See you soon.",
    ]
    report = run.latency
    assert report.on_schedule == report.units == 5
    assert report.start_delay.mean == pytest.approx(D)
    assert report.start_delay.std == pytest.approx(0.0, abs=1e-9)
    assert report.end_delay.max <= D + 1e-9
    assert report.word_lag.mean == pytest.approx(D, abs=0.1)
    assert run.compute["tts"] == pytest.approx(5 * 0.2)


def test_output_is_aligned_to_the_input_timeline():
    words, wav, run = _run(tts_cost_s=0.2)
    assert run.sample_rate == SR
    assert len(run.output) >= len(wav)
    first_sound = np.flatnonzero(np.abs(run.output) > 1e-4)[0] / SR
    assert first_sound == pytest.approx(words[0].start + D, abs=0.01)
    stereo = side_by_side(wav, run.output)
    assert stereo.shape == (len(run.output), 2)
    assert np.array_equal(stereo[: len(wav), 0], wav)


def test_slow_tts_makes_units_late_and_a_pause_recovers():
    _, _, run = _run(tts_cost_s=2.5)
    lateness = {s.unit.unit.text: s.lateness for s in run.schedule}
    # each synthesis takes 2.5 s, so the backlog grows through the first utterance ...
    assert lateness["We are testing the system."] > 1.0
    assert lateness["It works well."] > lateness["We are testing the system."]
    # ... and is gone after the speaker's 6 s pause
    assert lateness["Thank you all."] <= 0.05
    assert run.latency.on_schedule < run.latency.units
    late = [s for s in run.schedule if s.lateness > 0.05]
    assert all(s.speedup == pytest.approx(1.3) for s in late)


def test_delay_shorter_than_the_pipeline_needs_is_always_late():
    _, _, run = _run(tts_cost_s=0.2, delay_s=1.0)
    assert run.latency.on_schedule == 0
    assert run.latency.start_delay.min > 1.0


def test_to_dict_has_the_schedule_and_metrics():
    _, _, run = _run(tts_cost_s=0.2)
    d = run.to_dict()
    assert d["latency"]["units"] == 5
    assert d["config"]["delay_s"] == D
    unit = d["units"][0]
    assert unit["source"] == "Hello there."
    assert unit["released_at"] <= unit["translated_at"] <= unit["ready_at"] <= unit["start"]
    assert unit["start_delay"] == pytest.approx(D)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
