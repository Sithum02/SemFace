# Copied from D:/FYP/SemCon/Speech/tests/test_live_streaming.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

"""Streamed TTS on the virtual clock: piece availability, underruns and GPU contention."""

import numpy as np
import pytest

from semface.speech.live.latency import drift_series, latency_report
from semface.speech.live.scheduler import ConstantDelayScheduler, render
from semface.speech.live.simulate import LiveConfig, simulate
from semface.speech.live.streaming_asr import LocalAgreementTranscriber
from semface.speech.live.stubs import FakeClock, ScriptedRecognizer, StubSynthesizer, StubTranslator, script_audio, script_words
from semface.speech.live.units import SourceUnit, TranslatedUnit

SR = 16_000


def _scene():
    first = script_words("Hello there. We are testing the system. It works well.", 0.5)
    second = script_words("Thank you all. See you soon.", first[-1].end + 6.0)
    words = first + second
    return words, script_audio(words, words[-1].end + 2.0, SR)


def _run(contention="parallel", streaming=True, delay_s=5.0, asr_cost_s=0.05, whole_cost_s=0.5,
         first_cost_s=0.25, piece_cost_s=0.2, piece_costs=None):
    words, wav = _scene()
    clock = FakeClock()
    asr = LocalAgreementTranscriber(ScriptedRecognizer(words, SR, clock, asr_cost_s), SR)
    tts = StubSynthesizer(SR, clock=clock, cost_s=whole_cost_s, first_cost_s=first_cost_s,
                          piece_cost_s=piece_cost_s, piece_costs=piece_costs)
    config = LiveConfig(delay_s=delay_s, gpu_contention=contention, tts_streaming=streaming)
    return simulate(wav, asr, StubTranslator(clock, 0.05), tts, config, timer=clock, synthesize_stream=tts.stream)


def _streamed(ready, seconds, text, start=1.0, end=4.0, pause_after=5.0) -> TranslatedUnit:
    """A unit whose pieces (`seconds` long each) were generated at the times in `ready`."""
    src = SourceUnit(0, "source", start, end, released_at=0.0, pause_after=pause_after)
    audio = np.ones(int(round(sum(seconds) * SR)), dtype=np.float32)
    return TranslatedUnit(src, text, audio, SR, ready[0], chunk_ready=list(ready), chunk_seconds=list(seconds))


# --- piece availability ---------------------------------------------------------------------------

def test_streamed_unit_is_ready_when_its_first_piece_is():
    run = _run()
    assert run.tts_streaming
    for s in run.schedule:
        t = s.unit
        n = len(t.translation.split())
        assert len(t.chunk_ready) == n  # the stub streams one word per piece
        assert t.ready_at == t.chunk_ready[0]
        assert t.ready_at - t.tts_started_at == pytest.approx(0.25)
        assert np.diff(t.chunk_ready) == pytest.approx([0.2] * (n - 1))
        assert t.tts_seconds == pytest.approx(0.25 + 0.2 * (n - 1))
        assert t.audio_seconds == pytest.approx(sum(t.chunk_seconds))
    # generation (0.2 s per 0.33 s of speech) outpaces playback: no unit ever stalls
    assert run.latency.underruns == 0 and run.latency.stall_s == 0.0
    assert run.latency.on_schedule == run.latency.units


def test_streaming_starts_slow_units_sooner_than_whole_synthesis():
    # whole: 2 s per unit; streamed: first piece after 0.3 s, then 0.3 s per word (about as long in total)
    kw = dict(delay_s=2.5, whole_cost_s=2.0, first_cost_s=0.3, piece_cost_s=0.3)
    whole, streamed = _run(streaming=False, **kw), _run(streaming=True, **kw)
    assert not whole.tts_streaming and all(len(s.unit.chunks()) == 1 for s in whole.schedule)
    assert streamed.latency.lateness.mean < whole.latency.lateness.mean
    assert streamed.latency.start_delay.mean < whole.latency.start_delay.mean


def test_without_a_stream_the_whole_unit_is_synthesized():
    words, wav = _scene()
    clock = FakeClock()
    asr = LocalAgreementTranscriber(ScriptedRecognizer(words, SR, clock, 0.05), SR)
    run = simulate(wav, asr, StubTranslator(clock), StubSynthesizer(SR, clock=clock, cost_s=0.4), LiveConfig(), timer=clock)
    assert not run.tts_streaming
    assert all(s.unit.ready_at - s.unit.tts_started_at == pytest.approx(0.4) for s in run.schedule)


# --- underruns ------------------------------------------------------------------------------------

def test_piece_arriving_after_it_is_needed_is_an_underrun():
    # target start 1 + 3 = 4; the third piece is needed at 6 but only exists at 7
    unit = _streamed([4.0, 4.1, 7.0], [1.0, 1.0, 1.0], "x" * 43)
    s = ConstantDelayScheduler(3.0, stream_rtf=0.5, chunk_s=1.0).schedule([unit])[0]
    assert s.start == 4.0 and s.lateness == 0.0
    assert s.chunk_starts == pytest.approx([4.0, 5.0, 7.0])
    assert s.underruns == 1 and s.stall_s == pytest.approx(1.0)
    assert s.end == pytest.approx(8.0)  # 3 s of speech + 1 s of stall

    report = latency_report([s], delay_s=3.0)
    assert (report.underruns, report.stalled_units, report.stall_s) == (1, 1, pytest.approx(1.0))
    assert report.to_dict()["stall_seconds"] == 1.0

    out = render([s], total_seconds=None, sample_rate=SR)
    assert out[int(5.5 * SR)] == 1.0  # second piece playing
    assert out[int(6.5 * SR)] == 0.0  # waiting for the third
    assert out[int(7.5 * SR)] == 1.0


def test_playback_waits_until_a_slow_stream_can_keep_up():
    # generation takes 1.5 s per second of audio: starting at the first piece (t = 4) would stall
    # three times; the scheduler starts so that the last piece arrives just in time instead
    unit = _streamed([4.0, 5.5, 7.0, 8.5], [1.0] * 4, "x" * 40)  # 40 characters: 4 s estimated
    s = ConstantDelayScheduler(3.0, stream_rtf=1.5, chunk_s=1.0, seconds_per_char=0.1).schedule([unit])[0]
    assert s.start == pytest.approx(5.5)
    assert s.lateness == pytest.approx(1.5)
    assert s.underruns == 0 and s.stall_s == 0.0
    assert s.end == pytest.approx(9.5)


def test_rate_is_measured_on_the_pieces_already_generated():
    # The prior says the stream is fast, but the two pieces there by the target start (5.5) show
    # 1.5 s per second of audio: with 3 s still to come, starting at 5.5 would stall at the last piece.
    unit = _streamed([4.0, 5.5, 7.0, 8.5, 10.0], [1.0] * 5, "x" * 50, start=0.0, end=3.0)
    s = ConstantDelayScheduler(5.5, stream_rtf=0.1, chunk_s=1.0, seconds_per_char=0.1).schedule([unit])[0]
    assert s.start == pytest.approx(6.0)  # 5.5 + 1.5 * (4 - 2 + 1) - 4
    assert s.underruns == 0


def test_late_stream_pieces_in_a_run_are_reported():
    # the last pieces of every unit take 2 s each: no estimate made at the start can foresee that
    run = _run(delay_s=2.0, piece_costs=[0.2, 0.1, 0.1, 2.0])
    report = run.latency
    assert report.underruns > 0 and report.stall_s > 1.0
    assert report.underruns == sum(s.underruns for s in run.schedule)
    assert report.stall_s == pytest.approx(sum(s.stall_s for s in run.schedule))
    for s in run.schedule:
        assert s.end - s.start == pytest.approx(s.unit.audio_seconds / s.speedup + s.stall_s)
    d = run.to_dict()
    assert d["latency"]["underruns"] == report.underruns
    assert sum(u["underruns"] for u in d["units"]) == report.underruns


# --- GPU contention -------------------------------------------------------------------------------

def _overlap(jobs, a, b) -> float:
    total = 0.0
    for x in (j for j in jobs if j.stage == a and j.end > j.start):
        for y in (j for j in jobs if j.stage == b and j.end > j.start):
            total += max(0.0, min(x.end, y.end) - max(x.start, y.start))
    return total


def test_serial_gpu_never_runs_asr_and_tts_at_once():
    kw = dict(asr_cost_s=0.3, first_cost_s=0.3, piece_cost_s=0.2, delay_s=3.0)
    serial, parallel = _run("serial", **kw), _run("parallel", **kw)
    assert _overlap(serial.jobs, "asr", "tts") == pytest.approx(0.0, abs=1e-9)
    assert _overlap(parallel.jobs, "asr", "tts") > 0.5
    assert serial.gpu_wait["asr"] + serial.gpu_wait["tts"] > 0
    assert parallel.gpu_wait == {"asr": 0.0, "mt": 0.0, "tts": 0.0}
    assert serial.gpu_wait["mt"] == 0.0  # MT is on the CPU: never waits for the GPU
    # the same work, but taking turns, finishes later
    assert serial.latency.start_delay.mean >= parallel.latency.start_delay.mean
    assert max(j.end for j in serial.jobs) >= max(j.end for j in parallel.jobs)
    assert serial.compute == pytest.approx(parallel.compute)


def test_jobs_start_in_order_and_queue_for_the_gpu_in_arrival_order():
    run = _run("serial", asr_cost_s=0.3, first_cost_s=0.3, piece_cost_s=0.2, delay_s=3.0)
    starts = [j.start for j in run.jobs]
    assert starts == sorted(starts)
    gpu = [j for j in run.jobs if j.stage in ("asr", "tts")]
    for prev, j in zip(gpu, gpu[1:]):
        assert j.start >= prev.end - 1e-9
        assert j.start >= j.due


def test_mt_on_the_gpu_contends_too():
    words, wav = _scene()
    clock = FakeClock()
    asr = LocalAgreementTranscriber(ScriptedRecognizer(words, SR, clock, 0.3), SR)
    tts = StubSynthesizer(SR, clock=clock, first_cost_s=0.3, piece_cost_s=0.2)
    config = LiveConfig(delay_s=3.0, gpu_stages=("asr", "mt", "tts"))
    run = simulate(wav, asr, StubTranslator(clock, 0.5), tts, config, timer=clock, synthesize_stream=tts.stream)
    assert _overlap(run.jobs, "mt", "tts") == pytest.approx(0.0, abs=1e-9)
    assert _overlap(run.jobs, "mt", "asr") == pytest.approx(0.0, abs=1e-9)


def test_unknown_contention_mode_is_rejected():
    words, wav = _scene()
    with pytest.raises(ValueError):
        simulate(wav, None, None, None, LiveConfig(gpu_contention="sometimes"))


# --- drift series ---------------------------------------------------------------------------------

def test_drift_series_has_one_entry_per_unit():
    run = _run(delay_s=2.0, piece_costs=[0.2, 0.1, 0.1, 2.0])
    d = run.to_dict()
    drift = d["drift"]
    assert set(drift) == {"src_start", "start_delay", "end_delay", "lateness", "speedup", "stall_s"}
    assert all(len(v) == len(d["units"]) for v in drift.values())
    for i, u in enumerate(d["units"]):
        assert (drift["src_start"][i], drift["start_delay"][i], drift["lateness"][i]) == (
            u["src_start"], u["start_delay"], u["lateness"])
    assert drift == drift_series(run.schedule)
    assert "drift" not in run.to_dict(drift=False)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
