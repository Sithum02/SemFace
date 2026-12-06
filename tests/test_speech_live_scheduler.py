# Copied from D:/FYP/SemCon/Speech/tests/test_live_scheduler.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from semface.speech.live.scheduler import ConstantDelayScheduler, fit_speedup, render, time_stretch
from semface.speech.live.units import SourceUnit, TranslatedUnit

SR = 16_000
D = 3.0


def _unit(i, start, end, audio_s, ready_at=0.0, released_at=0.0, pause_after=0.0, sr=SR) -> TranslatedUnit:
    src = SourceUnit(i, f"unit {i}", start, end, released_at=released_at, pause_after=pause_after)
    return TranslatedUnit(src, f"translated {i} words", np.ones(int(audio_s * sr), dtype=np.float32), sr, ready_at)


def test_on_time_unit_starts_exactly_delay_after_source():
    s = ConstantDelayScheduler(D).schedule([_unit(0, 1.0, 3.0, audio_s=1.5, ready_at=2.5)])[0]
    assert s.start == pytest.approx(1.0 + D)
    assert s.lateness == 0.0
    assert s.speedup == 1.0
    assert s.end == pytest.approx(s.start + 1.5)


def test_never_starts_early_even_when_ready_early():
    s = ConstantDelayScheduler(D).schedule([_unit(0, 5.0, 6.0, 0.5, ready_at=0.0)])[0]
    assert s.start == pytest.approx(5.0 + D)


def test_long_translation_is_sped_up_to_fit_its_slot():
    # 2 s of source, 2.3 s of speech: deadline 4 + D - 0.15, so 2.3 / 1.85 = 1.243x
    s = ConstantDelayScheduler(D, max_speedup=1.3, min_gap_s=0.15).schedule([_unit(0, 2.0, 4.0, 2.3)])[0]
    assert s.speedup == pytest.approx(2.3 / 1.85)
    assert s.end == pytest.approx(s.deadline)
    assert s.overrun == 0.0


def test_speedup_is_capped_and_overrun_reported():
    s = ConstantDelayScheduler(D, max_speedup=1.3, min_gap_s=0.15).schedule([_unit(0, 0.0, 1.0, 3.0)])[0]
    assert s.speedup == 1.3
    assert s.overrun == pytest.approx(s.end - (1.0 + D - 0.15))
    assert s.overrun > 0


def test_unit_not_ready_in_time_is_late_by_the_difference():
    s = ConstantDelayScheduler(D).schedule([_unit(0, 1.0, 2.0, 0.5, ready_at=4.7)])[0]
    assert s.start == 4.7
    assert s.lateness == pytest.approx(4.7 - (1.0 + D))


def test_waits_for_previous_unit_with_min_gap():
    units = [_unit(0, 0.0, 1.0, 3.0), _unit(1, 1.05, 2.0, 0.5)]
    first, second = ConstantDelayScheduler(D, max_speedup=1.0, min_gap_s=0.2).schedule(units)
    assert first.end == pytest.approx(D + 3.0)
    assert second.start == pytest.approx(first.end + 0.2)
    assert second.lateness == pytest.approx(second.start - (1.05 + D))


def test_known_pause_after_a_unit_is_used_instead_of_speeding_up():
    # 1 s of source, 1.5 s of speech; the speaker then paused for 2 s
    sched = ConstantDelayScheduler(D, min_gap_s=0.15)
    no_pause = sched.schedule([_unit(0, 0.0, 1.0, 1.5)])[0]
    with_pause = sched.schedule([_unit(0, 0.0, 1.0, 1.5, pause_after=2.0)])[0]
    assert no_pause.speedup > 1.0
    assert with_pause.speedup == 1.0


def test_next_unit_extends_the_deadline_only_if_already_known():
    def run(next_released_at):
        units = [_unit(0, 0.0, 1.0, 1.5), _unit(1, 3.0, 4.0, 0.5, released_at=next_released_at)]
        return ConstantDelayScheduler(D).schedule(units)[0]

    known = run(next_released_at=D - 0.5)  # released before unit 0 starts at t = D
    unknown = run(next_released_at=D + 0.5)  # a live player could not have known
    assert known.speedup == 1.0
    assert known.deadline == pytest.approx(3.0 + D - 0.15)
    assert unknown.speedup > 1.0


def test_recovers_from_lateness_with_speedup_and_minimal_gaps():
    # Back-to-back clauses, each translation 10 % longer than its source. The first is 1.5 s late.
    units = [_unit(0, 0.0, 2.0, 2.2, ready_at=D + 1.5)]
    units += [_unit(i, 2.0 * i + 0.3 * i, 2.0 * i + 0.3 * i + 2.0, 2.2) for i in range(1, 8)]
    schedule = ConstantDelayScheduler(D, max_speedup=1.3, min_gap_s=0.15).schedule(units)
    lateness = [s.lateness for s in schedule]
    assert lateness[0] == pytest.approx(1.5)
    assert all(b < a for a, b in zip(lateness, lateness[1:]) if a > 0)  # shrinks every unit while late
    assert lateness[-1] == 0.0  # back on schedule
    late = [s for s in schedule if s.lateness > 0]
    assert all(s.speedup == 1.3 for s in late[:-1])  # the last late one may need less to catch up
    assert late[-1].speedup > 1.0 and late[-1].overrun == pytest.approx(0.0)
    for prev, s in zip(schedule, schedule[1:]):
        if s.lateness > 0:
            assert s.start - prev.end == pytest.approx(0.15)


def test_schedule_is_deterministic_and_matches_step_by_step_scheduling():
    units = [_unit(i, 2.0 * i, 2.0 * i + 1.8, 1.0 + 0.3 * (i % 3), ready_at=2.0 * i + 1.0 + i % 2 * 3,
                   released_at=2.0 * i + 2.5) for i in range(6)]
    sched = ConstantDelayScheduler(D)
    batch = sched.schedule(units)
    assert [(s.start, s.end) for s in batch] == [(s.start, s.end) for s in sched.schedule(units)]

    sched.reset()
    step = []
    for i, u in enumerate(units):
        nxt = units[i + 1].unit if i + 1 < len(units) and units[i + 1].unit.released_at <= sched.earliest_start(u) else None
        step.append(sched.schedule_next(u, nxt))
    assert [(s.start, s.end, s.speedup) for s in batch] == [(s.start, s.end, s.speedup) for s in step]
    assert all(b.start >= a.end for a, b in zip(batch, batch[1:]))  # never overlapping


def test_invalid_parameters():
    with pytest.raises(ValueError):
        ConstantDelayScheduler(-1.0)
    with pytest.raises(ValueError):
        ConstantDelayScheduler(3.0, max_speedup=0.9)


def test_fit_speedup_edges():
    assert fit_speedup(0.0, 1.0, 1.3) == 1.0
    assert fit_speedup(1.0, 0.0, 1.3) == 1.3
    assert fit_speedup(1.0, 2.0, 1.3) == 1.0
    assert fit_speedup(1.2, 1.0, 1.3) == pytest.approx(1.2)


def test_render_places_audio_on_the_source_timeline():
    units = [_unit(0, 0.5, 1.5, 0.5), _unit(1, 2.0, 3.0, 0.4)]
    schedule = ConstantDelayScheduler(1.0).schedule(units)
    out = render(schedule, total_seconds=2.0, sample_rate=SR)
    assert len(out) == int(round(schedule[-1].end * SR))  # extended past total_seconds to fit
    nonzero = np.flatnonzero(out)
    assert nonzero[0] == int(round(1.5 * SR))
    assert out[int(3.0 * SR)] == 1.0 and out[int(2.9 * SR)] == 0.0
    assert len(render([], 2.0, SR)) == 2 * SR


def test_render_resamples_to_the_output_rate():
    s = ConstantDelayScheduler(1.0).schedule([_unit(0, 0.0, 1.0, 0.5, sr=24_000)])
    out = render(s, total_seconds=2.0, sample_rate=SR)
    assert len(out) == 2 * SR
    assert abs(np.count_nonzero(out) - 0.5 * SR) < 0.01 * SR


def test_time_stretch_keeps_pitch_and_shortens():
    t = np.arange(SR) / SR
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    fast = time_stretch(tone, 1.25)
    assert abs(len(fast) - SR / 1.25) < 0.02 * SR
    spectrum = np.abs(np.fft.rfft(fast * np.hanning(len(fast))))
    peak_hz = np.argmax(spectrum) * SR / len(fast)
    assert peak_hz == pytest.approx(440, abs=5)
    assert time_stretch(tone, 1.0) is tone or np.array_equal(time_stretch(tone, 1.0), tone)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
