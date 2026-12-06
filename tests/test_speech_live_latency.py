# Copied from D:/FYP/SemCon/Speech/tests/test_live_latency.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import math

import numpy as np
import pytest

from semface.speech.live.latency import Stats, average_lagging, latency_report
from semface.speech.live.scheduler import ConstantDelayScheduler
from semface.speech.live.units import SourceUnit, TranslatedUnit

SR = 16_000


def _unit(i, start, end, audio_s, words=4, ready_at=0.0) -> TranslatedUnit:
    src = SourceUnit(i, "source", start, end, released_at=0.0, pause_after=1.0)
    text = " ".join(["w"] * words)
    return TranslatedUnit(src, text, np.ones(int(round(audio_s * SR)), dtype=np.float32), SR, ready_at)


def test_on_schedule_run_has_constant_delay():
    units = [_unit(i, 3.0 * i, 3.0 * i + 2.0, 2.0) for i in range(5)]
    report = latency_report(ConstantDelayScheduler(4.0).schedule(units), delay_s=4.0)
    assert report.units == 5 and report.on_schedule == 5
    assert report.on_schedule_fraction == 1.0
    assert report.start_delay.mean == pytest.approx(4.0)
    assert report.start_delay.std == pytest.approx(0.0)
    assert report.end_delay.max == pytest.approx(4.0)
    # natural speed, audio as long as the source: every word lags by exactly D
    assert report.word_lag.mean == pytest.approx(4.0)
    assert report.word_lag.std == pytest.approx(0.0, abs=1e-9)


def test_late_units_show_up_in_the_statistics():
    units = [_unit(0, 0.0, 1.0, 0.5, ready_at=3.0), _unit(1, 10.0, 11.0, 0.5), _unit(2, 20.0, 21.0, 0.5, ready_at=24.0)]
    report = latency_report(ConstantDelayScheduler(2.0).schedule(units), delay_s=2.0)
    assert report.on_schedule == 1
    assert report.lateness.max == pytest.approx(2.0)
    assert report.start_delay.mean == pytest.approx((3.0 + 2.0 + 4.0) / 3)
    assert report.start_delay.max == pytest.approx(4.0)
    assert report.start_delay.p95 == pytest.approx(np.percentile([3.0, 2.0, 4.0], 95))


def test_lateness_within_tolerance_counts_as_on_schedule():
    units = [_unit(0, 0.0, 1.0, 0.5, ready_at=2.04), _unit(1, 5.0, 6.0, 0.5, ready_at=7.06)]
    report = latency_report(ConstantDelayScheduler(2.0).schedule(units), delay_s=2.0, on_time_s=0.05)
    assert report.on_schedule == 1


def test_average_lagging_by_hand():
    # |X| = 4 s, 4 target words: rate 1 s/word; tau = 4 (the word at 5 s is the first after the source ends)
    assert average_lagging([1.0, 2.0, 3.0, 5.0], 4.0) == pytest.approx((1 + 1 + 1 + 2) / 4)
    # words after the first one past the end of the source are not counted
    assert average_lagging([1.0, 4.0, 9.0], 3.0) == pytest.approx((1.0 + 3.0) / 2)
    assert math.isnan(average_lagging([], 3.0))


def test_empty_run_and_dict():
    report = latency_report([], delay_s=3.0)
    assert report.units == 0 and math.isnan(report.start_delay.mean)
    d = latency_report(ConstantDelayScheduler(3.0).schedule([_unit(0, 0.0, 1.0, 1.0)]), 3.0).to_dict()
    assert d["on_schedule_fraction"] == 1.0
    assert set(d["start_delay"]) == {"mean", "std", "p95", "min", "max"}


def test_stats_of_values():
    s = Stats.of([1.0, 2.0, 3.0])
    assert (s.mean, s.min, s.max) == (2.0, 1.0, 3.0)
    assert s.std == pytest.approx(math.sqrt(2 / 3))


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
