"""Delay metrics for a live run: the numbers that show whether the delay really stayed constant.

Per unit (all on the source timeline):

    start delay   output start - src_start     = D when on schedule, more when late
    end delay     output end   - src_end       <= D when the translation fitted its source span
    lateness      output start - (src_start + D)  (>= 0); "on schedule" if <= `on_time_s` (50 ms)

A constant-delay system should show start delays with mean ~D, std and p95 - D near zero, and a high
on-schedule fraction. The teammates' as-soon-as-ready systems report the lag from the *end* of each
clause, which corresponds to the end delay here.

Two word-level measures, because a unit's start alone hides how its words are spread out. There is
no forced alignment of the output speech, so target word k of n in a unit is assumed to start at
`start + k/n * (end - start)` (uniform speaking rate within the unit), and its source counterpart at
`src_start + k/n * (src_end - src_start)`:

    word lag          target word time - source counterpart time, averaged over all target words.
                      Equal to D for an on-schedule unit played at natural speed; a speed-up makes
                      later words slightly earlier (lag < D).
    average lagging   AL as in SimulEval (Ma et al., 2019), on time instead of tokens:
                      AL = 1/tau * sum_{i=1..tau} (d_i - (i-1) * |X| / |Y|)
                      d_i: time target word i starts; |X|: source duration (seconds); |Y|: number of
                      target words; tau: the first target word starting after the source has ended (or
                      |Y|). It assumes speech at a uniform rate over the whole input, so long pauses in
                      the source inflate or deflate it; the word lag does not have that problem.

With streaming TTS, one more: an underrun is a piece of a unit's speech needed for playback before it
had been generated, so the voice stops mid-unit until it has. Reported as the number of underruns,
the number of units with at least one, and the total stall (seconds of such silence). A stall also
moves the unit's end, and so the lateness of the units after it.

`drift_series` gives the per-unit numbers as columns, for a delay-over-time plot.
"""

import math
import statistics
from dataclasses import asdict, dataclass

import numpy as np

from .units import ScheduledUnit


@dataclass
class Stats:
    mean: float
    std: float
    p95: float
    min: float
    max: float

    @classmethod
    def of(cls, values: list[float]) -> "Stats":
        if not values:
            return cls(math.nan, math.nan, math.nan, math.nan, math.nan)
        return cls(
            mean=statistics.fmean(values),
            std=statistics.pstdev(values),
            p95=float(np.percentile(values, 95)),
            min=min(values),
            max=max(values),
        )

    def rounded(self, digits: int = 3) -> dict:
        return {k: round(v, digits) for k, v in asdict(self).items()}


@dataclass
class LatencyReport:
    delay_s: float
    units: int
    on_schedule: int
    start_delay: Stats
    end_delay: Stats
    lateness: Stats
    speedup: Stats
    word_lag: Stats
    average_lagging: float
    underruns: int = 0
    stalled_units: int = 0
    stall_s: float = 0.0

    @property
    def on_schedule_fraction(self) -> float:
        return self.on_schedule / self.units if self.units else math.nan

    def to_dict(self) -> dict:
        return {
            "delay_s": self.delay_s,
            "units": self.units,
            "on_schedule": self.on_schedule,
            "on_schedule_fraction": round(self.on_schedule_fraction, 3),
            "start_delay": self.start_delay.rounded(),
            "end_delay": self.end_delay.rounded(),
            "lateness": self.lateness.rounded(),
            "speedup": self.speedup.rounded(),
            "word_lag": self.word_lag.rounded(),
            "average_lagging": round(self.average_lagging, 3),
            "underruns": self.underruns,
            "stalled_units": self.stalled_units,
            "stall_seconds": round(self.stall_s, 3),
        }


def latency_report(
    scheduled: list[ScheduledUnit],
    delay_s: float,
    source_seconds: float | None = None,
    on_time_s: float = 0.05,
) -> LatencyReport:
    """Delay metrics for a schedule. `source_seconds` is |X| for AL (default: end of the last unit's source)."""
    start_delays = [s.start - s.unit.unit.src_start for s in scheduled]
    end_delays = [s.end - s.unit.unit.src_end for s in scheduled]
    lateness = [s.lateness for s in scheduled]

    word_lags: list[float] = []
    emissions: list[float] = []
    for s in scheduled:
        src = s.unit.unit
        n = len(s.unit.translation.split())
        for k in range(n):
            frac = k / n
            emitted = s.start + frac * (s.end - s.start)
            emissions.append(emitted)
            word_lags.append(emitted - (src.src_start + frac * src.duration))

    if source_seconds is None:
        source_seconds = max((s.unit.unit.src_end for s in scheduled), default=0.0)

    return LatencyReport(
        delay_s=delay_s,
        units=len(scheduled),
        on_schedule=sum(1 for x in lateness if x <= on_time_s),
        start_delay=Stats.of(start_delays),
        end_delay=Stats.of(end_delays),
        lateness=Stats.of(lateness),
        speedup=Stats.of([s.speedup for s in scheduled]),
        word_lag=Stats.of(word_lags),
        average_lagging=average_lagging(emissions, source_seconds),
        underruns=sum(s.underruns for s in scheduled),
        stalled_units=sum(1 for s in scheduled if s.underruns),
        stall_s=sum(s.stall_s for s in scheduled),
    )


def drift_series(scheduled: list[ScheduledUnit], digits: int = 3) -> dict[str, list[float]]:
    """Per-unit delay numbers as columns (one entry per unit, in source order), for plotting."""
    return {
        "src_start": [round(s.unit.unit.src_start, digits) for s in scheduled],
        "start_delay": [round(s.start - s.unit.unit.src_start, digits) for s in scheduled],
        "end_delay": [round(s.end - s.unit.unit.src_end, digits) for s in scheduled],
        "lateness": [round(s.lateness, digits) for s in scheduled],
        "speedup": [round(s.speedup, digits) for s in scheduled],
        "stall_s": [round(s.stall_s, digits) for s in scheduled],
    }


def average_lagging(emissions: list[float], source_seconds: float) -> float:
    """Time-based AL (see module docstring). `emissions`: start time of each target word, in order."""
    if not emissions or source_seconds <= 0:
        return math.nan
    emissions = sorted(emissions)
    rate = source_seconds / len(emissions)
    tau = next((i + 1 for i, d in enumerate(emissions) if d >= source_seconds), len(emissions))
    return statistics.fmean(d - i * rate for i, d in enumerate(emissions[:tau]))
