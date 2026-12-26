"""Constant-delay scheduling: where on the output timeline each piece of translated speech is played.

Live translation systems usually play each translation as soon as it is ready. The listener's lag
then depends on how long each clause took to recognise, translate and synthesize, and in long speech
a backlog builds up. Here every unit is instead aimed at a fixed point:

    target start  =  src_start + D

so the output is the source timeline shifted by D, as with a simultaneous interpreter, and the video
can be delayed by the same D to stay in sync.

For each unit, in order:

    start     = max(target start, ready_at, previous end + min_gap)
    deadline  = (start of the next unit's source, if already known, else src_end + known pause) + D - min_gap
    speedup   = natural duration / (deadline - start), clamped to [1, max_speedup]
    end       = start + natural duration / speedup

`start` is never earlier than the target, so the delay is never shorter than D; it is later only when
the translation is not ready in time or the previous unit is still playing. `lateness = start -
target start` measures that. The deadline is where the next unit's target start could be, so a unit
that fits its deadline cannot make the next one late. The next unit's source start is used only if
it had been released by the time this unit starts playing, and the pause after the unit only if the
segmenter had seen it, so every decision uses only what a live system would know at that moment
(`schedule` gives the same result as calling `schedule_next` as each unit starts).

Recovery from lateness needs no separate mode. A late unit starts closer to its deadline, so it is
sped up more (up to `max_speedup`), and the gap before it is squeezed to `min_gap`. Units keep
finishing a little earlier relative to their targets until one can start on time again, and then the
source's own gaps return. A pause by the speaker recovers the most, since nothing has to be played
in it.

Speeding up keeps the pitch (`time_stretch`), so the voice does not sound higher, only quicker. 1.3x
is about where translated speech starts to sound rushed (the teammate's system uses 1.35x).

Streamed speech. With streaming TTS a unit's audio arrives piece by piece, so `ready_at` is when the
first piece exists, and when the unit starts playing its full length is usually not known yet. Then

  - its length is estimated from the translation's characters (seconds per character measured on the
    earlier units of the run, `seconds_per_char` before any), and the speed-up is chosen from that;
  - playback starts only once the stream can be expected to keep up. With generation at `rate`
    seconds per second of audio (measured on this unit's pieces so far, else on earlier units, else
    `stream_rtf`) and pieces of about `chunk_s`, the piece starting at offset o is expected at
    `last piece + rate * (o - generated + chunk_s)` and needed at `start + o / speedup`. If
    `rate * speedup < 1`, playback uses audio up more slowly than it is made, so only the next piece
    can be late; otherwise the last one is the problem, and the start is pushed back until it fits;
  - the pieces are then played in order, and a piece that still arrives later than it is needed
    holds the playback until it does: an underrun, counted with its stall time. The unit then ends
    that much later, and the next unit sees it as lateness like any other.
"""

import statistics
from dataclasses import dataclass

import numpy as np

from ..audio import resample
from .units import ScheduledUnit, SourceUnit, TranslatedUnit


class ConstantDelayScheduler:
    def __init__(
        self,
        delay_s: float,
        max_speedup: float = 1.3,
        min_gap_s: float = 0.15,
        stream_rtf: float = 0.7,
        chunk_s: float = 0.64,
        seconds_per_char: float = 0.07,
    ):
        if delay_s < 0:
            raise ValueError("The delay cannot be negative.")
        if max_speedup < 1:
            raise ValueError("max_speedup must be at least 1 (slowing down is not used).")
        self.delay_s = delay_s
        self.max_speedup = max_speedup
        self.min_gap_s = min_gap_s
        # Priors for streamed units, replaced by what the run measures (see the module docstring)
        self.stream_rtf = stream_rtf
        self.chunk_s = chunk_s
        self.seconds_per_char = seconds_per_char
        self._previous_end: float | None = None
        self._measured: list[_StreamMeasure] = []

    def reset(self) -> None:
        self._previous_end = None
        self._measured = []

    def earliest_start(self, unit: TranslatedUnit) -> float:
        """On target, unless the audio is not ready yet or the previous unit is still playing."""
        start = max(unit.unit.src_start + self.delay_s, unit.ready_at)
        if self._previous_end is not None:
            start = max(start, self._previous_end + self.min_gap_s)
        return start

    def schedule_next(self, unit: TranslatedUnit, next_source: SourceUnit | None = None) -> ScheduledUnit:
        """Place `unit` after the previously scheduled ones.

        `next_source` is the following unit if it is already known when this one starts playing.
        """
        src = unit.unit
        target_start = src.src_start + self.delay_s
        start = self.earliest_start(unit)

        free_until = next_source.src_start if next_source is not None else src.src_end + src.pause_after
        deadline = max(free_until, src.src_end) + self.delay_s - self.min_gap_s
        chunks = unit.chunks()
        known = [c for c in chunks if c[0] <= start + _EPS]
        if len(known) == len(chunks):  # all generated: its length is known
            natural = unit.audio_seconds
            speedup = fit_speedup(natural, deadline - start, self.max_speedup)
        else:
            natural = max(sum(sec for _, sec in known), self._estimate_seconds(unit.translation, start))
            speedup = fit_speedup(natural, deadline - start, self.max_speedup)
            start = max(start, self._keep_up_start(known, natural, speedup, start))

        chunk_starts: list[float] = []
        t, stall, underruns = start, 0.0, 0
        for ready, seconds in chunks:
            if ready > t + _EPS:  # needed before it exists: playback holds until it does
                stall += ready - t
                underruns += 1
                t = ready
            chunk_starts.append(t)
            t += seconds / speedup

        self._previous_end = t
        self._learn(unit)
        return ScheduledUnit(
            unit=unit,
            target_start=target_start,
            start=start,
            end=t,
            deadline=deadline,
            speedup=speedup,
            lateness=start - target_start,
            chunk_starts=chunk_starts,
            underruns=underruns,
            stall_s=stall,
        )

    def schedule(self, units: list[TranslatedUnit]) -> list[ScheduledUnit]:
        """Schedule a whole run, using for each unit only what was known when it started playing."""
        self.reset()
        units = sorted(units, key=lambda u: u.unit.src_start)
        out: list[ScheduledUnit] = []
        for i, unit in enumerate(units):
            # The next unit counts as known only if released by the time this one starts, which is
            # fixed before the speed-up is chosen.
            following = units[i + 1].unit if i + 1 < len(units) else None
            known = following if following is not None and following.released_at <= self.earliest_start(unit) else None
            out.append(self.schedule_next(unit, known))
        return out

    def _keep_up_start(self, known: list[tuple[float, float]], natural: float, speedup: float, start: float) -> float:
        """Earliest start at which the rest of the stream is expected to arrive before it is needed."""
        rate = self._stream_rate(known, start)
        chunk_s = self._chunk_seconds(start)
        generated = sum(sec for _, sec in known)
        remaining = max(natural - generated, chunk_s)  # not finished, so at least one more piece
        # Binding at the next piece if generation outpaces playback, else at the last one.
        offset = generated if rate * speedup < 1 else generated + max(0.0, remaining - chunk_s)
        return known[-1][0] + rate * (offset - generated + chunk_s) - offset / speedup

    def _stream_rate(self, known: list[tuple[float, float]], now: float) -> float:
        """Seconds of generation per second of audio: this unit's pieces so far, else earlier units'."""
        later = sum(sec for _, sec in known[1:])
        if later > 0:
            return (known[-1][0] - known[0][0]) / later
        return self._recent(now, "rate", self.stream_rtf)

    def _chunk_seconds(self, now: float) -> float:
        return self._recent(now, "chunk_s", self.chunk_s)

    def _estimate_seconds(self, text: str, now: float) -> float:
        return self._recent(now, "seconds_per_char", self.seconds_per_char) * len(text.strip())

    def _recent(self, now: float, name: str, prior: float) -> float:
        """Mean of the last 5 measurements of `name` from units whose stream had finished by `now`."""
        values = [getattr(m, name) for m in self._measured if m.finished_at <= now + _EPS]
        values = [v for v in values if v is not None][-5:]
        return statistics.fmean(values) if values else prior

    def _learn(self, unit: TranslatedUnit) -> None:
        """Remember how this unit's stream ran, for estimates made after it finished."""
        chunks = unit.chunks()
        later = sum(sec for _, sec in chunks[1:])
        # The first piece is short by design and the last is whatever is left: neither is typical.
        middle = [sec for _, sec in chunks[1:-1]]
        chars = len(unit.translation.strip())
        self._measured.append(_StreamMeasure(
            finished_at=unit.synthesized_at,
            rate=(chunks[-1][0] - chunks[0][0]) / later if later > 0 else None,
            chunk_s=statistics.fmean(middle) if middle else None,
            seconds_per_char=unit.audio_seconds / chars if chars and unit.audio_seconds > 0 else None,
        ))


@dataclass
class _StreamMeasure:
    finished_at: float
    rate: float | None
    chunk_s: float | None
    seconds_per_char: float | None


_EPS = 1e-9


def fit_speedup(natural_seconds: float, available_seconds: float, max_speedup: float) -> float:
    """Smallest speed-up in [1, max_speedup] that fits `natural_seconds` of speech into `available_seconds`."""
    if natural_seconds <= 0:
        return 1.0
    if available_seconds <= 0:
        return max_speedup
    return float(min(max_speedup, max(1.0, natural_seconds / available_seconds)))


def time_stretch(wav: np.ndarray, speedup: float, sample_rate: int = 24_000) -> np.ndarray:
    """Play `wav` `speedup` times faster without changing its pitch: WSOLA, as the relay
    (semface.server.audio.WsolaStretcher). Until 26 Dec this was librosa's phase vocoder, which smeared speech
    (UTMOS 4.4 -> 1.3 at 1.3x; tools/stretch_check.py).
    """
    if abs(speedup - 1.0) < 1e-3 or len(wav) < 2048:  # too short to stretch: leave it
        return wav.astype(np.float32, copy=False)
    from semface.server.audio import wsola_stretch

    return wsola_stretch(wav.astype(np.float32, copy=False), speedup, sample_rate)


def render(scheduled: list[ScheduledUnit], total_seconds: float | None, sample_rate: int) -> np.ndarray:
    """The output audio: each unit, sped up as scheduled, at its place on the source timeline.

    Sample 0 is the start of the input, so the result can be mixed with the source directly. It is
    `total_seconds` long, or longer if the last unit ends later (it usually does, by about D). A
    streamed unit is placed piece by piece, so an underrun is heard as the gap it would leave.
    """
    last_end = max((s.end for s in scheduled), default=0.0)
    length = int(round(max(total_seconds or 0.0, last_end) * sample_rate))
    out = np.zeros(length, dtype=np.float32)
    for s in scheduled:
        wav = resample(s.unit.audio.astype(np.float32, copy=False), s.unit.sample_rate, sample_rate)
        wav = time_stretch(wav, s.speedup, sample_rate)
        for play_at, offset, seconds in _pieces(s):
            begin = int(round(play_at * sample_rate))
            first = int(round(offset * sample_rate))
            n = min(int(round(seconds * sample_rate)), length - begin)
            if n <= 0:
                continue
            # The stretcher's output length is only approximately natural / speedup; the schedule is exact.
            piece = wav[first : first + n]
            out[begin : begin + n] += piece if len(piece) == n else np.pad(piece, (0, n - len(piece)))
    return out


def _pieces(s: ScheduledUnit) -> list[tuple[float, float, float]]:
    """(output time, offset into the sped-up audio, seconds) of each piece played without a break."""
    chunks = s.unit.chunks()
    if len(s.chunk_starts) != len(chunks):  # placed without per-piece times: one piece
        return [(s.start, 0.0, s.end - s.start)]
    out, offset = [], 0.0
    for play_at, (_, seconds) in zip(s.chunk_starts, chunks):
        out.append((play_at, offset, seconds / s.speedup))
        offset += seconds / s.speedup
    return out
