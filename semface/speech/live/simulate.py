"""Simulated real time: run the live pipeline over a recording as if it were being spoken now.

Playing a file through the models in real time would make every experiment as long as its input and
tie the result to whatever else the machine was doing. Instead the audio is fed in `chunk_s` chunks
on a virtual clock, every stage really runs, and each call moves that stage's clock on by the
wall-clock time the call actually took. Slow TTS therefore really makes units late, exactly as much
as it would live, but the run takes only as long as the computation.

The stages are three workers running concurrently, as a live system would run them (the teammate's
system uses one thread per stage), each handling its own work in order:

    ASR worker   chunk k arrives at (k+1) * chunk_s and is pushed at max(arrival, ASR free); the push
                 takes as long as `asr.push` took. Words it commits, and the units the segmenter
                 releases from them, are stamped with the time that push finished.
    MT worker    one unit at a time: starts at max(unit released, MT free).
    TTS worker   one unit at a time, after MT. Streamed (`synthesize_stream`), each piece of audio is
                 one call, and its time of arrival is recorded; the unit is ready (`ready_at`) when
                 the first piece exists. Whole (`synthesize`), it is one call and one piece.
    Player       the constant-delay scheduler places each unit, piece by piece (see scheduler.py),
                 and counts underruns: pieces needed before they were generated.

GPU contention (`gpu_contention`). ASR and TTS share one 4 GB GPU, and a GPU runs one model's
kernels at a time to a first approximation. With "serial" (the default) calls of the stages in
`gpu_stages` never overlap on the virtual clock: a call that is due while the GPU is busy waits for
it, and waiting calls go in the order they became due. Calls are the unit of sharing, so an ASR read
can run between two pieces of a streamed TTS unit but not inside a whole-unit synthesis. With
"parallel" the workers never slow each other (an upper bound, e.g. for one GPU per model).

The simulation is a discrete-event one: among the calls that are due, the one that can start first
is run for real next, so every call starts no earlier than the one before it and every stage sees the
others' results exactly when it would have live.

Assumptions, so the numbers are read correctly:
  - Calls are measured one at a time, so "serial" treats GPU sharing as taking turns, without the
    extra slowdown of two models interleaving kernels and evicting each other's caches. MT runs on
    the CPU (nllb-ct2) and is not counted against the GPU unless "mt" is in `gpu_stages`; CPU
    contention between MT and the models' Python threads is not modelled.
  - Each unit is translated alone (no batching of units released together).
  - The segmenter and scheduler take no time (they are pure Python over a few words).
  - Model loading, warm-up and the voice reference are done before the stream starts (the voice
    reference is the one-time enrolment at the start of a call), so they are not counted.
"""

import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from ..audio import ASR_SAMPLE_RATE
from .latency import LatencyReport, drift_series, latency_report
from .scheduler import ConstantDelayScheduler, render
from .segmenter import ClauseSegmenter
from .streaming_asr import ASRUpdate
from .units import ScheduledUnit, SourceUnit, TranslatedUnit

GPU_CONTENTION = ("serial", "parallel")
STAGES = ("asr", "mt", "tts")


class StreamingASR(Protocol):
    def push(self, pcm: np.ndarray) -> ASRUpdate: ...

    def flush(self) -> ASRUpdate: ...


@dataclass
class LiveConfig:
    delay_s: float = 5.0
    chunk_s: float = 0.02
    # Segmentation (see segmenter.py). The transcriber detects pauses with the same `pause_s`.
    pause_s: float = 0.8
    max_unit_s: float = 4.0
    min_unit_s: float = 1.5
    hard_max_unit_s: float | None = 8.0
    # Scheduling (see scheduler.py)
    max_speedup: float = 1.3
    min_gap_s: float = 0.15
    on_time_s: float = 0.05  # lateness up to this still counts as on schedule
    asr_step_s: float = 1.0  # how often the transcriber re-reads its buffer (used by whoever builds it)
    # Speech synthesis: streamed when a stream is given to `simulate`, else whole units.
    tts_streaming: bool = True
    # Priors for the scheduler's estimates of a stream still being generated, until the run has
    # measured its own: fast-path RTF on the RTX 2050, 8 frames of 80 ms, ~14 characters per second.
    stream_rtf: float = 0.7
    stream_chunk_s: float = 0.64
    seconds_per_char: float = 0.07
    # Which stages share the GPU, and whether their calls can overlap ("parallel") or not ("serial")
    gpu_contention: str = "serial"
    gpu_stages: tuple[str, ...] = ("asr", "tts")


@dataclass
class Job:
    """One model call on the virtual clock."""

    stage: str
    due: float  # when its worker could have started it, had the GPU been free
    start: float
    end: float


@dataclass
class LiveRun:
    config: LiveConfig
    input_seconds: float
    sample_rate: int
    output: np.ndarray  # translation, sample 0 = start of the input
    schedule: list[ScheduledUnit]
    latency: LatencyReport
    compute: dict[str, float] = field(default_factory=dict)  # seconds of computation per stage
    gpu_wait: dict[str, float] = field(default_factory=dict)  # seconds calls waited for the GPU, per stage
    tts_streaming: bool = False  # whether the TTS really streamed (it needs a stream to be given)
    jobs: list[Job] = field(default_factory=list)

    @property
    def output_seconds(self) -> float:
        return len(self.output) / self.sample_rate

    def to_dict(self, drift: bool = True) -> dict:
        out = {
            "input_seconds": round(self.input_seconds, 2),
            "output_seconds": round(self.output_seconds, 2),
            "tts_streaming": self.tts_streaming,
            "latency": self.latency.to_dict(),
            "compute_seconds": {k: round(v, 3) for k, v in self.compute.items()},
            "gpu": {
                "contention": self.config.gpu_contention,
                "stages": list(self.config.gpu_stages),
                "wait_seconds": {k: round(v, 3) for k, v in self.gpu_wait.items()},
            },
            "units": [_unit_dict(s) for s in self.schedule],
            "config": asdict(self.config),
        }
        if drift:
            out["drift"] = drift_series(self.schedule)
        return out


# A piece of synthesized speech: (float32 mono samples, sample rate)
Piece = tuple[np.ndarray, int]


def simulate(
    wav: np.ndarray,
    asr: StreamingASR,
    translate: Callable[[list[str]], list[str]],
    synthesize: Callable[[str], Piece],
    config: LiveConfig | None = None,
    sample_rate: int = ASR_SAMPLE_RATE,
    output_sample_rate: int | None = None,
    timer: Callable[[], float] = time.perf_counter,
    synthesize_stream: Callable[[str], Iterable[Piece]] | None = None,
) -> LiveRun:
    """Run `wav` (mono, `sample_rate`, what `asr` expects) through the live pipeline on a virtual clock.

    `synthesize(text)` returns a unit's whole audio; `synthesize_stream(text)`, if given and
    `config.tts_streaming` is set, yields it piece by piece, lazily (the work for a piece is done
    when it is asked for). `timer` measures each call's compute time; tests pass a fake clock that
    the stub models advance. The output is at `output_sample_rate` (default: the TTS's own rate).
    """
    config = config or LiveConfig()
    if config.gpu_contention not in GPU_CONTENTION:
        raise ValueError(f"gpu_contention must be one of {GPU_CONTENTION}, not '{config.gpu_contention}'.")
    streaming = config.tts_streaming and synthesize_stream is not None
    pieces = synthesize_stream if streaming else (lambda text: _whole(synthesize, text))
    sim = _Simulation(wav, asr, translate, pieces, config, sample_rate, timer)
    translated = sim.run()

    out_sr = output_sample_rate or next((t.sample_rate for t in translated if t.sample_rate), sample_rate)
    scheduler = ConstantDelayScheduler(
        config.delay_s, config.max_speedup, config.min_gap_s,
        config.stream_rtf, config.stream_chunk_s, config.seconds_per_char,
    )
    schedule = scheduler.schedule([t for t in translated if len(t.audio)])
    input_seconds = len(wav) / sample_rate
    return LiveRun(
        config=config,
        input_seconds=input_seconds,
        sample_rate=out_sr,
        output=render(schedule, input_seconds, out_sr),
        schedule=schedule,
        latency=latency_report(schedule, config.delay_s, on_time_s=config.on_time_s),
        compute=sim.compute,
        gpu_wait=sim.gpu_wait,
        tts_streaming=streaming,
        jobs=sim.jobs,
    )


def _whole(synthesize: Callable[[str], Piece], text: str) -> Iterator[Piece]:
    """Whole-unit synthesis as a stream of one piece."""
    yield synthesize(text)


@dataclass
class _Synthesis:
    """A unit on the TTS worker: its pieces so far and the generator that makes the rest."""

    unit: SourceUnit
    text: str
    translated_at: float
    mt_seconds: float
    pieces: Iterator[Piece]
    started_at: float
    next_due: float = 0.0
    spent: float = 0.0
    sample_rate: int = 0
    audio: list[np.ndarray] = field(default_factory=list)
    ready: list[float] = field(default_factory=list)

    def add(self, pcm: np.ndarray, sample_rate: int, now: float) -> None:
        pcm = np.asarray(pcm, dtype=np.float32)
        if len(pcm):
            self.audio.append(pcm)
            self.ready.append(now)
            self.sample_rate = sample_rate

    def finish(self, now: float) -> TranslatedUnit:
        audio = np.concatenate(self.audio) if self.audio else np.zeros(0, dtype=np.float32)
        return TranslatedUnit(
            unit=self.unit,
            translation=self.text,
            audio=audio,
            sample_rate=self.sample_rate,
            ready_at=self.ready[0] if self.ready else now,
            translated_at=self.translated_at,
            tts_started_at=self.started_at,
            mt_seconds=self.mt_seconds,
            tts_seconds=self.spent,
            chunk_ready=list(self.ready),
            chunk_seconds=[len(a) / self.sample_rate for a in self.audio],
        )


class _Simulation:
    def __init__(self, wav, asr, translate, pieces, config: LiveConfig, sample_rate: int, timer):
        self.wav, self.asr, self.translate, self.pieces = wav, asr, translate, pieces
        self.config, self.sample_rate, self.timer = config, sample_rate, timer
        self.segmenter = ClauseSegmenter(config.pause_s, config.max_unit_s, config.min_unit_s, config.hard_max_unit_s)
        self.chunk = max(1, int(round(config.chunk_s * sample_rate)))
        self.pushes = -(-len(wav) // self.chunk)  # then one flush
        self.next_push = 0
        self.free = dict.fromkeys(STAGES, 0.0)
        self.gpu_free = 0.0
        self.compute = dict.fromkeys(STAGES, 0.0)
        self.gpu_wait = dict.fromkeys(STAGES, 0.0)
        self.jobs: list[Job] = []
        self.released: deque[SourceUnit] = deque()
        self.to_speak: deque[tuple[SourceUnit, str, float, float]] = deque()
        self.synthesis: _Synthesis | None = None
        self.translated: list[TranslatedUnit] = []

    def run(self) -> list[TranslatedUnit]:
        while True:
            due = [(stage, t) for stage in STAGES if (t := self._due(stage)) is not None]
            if not due:
                return self.translated
            stage, t = min(due, key=lambda d: (self._start(*d), d[1]))
            start = self._start(stage, t)
            spent = getattr(self, "_" + stage)(start)
            end = start + spent
            self.free[stage] = end
            if self._on_gpu(stage):
                self.gpu_free = end
            self.compute[stage] += spent
            self.gpu_wait[stage] += start - t
            self.jobs.append(Job(stage, t, start, end))

    def _on_gpu(self, stage: str) -> bool:
        return self.config.gpu_contention == "serial" and stage in self.config.gpu_stages

    def _start(self, stage: str, due: float) -> float:
        return max(due, self.gpu_free) if self._on_gpu(stage) else due

    def _due(self, stage: str) -> float | None:
        """When `stage`'s next call could start, or None if it has nothing to do."""
        if stage == "asr":
            if self.next_push > self.pushes:
                return None
            arrival = min((self.next_push + 1) * self.chunk, len(self.wav)) / self.sample_rate
            return max(arrival, self.free["asr"])
        if stage == "mt":
            return max(self.released[0].released_at, self.free["mt"]) if self.released else None
        if self.synthesis is not None:
            return self.synthesis.next_due
        return max(self.to_speak[0][2], self.free["tts"]) if self.to_speak else None

    def _timed(self, fn, *args):
        t0 = self.timer()
        result = fn(*args)
        return result, self.timer() - t0

    def _asr(self, start: float) -> float:
        if self.next_push < self.pushes:
            i = self.next_push * self.chunk
            update, spent = self._timed(self.asr.push, self.wav[i : i + self.chunk])
            units = self.segmenter.push(update.words, start + spent, update.utterance_end)
        else:
            update, spent = self._timed(self.asr.flush)
            units = self.segmenter.push(update.words, start + spent, update.utterance_end)
            units += self.segmenter.flush(start + spent)
        self.next_push += 1
        self.released.extend(units)
        return spent

    def _mt(self, start: float) -> float:
        unit = self.released.popleft()
        texts, spent = self._timed(self.translate, [unit.text])
        text, now = texts[0].strip(), start + spent
        if text:
            self.to_speak.append((unit, text, now, spent))
        else:  # nothing to say
            self.translated.append(TranslatedUnit(unit, "", np.zeros(0, dtype=np.float32), 0, now, now, mt_seconds=spent))
        return spent

    def _tts(self, start: float) -> float:
        if self.synthesis is None:
            unit, text, translated_at, mt_seconds = self.to_speak.popleft()
            self.synthesis = _Synthesis(unit, text, translated_at, mt_seconds, iter(self.pieces(text)), start)
        synthesis = self.synthesis
        piece, spent = self._timed(next, synthesis.pieces, None)
        now = start + spent
        synthesis.spent += spent
        if piece is None:  # the stream has ended
            self.translated.append(synthesis.finish(now))
            self.synthesis = None
        else:
            synthesis.add(piece[0], piece[1], now)
            synthesis.next_due = now
        return spent


def side_by_side(source: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Stereo (n, 2): source on the left, translation on the right, padded to the same length."""
    n = max(len(source), len(translation))
    stereo = np.zeros((n, 2), dtype=np.float32)
    stereo[: len(source), 0] = source
    stereo[: len(translation), 1] = translation
    return stereo


def _unit_dict(s: ScheduledUnit) -> dict:
    t, u = s.unit, s.unit.unit
    r = _r
    return {
        "id": u.id,
        "source": u.text,
        "translation": t.translation,
        "reason": u.reason,
        "src_start": r(u.src_start),
        "src_end": r(u.src_end),
        "released_at": r(u.released_at),
        "translated_at": r(t.translated_at),
        "tts_started_at": r(t.tts_started_at),
        "ready_at": r(t.ready_at),  # first piece of audio
        "synthesized_at": r(t.synthesized_at),  # last piece
        "chunks": len(t.chunks()),
        "target_start": r(s.target_start),
        "start": r(s.start),
        "end": r(s.end),
        "deadline": r(s.deadline),
        "start_delay": r(s.start - u.src_start),
        "end_delay": r(s.end - u.src_end),
        "lateness": r(s.lateness),
        "speedup": r(s.speedup),
        "underruns": s.underruns,
        "stall_s": r(s.stall_s),
        "audio_seconds": r(t.audio_seconds),
        "mt_seconds": r(t.mt_seconds),
        "tts_seconds": r(t.tts_seconds),
    }


def _r(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None
