"""The pieces of speech that move through the live pipeline.

All times are seconds. `start`/`end`/`src_*` are on the source timeline (0 = first sample of the
input stream); `released_at`/`ready_at` are when a stage finished with the piece, on the same clock,
so "ready 1.2 s after the speaker finished" is simply `ready_at - src_end`. Output times are on the
same timeline too, which is what lets source and translation be mixed or compared directly.
"""

from dataclasses import dataclass, field

import numpy as np

_STRIP = str.maketrans("", "", ".,!?;:\"'()[]…-¿¡。？！，")


@dataclass
class Word:
    text: str
    start: float
    end: float
    # Set by the transcriber when the word ends a sentence and more speech was heard after it.
    # At the very end of its audio Whisper writes a full stop whatever comes next, so punctuation
    # alone is not trusted.
    sentence_end: bool = False

    @property
    def key(self) -> str:
        """The word without case or punctuation, for comparing two readings of the same speech."""
        return self.text.strip().lower().translate(_STRIP)


@dataclass
class SourceUnit:
    """A clause or sentence of source speech, translated and spoken as one piece."""

    id: int
    text: str
    src_start: float
    src_end: float
    released_at: float  # when the segmenter committed it (no later word can change it)
    reason: str = ""  # why it was released: "sentence", "pause", "clause", "max", "flush"
    # Silence known to follow `src_end` at release time (the speaker paused). The scheduler may let the
    # translation run on into it instead of speeding it up.
    pause_after: float = 0.0
    words: list[Word] = field(default_factory=list)
    # Set when it was not said in the speaker's chosen language: the language it was heard in ("si", or "en" for a
    # Spanish speaker who spoke English). The relay then plays the speaker's own voice to whoever it suits.
    spoken: str = ""

    @property
    def duration(self) -> float:
        return self.src_end - self.src_start


@dataclass
class TranslatedUnit:
    unit: SourceUnit
    translation: str
    audio: np.ndarray  # float32 mono, natural speaking rate
    sample_rate: int
    ready_at: float  # when its audio exists and could start playing
    translated_at: float | None = None
    tts_started_at: float | None = None
    mt_seconds: float = 0.0
    tts_seconds: float = 0.0
    # Streamed synthesis: when each piece of `audio` was generated, and its length at natural speed.
    # Empty: the audio came whole, at `ready_at` (then `ready_at` is also when the first piece came).
    chunk_ready: list[float] = field(default_factory=list)
    chunk_seconds: list[float] = field(default_factory=list)

    @property
    def audio_seconds(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    def chunks(self) -> list[tuple[float, float]]:
        """(time generated, natural seconds) of each piece, in playing order."""
        if self.chunk_ready:
            return list(zip(self.chunk_ready, self.chunk_seconds))
        return [(self.ready_at, self.audio_seconds)]

    @property
    def synthesized_at(self) -> float:
        """When the last piece was generated."""
        return self.chunk_ready[-1] if self.chunk_ready else self.ready_at


@dataclass
class ScheduledUnit:
    """Where a translated unit is played on the output timeline."""

    unit: TranslatedUnit
    target_start: float  # src_start + D: where it should start
    start: float
    end: float
    deadline: float  # when it should be finished to keep the schedule
    speedup: float  # >= 1; played this many times faster than synthesized (pitch kept)
    lateness: float  # start - target_start, >= 0
    # Streamed audio: when each piece starts playing. A piece needed before it was generated holds
    # the playback until it is (an underrun); `stall_s` is the silence that adds inside the unit.
    chunk_starts: list[float] = field(default_factory=list)
    underruns: int = 0
    stall_s: float = 0.0

    @property
    def overrun(self) -> float:
        """How far it ran past its deadline (0 if it fitted)."""
        return max(0.0, self.end - self.deadline)
