"""Scripted stand-ins for the models, to run the live pipeline without a GPU (tests, dry runs).

The recogniser "hears" a fixed script of timed words, but only as much of it as is in the audio it is
given, and it gets a half-heard word at the end of its buffer wrong, as Whisper does, so the
LocalAgreement logic is exercised for real. Each stand-in can charge a compute cost to a `FakeClock`,
which `simulate` then measures instead of the wall clock: slow models without slow tests.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .units import Word


@dataclass
class FakeClock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def script_words(text: str, start: float, word_s: float = 0.3, gap_s: float = 0.05) -> list[Word]:
    """Timed words for `text`, one every `word_s + gap_s` seconds from `start`."""
    out = []
    for i, w in enumerate(text.split()):
        t = start + i * (word_s + gap_s)
        out.append(Word(w, round(t, 6), round(t + word_s, 6)))
    return out


def script_audio(words: list[Word], seconds: float, sample_rate: int = 16_000, seed: int = 0) -> np.ndarray:
    """Noise where the script has words, silence elsewhere."""
    rng = np.random.default_rng(seed)
    wav = np.zeros(int(seconds * sample_rate), dtype=np.float32)
    for w in words:
        a, b = int(w.start * sample_rate), int(w.end * sample_rate)
        wav[a:b] = 0.1 * rng.standard_normal(len(wav[a:b])).astype(np.float32)
    return wav


class ScriptedRecognizer:
    """A `WordRecognizer` that returns the scripted words inside the audio it is given."""

    def __init__(self, script: list[Word], sample_rate: int = 16_000, clock: FakeClock | None = None,
                 cost_s: float = 0.0):
        self.script = script
        self.sample_rate = sample_rate
        self.clock = clock
        self.cost_s = cost_s
        self.calls = 0

    def __call__(self, audio: np.ndarray, start_s: float, prompt: str) -> list[Word]:
        self.calls += 1
        if self.clock is not None:
            self.clock.advance(self.cost_s)
        end_s = start_s + len(audio) / self.sample_rate
        out = []
        for w in self.script:
            if w.start < start_s - 0.02 or w.start >= end_s - 0.05:
                continue
            if w.end > end_s:  # only partly heard: a wrong guess
                out.append(Word(w.text[: max(1, len(w.text) // 2)] + "-", w.start, end_s))
            else:
                out.append(Word(w.text, w.start, w.end))
        return out


class StubTranslator:
    """Returns each text unchanged (so word counts match), charging `cost_s` per call."""

    def __init__(self, clock: FakeClock | None = None, cost_s: float = 0.0):
        self.clock = clock
        self.cost_s = cost_s

    def __call__(self, texts: list[str]) -> list[str]:
        if self.clock is not None:
            self.clock.advance(self.cost_s)
        return list(texts)


class StubSynthesizer:
    """A tone `seconds_per_word` long per word, charging `cost_s` per call.

    `stream` yields it one word per piece, charging `first_cost_s` for the first piece and
    `piece_cost_s` for each later one (or the costs in `piece_costs`, in order, if given): a TTS that
    starts quickly and then generates at `piece_cost_s / seconds_per_word` times real time.
    """

    def __init__(self, sample_rate: int = 16_000, seconds_per_word: float = 0.33,
                 clock: FakeClock | None = None, cost_s: float = 0.0,
                 first_cost_s: float = 0.0, piece_cost_s: float = 0.0, piece_costs: list[float] | None = None):
        self.sample_rate = sample_rate
        self.seconds_per_word = seconds_per_word
        self.clock = clock
        self.cost_s = cost_s
        self.first_cost_s = first_cost_s
        self.piece_cost_s = piece_cost_s
        self.piece_costs = piece_costs

    def __call__(self, text: str) -> tuple[np.ndarray, int]:
        self._charge(self.cost_s)
        return self._tone(len(text.split())), self.sample_rate

    def stream(self, text: str) -> Iterator[tuple[np.ndarray, int]]:
        for i in range(len(text.split())):
            if self.piece_costs is not None:
                self._charge(self.piece_costs[min(i, len(self.piece_costs) - 1)])
            else:
                self._charge(self.first_cost_s if i == 0 else self.piece_cost_s)
            yield self._tone(1), self.sample_rate

    def _charge(self, seconds: float) -> None:
        if self.clock is not None:
            self.clock.advance(seconds)

    def _tone(self, words: int) -> np.ndarray:
        n = int(words * self.seconds_per_word * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
