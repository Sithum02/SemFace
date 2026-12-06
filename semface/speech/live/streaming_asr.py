"""Streaming speech recognition: audio in 20 ms chunks, committed words out.

Whisper is not a streaming model, so the speech in progress is kept in a buffer and re-read every
`step_s`. The end of each reading is a guess (half-heard words come out wrong), so a word is
committed only once two readings in a row agree on it: LocalAgreement-2, from whisper_streaming
(Macháček et al., 2023). Once committed, a word is never changed, which is what lets the segmenter
release units for translation before the speaker has finished.

The approach follows StreamingTranscriber in LivePortrait-encodec/webrtc_conference/translator.py,
with one difference: there is no separate VAD. A pause is detected from Whisper's own word timings
(no word heard in the last `pause_s` of audio), and silence and noise are left to Whisper's
`vad_filter`. That costs one reading (`step_s`) of extra latency at the end of an utterance, and
keeps the transcriber testable without any model.

The recogniser is passed in (`WordRecognizer`), so tests can script what "Whisper" hears.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .segmenter import is_sentence_end
from .units import Word

if TYPE_CHECKING:
    from ..asr import WhisperASR

# recogniser(audio, start_s, prompt) -> words heard in `audio`, with times on the stream timeline
# (`start_s` is the stream time of audio[0]); `prompt` is recently committed text, for context.
WordRecognizer = Callable[[np.ndarray, float, str], list[Word]]


@dataclass
class ASRUpdate:
    words: list[Word] = field(default_factory=list)  # newly committed, in order
    utterance_end: bool = False  # the speaker has stopped (after these words or earlier ones)


class LocalAgreementTranscriber:
    def __init__(
        self,
        recognizer: WordRecognizer,
        sample_rate: int = 16_000,
        step_s: float = 1.0,
        pause_s: float = 0.8,
        min_read_s: float = 1.0,
        max_buffer_s: float = 25.0,
        prompt_chars: int = 200,
    ):
        self.recognizer = recognizer
        self.sample_rate = sample_rate
        self.step_s = step_s
        self.pause_s = pause_s
        self.min_read_s = min_read_s
        self.max_buffer_s = max_buffer_s
        self.prompt_chars = prompt_chars
        self.reads = 0
        self._chunks: list[np.ndarray] = []
        self._buffered = 0  # samples in _chunks
        self._buf_t0 = 0.0  # stream time of the first buffered sample
        self._since_read = 0.0
        self._hyp: list[Word] = []  # last reading past what is committed: the guess still to confirm
        self._tail: list[Word] = []  # last few committed words, to drop repeats in a re-reading
        self._committed_end = 0.0
        self._sentence_trim: float | None = None  # end of a committed, confirmed sentence
        self._open = False  # words heard since the last utterance end
        self._context = ""

    @property
    def stream_time(self) -> float:
        return self._buf_t0 + self._buffered / self.sample_rate

    def push(self, pcm: np.ndarray) -> ASRUpdate:
        """Feed mono float32 audio at `sample_rate`; returns what this made certain."""
        pcm = np.asarray(pcm, dtype=np.float32)
        self._chunks.append(pcm)
        self._buffered += len(pcm)
        self._since_read += len(pcm) / self.sample_rate
        if self._since_read >= self.step_s and self._buffered >= self.min_read_s * self.sample_rate:
            return self._read(final=False)
        return ASRUpdate()

    def flush(self) -> ASRUpdate:
        """End of stream: one last reading, and everything heard is committed."""
        if not self._buffered:
            return ASRUpdate(utterance_end=self._open)
        return self._read(final=True)

    def _audio(self) -> np.ndarray:
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)

    def _read(self, final: bool) -> ASRUpdate:
        self._since_read = 0.0
        self.reads += 1
        heard = self.recognizer(self._audio(), self._buf_t0, self._context[-self.prompt_chars :])
        now = self.stream_time

        # The buffer still holds committed words; drop them, by time and then by text.
        new = [w for w in heard if w.start > self._committed_end - 0.1]
        if new and self._tail and abs(new[0].start - self._committed_end) < 1.0:
            for n in range(min(5, len(new), len(self._tail)), 0, -1):
                if [w.key for w in self._tail[-n:]] == [w.key for w in new[:n]]:
                    new = new[n:]
                    break

        last_heard = max([w.end for w in new] + [self._committed_end])
        pause = (self._open or bool(new)) and now - last_heard >= self.pause_s
        if final or pause:
            # The speaker has stopped: this reading is as good as it will get.
            accepted, self._hyp = new, []
        else:
            k = 0
            while k < min(len(new), len(self._hyp)) and new[k].key == self._hyp[k].key:
                k += 1
            accepted, self._hyp = new[:k], new[k:]

        for i, w in enumerate(accepted):
            following = new[i + 1] if i + 1 < len(new) else None
            if following is not None:
                w.sentence_end = is_sentence_end(w.text, following.text)
            if w.sentence_end:
                # whisper_streaming's buffer trimming: the next reading starts at the new sentence.
                self._sentence_trim = w.end
        if accepted:
            self._tail = (self._tail + accepted)[-5:]
            self._committed_end = accepted[-1].end
            self._context = (self._context + " " + " ".join(w.text.strip() for w in accepted))[-400:]
            self._open = True

        update = ASRUpdate(words=accepted)
        if (final or pause) and self._open:
            update.utterance_end = True
            self._open = False
            self._sentence_trim = None
            # Keep a little of the silence: a word may be starting right at the end of the buffer.
            self._trim(now - min(0.5, self.pause_s))
        elif not new and not self._open:
            self._trim(now - min(0.5, self.pause_s))  # silence: do not re-read it forever
        elif self._sentence_trim is not None:
            self._trim(self._sentence_trim)
            self._sentence_trim = None
        elif self._buffered > self.max_buffer_s * self.sample_rate:
            self._trim(self._committed_end)
        return update

    def _trim(self, t: float) -> None:
        """Drop buffered audio before stream time `t`, never into a word still waiting to be confirmed."""
        if self._hyp:
            t = min(t, self._hyp[0].start - 0.05)
        n = int((t - self._buf_t0) * self.sample_rate)
        n = max(0, min(n, self._buffered))
        if n:
            audio = self._audio()
            self._chunks = [audio[n:]]
            self._buffered -= n
            self._buf_t0 += n / self.sample_rate


class WhisperWordRecognizer:
    """`WordRecognizer` backed by faster-whisper (`WhisperASR.transcribe_words`)."""

    def __init__(self, asr: "WhisperASR", language: str):
        self.asr = asr
        self.language = language

    def __call__(self, audio: np.ndarray, start_s: float, prompt: str) -> list[Word]:
        if len(audio) == 0:
            return []
        words = self.asr.transcribe_words(audio, language=self.language, prompt=prompt or None)
        return [Word(w.text, start_s + w.start, start_s + w.end) for w in words]
