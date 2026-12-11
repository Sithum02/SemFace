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

Rules that keep words from being lost (10 Dec: on FLEURS English the relay's live transcript had 25 %
WER where Whisper on each whole sentence has 5 %, mostly deletions; train/audio/asr_stream_eval.py):
  * The prompt holds only committed text whose audio has left the buffer, as in whisper_streaming.
    Committed words still in the buffer are re-read; given as prompt too, Whisper skips them and
    stamps the next word from the buffer's start, so the already-committed filter dropped it.
  * Committed words are found in a new reading by their text, and only failing that by time. Whisper
    stretches a half-heard last word to the end of the buffer; once that word was committed, the
    words really spoken inside the stretched time looked already committed and were dropped.
  * A word touching the end of the buffer is held back until a reading hears past it.
  * The "..." Whisper writes where the audio breaks off is removed: it is not punctuation, and as a
    sentence end it trimmed the buffer in mid-sentence.
  * A pause also needs quiet audio (`silence`, e.g. `silero_silence`, or else an energy rule): Whisper
    often writes nothing for a hard word still being spoken. If the audio never gets quiet (noise) the
    pause is taken anyway after `pause_s + loud_pause_extra_s`.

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
        quiet_db: float | None = 30.0,
        loud_pause_extra_s: float = 1.0,
        prompt_in_buffer: bool = False,
        anchor_text: bool = True,
        edge_s: float = 0.15,
        silence: Callable[[np.ndarray], float] | None = None,
        agree: int = 2,
        trim_min_s: float = 0.0,
        idle_keep_s: float = 0.5,
    ):
        self.recognizer = recognizer
        self.sample_rate = sample_rate
        self.step_s = step_s
        self.pause_s = pause_s
        self.min_read_s = min_read_s
        self.max_buffer_s = max_buffer_s
        self.prompt_chars = prompt_chars
        self.quiet_db = quiet_db  # None: a pause is Whisper's silence alone (the old rule)
        self.loud_pause_extra_s = loud_pause_extra_s
        self.prompt_in_buffer = prompt_in_buffer  # True: the old prompt (all recent committed text)
        self.anchor_text = anchor_text  # False: committed words are found by time alone (the old rule)
        self.edge_s = edge_s  # hold back a last word ending this close to the buffer's end (0: never)
        self.silence = silence  # 16 kHz audio -> seconds without speech at its end; None: the energy rule
        self.agree = agree  # readings in a row that must agree on a word before it is committed
        self.trim_min_s = trim_min_s  # at a sentence end, drop the sentence's audio only from a buffer this long
        # Audio kept while nothing is heard. With 0.5 s, Whisper never saw more than ~1 s before speech was
        # recognised; in noise it needs more than that to hear the first word, so the speech was thrown away.
        self.idle_keep_s = idle_keep_s
        self.reads = 0
        self._chunks: list[np.ndarray] = []
        self._buffered = 0  # samples in _chunks
        self._buf_t0 = 0.0  # stream time of the first buffered sample
        self._since_read = 0.0
        # the last `agree - 1` readings past what is committed: the guess still to confirm
        self._hyps: list[list[Word]] = []
        self._tail: list[Word] = []  # last few committed words, to drop repeats in a re-reading
        self._committed_end = 0.0
        self._sentence_trim: float | None = None  # end of a committed, confirmed sentence
        self._open = False  # words heard since the last utterance end
        self._done: list[tuple[str, float]] = []  # recently committed words: (text, end time)

    @property
    def stream_time(self) -> float:
        return self._buf_t0 + self._buffered / self.sample_rate

    @property
    def quiet_until(self) -> float:
        """Stream time up to which no word waits to be committed (a word just begun may not be heard yet: 0.3 s)."""
        waiting = [h[0].start for h in self._hyps if h]
        return min(waiting) if waiting else self.stream_time - self._since_read - 0.3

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
        heard = self.recognizer(self._audio(), self._buf_t0, self._prompt())
        now = self.stream_time

        for w in heard:
            w.text = _without_ellipsis(w.text)
        new = self._uncommitted([w for w in heard if w.key])

        last_heard = max([w.end for w in new] + [self._committed_end])
        silent_for = now - last_heard
        pause = (self._open or bool(new)) and silent_for >= self.pause_s
        if pause and self.quiet_db is not None and silent_for < self.pause_s + self.loud_pause_extra_s:
            pause = self._is_quiet()
        if final or pause:
            # The speaker has stopped: this reading is as good as it will get.
            accepted, self._hyps = new, []
        else:
            k = 0
            if len(self._hyps) >= self.agree - 1:
                while k < len(new) and all(k < len(h) and h[k].key == new[k].key for h in self._hyps):
                    k += 1
            if k and k == len(new) and now - new[-1].end < self.edge_s:
                k -= 1  # half-heard: its text may change, and its end time is the buffer's, not the word's
            accepted = new[:k]
            self._hyps = [h[k:] for h in [*self._hyps, new]][-(self.agree - 1) :]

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
            self._done = (self._done + [(w.text.strip(), w.end) for w in accepted])[-100:]
            self._open = True

        update = ASRUpdate(words=accepted)
        if (final or pause) and self._open:
            update.utterance_end = True
            self._open = False
            self._sentence_trim = None
            # Keep a little of the silence: a word may be starting right at the end of the buffer.
            self._trim(now - min(0.5, self.pause_s))
        elif not new and not self._open:
            self._trim(now - max(self.idle_keep_s, min(0.5, self.pause_s)))  # silence: do not re-read it forever
        elif self._sentence_trim is not None and self._buffered >= self.trim_min_s * self.sample_rate:
            self._trim(self._sentence_trim)
            self._sentence_trim = None
        elif self._buffered > self.max_buffer_s * self.sample_rate:
            self._trim(self._committed_end)
        return update

    def _prompt(self) -> str:
        """Recently committed text, for context: only words whose audio is no longer in the buffer."""
        words = [t for t, end in self._done if self.prompt_in_buffer or end <= self._buf_t0 + 0.05]
        return " ".join(words)[-self.prompt_chars :] if self.prompt_chars else ""

    def _uncommitted(self, heard: list[Word]) -> list[Word]:
        """The words of a reading that come after everything committed."""
        if self.anchor_text and self._tail:
            # The longest run of the last committed words in this reading, where they were committed
            # (by start time: a last word's end time is unreliable).
            last = self._tail[-1]
            for n in range(min(5, len(heard), len(self._tail)), 0, -1):
                keys = [w.key for w in self._tail[-n:]]
                at = [j for j in range(n, len(heard) + 1)
                      if [w.key for w in heard[j - n : j]] == keys and abs(heard[j - 1].start - last.start) < 0.5]
                if at:
                    j = min(at, key=lambda j: abs(heard[j - 1].start - last.start))
                    return heard[j:]
        new = [w for w in heard if w.start > self._committed_end - 0.1]
        if new and self._tail and abs(new[0].start - self._committed_end) < 1.0:
            for n in range(min(5, len(new), len(self._tail)), 0, -1):
                if [w.key for w in self._tail[-n:]] == [w.key for w in new[:n]]:
                    return new[n:]
        return new

    def _is_quiet(self) -> bool:
        """No speech in the last `pause_s` of the buffer."""
        audio = self._audio()
        if self.silence is not None:
            recent = audio[-int((self.pause_s + 1.5) * self.sample_rate) :]
            return self.silence(recent) >= self.pause_s - 0.1
        # Energy: no 20 ms frame within `quiet_db` of the buffer's loudest (or all below -70 dBFS).
        hop = self.sample_rate // 50
        n = len(audio) // hop
        if n == 0:
            return True
        frames = audio[len(audio) - n * hop :].reshape(n, hop).astype(np.float64)
        level = 10 * np.log10(np.mean(frames * frames, axis=1) + 1e-12)
        tail = level[-max(1, int(round(self.pause_s * 50))) :]
        return bool(tail.max() < max(level.max() - self.quiet_db, -70.0))

    def _trim(self, t: float) -> None:
        """Drop buffered audio before stream time `t`, never into a word still waiting to be confirmed."""
        if self._hyps and self._hyps[-1]:
            t = min(t, self._hyps[-1][0].start - 0.05)
        n = int((t - self._buf_t0) * self.sample_rate)
        n = max(0, min(n, self._buffered))
        if n:
            audio = self._audio()
            self._chunks = [audio[n:]]
            self._buffered -= n
            self._buf_t0 += n / self.sample_rate


def _without_ellipsis(text: str) -> str:
    t = text.strip()
    while t.endswith(("...", "…")):
        t = t.removesuffix("…").rstrip(".")
    return t


def silero_silence(audio: np.ndarray) -> float:
    """Seconds without speech at the end of 16 kHz audio, by the Silero VAD that ships with faster-whisper."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0))
    return (len(audio) - (speech[-1]["end"] if speech else 0)) / 16_000


class WhisperWordRecognizer:
    """`WordRecognizer` backed by faster-whisper (`WhisperASR.transcribe_words`)."""

    def __init__(self, asr: "WhisperASR", language: str, lid=None):
        self.asr = asr
        self.language = language
        self.lid = lid  # a second opinion on the language (semface/speech/lid.py), or None
        self.last_audio = np.zeros(0, np.float32)  # the audio of the last reading

    def language_probabilities(self) -> dict[str, float]:
        """Which language the last reading's audio sounds like, to Whisper."""
        return self.asr.language_probabilities(self.last_audio) if len(self.last_audio) else {}

    def language_id(self) -> dict[str, float]:
        """The same, to the language identifier ({} without one)."""
        return self.lid.probabilities(self.last_audio) if self.lid is not None and len(self.last_audio) else {}

    def __call__(self, audio: np.ndarray, start_s: float, prompt: str) -> list[Word]:
        self.last_audio = audio
        if len(audio) == 0:
            return []
        words = self.asr.transcribe_words(audio, language=self.language, prompt=prompt or None)
        return [Word(w.text, start_s + w.start, start_s + w.end) for w in words]
