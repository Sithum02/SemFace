"""Automatic speech recognition with faster-whisper (Whisper on CTranslate2)."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch  # noqa: F401  On Windows, importing torch first loads the cuBLAS/cuDNN DLLs CTranslate2 needs.

from .config import ASRConfig
from .segments import TimedText


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    duration: float
    segments: list[TimedText] = field(default_factory=list)


class WhisperASR:
    def __init__(self, config: ASRConfig | None = None):
        from faster_whisper import WhisperModel

        self.config = config or ASRConfig()
        device, index = self.config.device, self.config.device_index
        if device.startswith("cuda:"):  # "cuda:N" is accepted too, as in the other configs
            device, index = "cuda", int(device.split(":", 1)[1])
        self.model = WhisperModel(
            self.config.model,
            device=device,
            device_index=index,
            compute_type=self.config.compute_type,
        )

    def transcribe(self, audio: str | Path | np.ndarray, language: str | None = None) -> Transcript:
        """Transcribe a file path or 16 kHz mono float32 array. `language=None` auto-detects it (~0.5 s slower)."""
        if isinstance(audio, Path):
            audio = str(audio)
        segments, info = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
        )
        # `segments` is a lazy generator: decoding actually happens while iterating here.
        timed = [TimedText(s.start, s.end, s.text.strip()) for s in segments]
        return Transcript(
            text=" ".join(t.text for t in timed),
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
            segments=timed,
        )

    def transcribe_words(self, audio: np.ndarray, language: str, prompt: str | None = None) -> list[TimedText]:
        """Each word with its own timestamps, for the streaming transcriber (live/streaming_asr.py).

        The same speech is re-read many times as it grows, so each reading stands alone
        (`condition_on_previous_text=False`, greedy temperature 0) and recently committed text is
        given as `prompt` instead. Segments Whisper itself rates as probably not speech are dropped:
        short buffers of breath or noise otherwise come back as invented words. Thresholds follow
        LivePortrait-encodec/webrtc_conference/translator.py.
        """
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.config.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            word_timestamps=True,
            initial_prompt=prompt,
            vad_filter=self.config.vad_filter,
        )
        words: list[TimedText] = []
        for s in segments:
            if (s.no_speech_prob > 0.6 and s.avg_logprob < -0.7) or s.avg_logprob < -1.2 or s.compression_ratio > 2.4:
                continue
            words.extend(_join_parts([(w.start, w.end, w.word) for w in s.words or ()], language))
        return words

    def language_probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """Which language 16 kHz audio sounds like, by Whisper's own guess (one pass of its encoder)."""
        return dict(self.model.detect_language(audio)[2])

    def close(self):
        del self.model


_NO_SPACES = {"zh", "ja", "yue", "th", "lo", "my"}


def _join_parts(parts: list[tuple[float, float, str]], language: str) -> list[TimedText]:
    """faster-whisper's word pieces as whole words. It starts a new piece at an apostrophe or a hyphen, without a
    leading space: " l" + "'USOC", " ville" + "-état". Joined with spaces later, those reached the translator as
    "l 'USOC" (10 Dec: every French elision)."""
    words: list[TimedText] = []
    for start, end, text in parts:
        piece = text.strip()
        if not piece:
            continue
        if words and not text[:1].isspace() and language not in _NO_SPACES:
            words[-1] = TimedText(words[-1].start, end, words[-1].text + piece)
        else:
            words.append(TimedText(start, end, piece))
    return words
