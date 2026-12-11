"""Model backends for the relay: what the worker threads hold.

Each backend is built inside its worker thread (see workers.py) and used only there.

  ASR  recognizer(language) -> WordRecognizer for LocalAgreement streaming; transcribe(...) for enrolment
  MT   translate(texts, source, target)
  TTS  make_voice(reference) -> voice; stream(text, language, voice) -> 24 kHz float32 pieces

The real ones wrap semface.speech (faster-whisper, NLLB-200, Qwen3-TTS with the CUDA-graph fast
path). The stand-ins at the bottom need no GPU and no downloads: they let the whole server, the
test client and the tests run on any machine (`--fake-models`).
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semface.speech.audio import VoiceReference
from semface.speech.live.units import Word
from semface.speech.segments import TimedText

log = logging.getLogger("semface.server.backends")

TTS_SAMPLE_RATE = 24_000


# ── real models ───────────────────────────────────────────────────────────────

class WhisperBackend:
    def __init__(self, model: str = "large-v3-turbo", device: str = "cuda:0", compute_type: str = "int8_float16",
                 beam_size: int = 1, lid_model: str = ""):
        from semface.speech.asr import WhisperASR
        from semface.speech.config import ASRConfig

        cpu = not device.startswith("cuda")
        cfg = ASRConfig(model=model, device="cpu" if cpu else device, beam_size=beam_size,
                        compute_type="int8" if cpu and compute_type.endswith("float16") else compute_type)
        self.asr = WhisperASR(cfg)
        self.lid = None
        if lid_model:  # same device and thread as Whisper: it runs once per released clause (~50 ms, 1.9 GB)
            from semface.speech.lid import MmsLanguageId

            self.lid = MmsLanguageId(lid_model, "cpu" if cpu else device)

    def recognizer(self, language: str):
        from semface.speech.live.streaming_asr import WhisperWordRecognizer

        return WhisperWordRecognizer(self.asr, language, self.lid)

    def transcribe(self, audio16: np.ndarray, language: str) -> list[TimedText]:
        return self.asr.transcribe(audio16, language=language).segments

    def warm_up(self, language: str = "en") -> None:
        self.asr.transcribe_words(np.zeros(16_000, np.float32), language=language)
        if self.lid is not None:
            self.lid.probabilities(np.zeros(16_000, np.float32))


class NllbBackend:
    """NLLB-200 (any-to-any). "nllb-ct2" = CTranslate2 (int8 on the CPU, int8_float16 on a GPU)."""

    def __init__(self, backend: str = "nllb-ct2", device: str = "cpu", beam: int = 1,
                 model: str = "facebook/nllb-200-distilled-600M", compute_type: str = "int8_float16"):
        from semface.speech.config import MTConfig
        from semface.speech.mt import create_translator

        if backend not in ("nllb", "nllb-ct2"):
            raise ValueError("the relay needs an any-to-any MT backend: nllb or nllb-ct2")
        gpu = device.startswith("cuda")
        cfg = MTConfig(backend=backend, model=model, num_beams=beam, device=device if gpu else "cpu",
                       ct2_device=device if gpu else "cpu", ct2_compute_type=compute_type if gpu else "int8")
        self.translator = create_translator(cfg, "en", "es")

    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        return self.translator.translate_batch(texts, source, target)

    def warm_up(self) -> None:
        self.translate(["Hello, can you hear me?"], "en", "es")


class QwenBackend:
    """Qwen3-TTS voice cloning; dtype "auto" = bfloat16 on Ampere+, float32 on Turing (see tts.resolve_dtype),
    there with the talker in float16 unless float16_talker is False."""

    streaming = True

    def __init__(self, device: str = "cuda:0", dtype: str = "auto", mode: str = "xvector",
                 model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base", max_new_tokens: int | None = None,
                 float16_talker: bool = True):
        from semface.speech.config import TTSConfig
        from semface.speech.tts import QwenVoiceCloner

        cfg = TTSConfig(model=model, device=device, dtype=dtype, mode=mode, max_new_tokens=max_new_tokens,
                        float16_talker=float16_talker)
        self.cloner = QwenVoiceCloner(cfg)
        self.sample_rate = self.cloner.sample_rate
        self.streaming = self.cloner.fast  # without the CUDA-graph path a unit comes as one piece
        log.info("%s on %s, dtype %s%s, fast path %s", model.split("/")[-1], self.cloner.device, self.cloner.dtype,
                 " (float16 talker)" if self.cloner.float16_talker else "", self.cloner.fast)

    def make_voice(self, reference: VoiceReference) -> Any:
        self.cloner.set_voice(reference)
        return self.cloner.export_voice()

    def stream(self, text: str, language: str, voice: Any) -> Iterator[np.ndarray]:
        self.cloner.use_voice(voice)
        yield from self.cloner.synthesize_stream(text, language)

    def warm_up(self) -> None:
        """Run once with a synthetic voice, so the first real clause pays no start-up costs."""
        sr = self.sample_rate
        t = np.arange(int(4 * sr)) / sr
        wav = (0.1 * np.sin(2 * np.pi * 140 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
        voice = self.make_voice(VoiceReference(wav, sr, "Hello there, this is a test."))
        for _ in self.stream("Hola, esto es una prueba.", "es", voice):
            pass


# ── stand-ins (no GPU, no downloads) ──────────────────────────────────────────

class EnergyASR:
    """Hears a 'word' in every stretch of loud audio, deterministically on the absolute 20 ms grid.

    A loud run is cut into words of at most `word_s`; each word is named after its start frame, so two
    readings of the same audio agree, as LocalAgreement needs. A word still running at the end of the
    buffer is half-heard and named differently, as Whisper guesses wrong at a buffer's end.
    """

    def __init__(self, threshold_db: float = -40.0, word_s: float = 0.4, gap_s: float = 0.12):
        self.threshold = 10 ** (threshold_db / 20)
        self.word_s, self.gap_s = word_s, gap_s

    def _runs(self, audio: np.ndarray, start_s: float, sr: int = 16_000) -> list[tuple[float, float, bool]]:
        hop = sr // 50
        first = int(np.ceil(start_s * 50 - 1e-9))
        offset = int(round((first / 50 - start_s) * sr))
        n = max(0, (len(audio) - offset) // hop)
        if n == 0:
            return []
        frames = audio[offset: offset + n * hop].reshape(n, hop)
        loud = np.flatnonzero(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) >= self.threshold)
        if loud.size == 0:
            return []
        max_gap = int(round(self.gap_s * 50))
        spans, s, p = [], int(loud[0]), int(loud[0])
        for k in loud[1:]:
            if k - p - 1 > max_gap:  # a real pause: close the run
                spans.append((s, p + 1))
                s = int(k)
            p = int(k)
        spans.append((s, p + 1))
        return [((first + a) / 50, (first + b) / 50, b >= n) for a, b in spans]

    def _words(self, audio: np.ndarray, start_s: float) -> list[Word]:
        out = []
        for a, b, at_end in self._runs(audio, start_s):
            t = a
            while t < b - 1e-6:
                e = min(b, t + self.word_s)
                last = e >= b - 1e-6
                half_heard = last and at_end
                out.append(Word(f"{'p' if half_heard else 'w'}{int(round(t * 50))}", round(t, 4), round(e, 4)))
                t = e
        return out

    def recognizer(self, language: str):
        return lambda audio, start_s, prompt: self._words(np.asarray(audio, np.float32), start_s)

    def transcribe(self, audio16: np.ndarray, language: str) -> list[TimedText]:
        return [TimedText(a, b, f"speech {a:.2f}") for a, b, _ in self._runs(np.asarray(audio16, np.float32), 0.0)]

    def warm_up(self, language: str = "en") -> None:
        pass


class StubTranslator:
    def translate(self, texts: list[str], source: str, target: str) -> list[str]:
        return [f"[{target}] {t}" for t in texts]

    def warm_up(self) -> None:
        pass


@dataclass
class StubTTS:
    """A voiced tone per word (pitch from the voice), streamed in `piece_s` pieces at `rtf` x real time."""

    seconds_per_word: float = 0.3
    piece_s: float = 0.32
    rtf: float = 0.0  # >0: sleep rtf * piece length per piece, to act like a real generator
    sample_rate: int = TTS_SAMPLE_RATE
    streaming: bool = True
    voices_made: list = field(default_factory=list)

    def make_voice(self, reference: VoiceReference) -> Any:
        self.voices_made.append(reference.duration)
        return {"pitch": 110.0 + 10.0 * (len(self.voices_made) % 5)}

    def stream(self, text: str, language: str, voice: Any) -> Iterator[np.ndarray]:
        sr = self.sample_rate
        words = max(1, len(text.split()))
        n = int(words * self.seconds_per_word * sr)
        t = np.arange(n) / sr
        syllables = 0.5 * (1 - np.cos(2 * np.pi * t / self.seconds_per_word))
        wav = (0.2 * syllables * np.sin(2 * np.pi * voice["pitch"] * t)).astype(np.float32)
        step = int(self.piece_s * sr)
        for i in range(0, n, step):
            if self.rtf > 0:
                time.sleep(self.rtf * self.piece_s)
            yield wav[i: i + step]

    def warm_up(self) -> None:
        pass
