"""End-to-end pipeline: speech clip in one language -> same voice speaking another language.

    input ─► ASR ─► sentences ─► MT ─► translations ─► voice-cloning TTS ─► output
                                                             ▲
                                     voice reference cut from the input

Models are loaded one at a time and freed after use, because together they do not fit in 4 GB VRAM.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .asr import WhisperASR
from .audio import ASR_SAMPLE_RATE, VoiceReference, condition_reference, load_audio, save_audio, select_reference
from .config import PipelineConfig
from .languages import get_language, tts_languages
from .mt import create_translator
from .profiling import Profile, release_gpu_memory
from .segments import TimedText, group_sentences
from .tts import create_voice_cloner


@dataclass
class TranslationResult:
    input_path: Path
    output_path: Path
    source_language: str
    target_language: str
    sentences: list[TimedText]
    translations: list[str]
    reference: VoiceReference
    output_seconds: float
    profile: Profile
    config: PipelineConfig

    def to_dict(self) -> dict:
        return {
            "input": str(self.input_path),
            "output": str(self.output_path),
            "source_language": self.source_language,
            "target_language": self.target_language,
            "output_seconds": round(self.output_seconds, 2),
            "voice_reference": {"text": self.reference.text, "seconds": round(self.reference.duration, 2)},
            "sentences": [
                {"start": round(s.start, 2), "end": round(s.end, 2), "source": s.text, "translation": t}
                for s, t in zip(self.sentences, self.translations)
            ],
            "stages": [
                {"name": s.name, "seconds": round(s.seconds, 3), "peak_gpu_mb": s.peak_gpu_mb}
                for s in self.profile.stages
            ],
            "config": asdict(self.config),
        }


class SpeechTranslationPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()

    def run(
        self,
        input_path: str | Path,
        source_language: str,
        target_language: str,
        output_path: str | Path,
    ) -> TranslationResult:
        cfg = self.config
        input_path, output_path = Path(input_path), Path(output_path)
        source = get_language(source_language)
        target = get_language(target_language)
        if getattr(target, {"qwen": "qwen_tts"}[cfg.tts.backend]) is None:
            raise ValueError(
                f"The '{cfg.tts.backend}' TTS backend cannot speak {target.name}. "
                f"Supported targets: {', '.join(tts_languages(cfg.tts.backend))}"
            )
        profile = Profile()

        wav = load_audio(input_path, ASR_SAMPLE_RATE)
        with profile.stage("asr load"):
            asr = WhisperASR(cfg.asr)
        with profile.stage("asr"):
            transcript = asr.transcribe(wav, language=source.code)
        asr.close()
        del asr
        release_gpu_memory()

        if not transcript.segments:
            raise ValueError(f"No speech detected in {input_path}.")
        sentences = group_sentences(transcript.segments, cfg.sentence_max_seconds)
        source_texts = [s.text for s in sentences]

        if source.code == target.code:
            translations = source_texts
        else:
            with profile.stage("mt load"):
                translator = create_translator(cfg.mt, source.code, target.code)
            with profile.stage("mt"):
                translations = translator.translate_batch(source_texts, source.code, target.code)
            translator.close()
            del translator
            release_gpu_memory()

        reference_wav = load_audio(input_path, cfg.reference_sample_rate)
        reference = select_reference(
            reference_wav,
            cfg.reference_sample_rate,
            transcript.segments,
            cfg.reference_min_seconds,
            cfg.reference_max_seconds,
        )
        if cfg.reference_condition:
            reference = condition_reference(reference)

        with profile.stage("tts load"):
            cloner = create_voice_cloner(cfg.tts)
        with profile.stage("tts"):
            cloner.set_voice(reference)
            pieces, sample_rate = cloner.synthesize(translations, target.code)
        cloner.close()
        del cloner
        release_gpu_memory()

        output = join_with_gaps(pieces, sample_rate, cfg.sentence_gap_seconds)
        save_audio(output_path, output, sample_rate)

        return TranslationResult(
            input_path=input_path,
            output_path=output_path,
            source_language=source.code,
            target_language=target.code,
            sentences=sentences,
            translations=translations,
            reference=reference,
            output_seconds=len(output) / sample_rate,
            profile=profile,
            config=cfg,
        )


def join_with_gaps(pieces: list[np.ndarray], sample_rate: int, gap_seconds: float) -> np.ndarray:
    gap = np.zeros(int(gap_seconds * sample_rate), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i, piece in enumerate(pieces):
        if i:
            parts.append(gap)
        parts.append(piece.astype(np.float32))
    return np.concatenate(parts)
