"""Evaluation of the pipeline on FLEURS: every stage scored on the same clips.

    python -m semface.speech evaluate --from en --to es --limit 50

Metrics follow docs/01_research_speech_translation.md §11:

    ASR            WER and CER against the FLEURS transcript
    MT             BLEU and chrF against the FLEURS human translation, once from the ASR output (what
                   the pipeline really translates) and once from the correct transcript (MT alone)
    TTS            round-trip WER: Whisper re-transcribes the synthesized speech, compared with the
                   text the TTS was asked to say; ASR-BLEU: that transcript against the reference
                   translation, i.e. the quality of the whole cascade from speech in to speech out
    Voice cloning  cosine similarity of ECAPA-TDNN speaker embeddings, input vs output
    System         time and peak GPU memory per stage, real-time factors, output/input duration ratio

As in the pipeline, the models do not fit in 4 GB together, so each stage runs over the whole set and
frees its model before the next one loads (all ASR, then all MT, then all TTS, ...).
"""

import importlib.util
import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..asr import WhisperASR
from ..audio import ASR_SAMPLE_RATE, condition_reference, load_audio, save_audio, select_reference
from ..config import PipelineConfig
from ..languages import get_language
from ..mt import create_translator
from ..pipeline import join_with_gaps
from ..profiling import Profile, release_gpu_memory
from ..segments import group_sentences
from .fleurs import load_fleurs
from .metrics import bleu, character_error_rate, chrf, word_error_rate


@dataclass
class EvalConfig:
    source: str = "en"
    target: str = "es"
    split: str = "test"
    limit: int | None = 50
    sample_seed: int = 0  # which FLEURS sentences are drawn; fixed so every run uses the same clips
    tts: bool = True
    data_dir: Path = Path("data/fleurs")
    output_dir: Path | None = None
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    def default_output_dir(self) -> Path:
        n = self.limit or "all"
        system = f"{self.pipeline.mt.backend}_{self.pipeline.tts.mode}" if self.tts else f"{self.pipeline.mt.backend}_no-tts"
        if self.tts and self.pipeline.reference_condition:
            system += "_refcond"  # kept apart from the unconditioned baseline run
        return Path("outputs/eval") / f"fleurs_{self.source}-{self.target}_{self.split}_n{n}_{system}"


@dataclass
class ClipResult:
    id: int
    input_seconds: float
    reference_source: str
    reference_translation: str
    asr: str = ""
    translation: str = ""  # MT of the ASR output: what the pipeline says
    translation_from_gold: str = ""  # MT of the correct transcript
    output_path: str | None = None
    output_seconds: float | None = None
    round_trip: str | None = None  # Whisper's transcript of the synthesized speech
    speaker_similarity: float | None = None
    error: str | None = None


def evaluate_fleurs(config: EvalConfig) -> dict:
    """Run the evaluation and write `report.json` (summary + every clip) to the output directory."""
    cfg = config.pipeline
    source, target = get_language(config.source), get_language(config.target)
    if source.code == target.code:
        raise ValueError("Source and target language must differ.")
    _require(["jiwer", "sacrebleu"] + (["speechbrain"] if config.tts else []))
    if config.tts and getattr(target, {"qwen": "qwen_tts"}[cfg.tts.backend]) is None:
        raise ValueError(f"The '{cfg.tts.backend}' TTS backend cannot speak {target.name}.")
    output_dir = config.output_dir or config.default_output_dir()

    items = load_fleurs(source.code, target.code, config.split, config.limit, config.sample_seed, config.data_dir)
    clips = [ClipResult(it.id, it.seconds, it.source_text, it.reference_translation) for it in items]
    inputs = [load_audio(it.audio_path, ASR_SAMPLE_RATE) for it in items]
    profile = Profile()

    with profile.stage("asr load"):
        asr = WhisperASR(cfg.asr)
    with profile.stage("asr"):
        transcripts = [asr.transcribe(wav, language=source.code) for wav in inputs]
    asr.close()
    del asr
    release_gpu_memory()

    sentences = [[s.text for s in group_sentences(t.segments, cfg.sentence_max_seconds)] for t in transcripts]
    for clip, transcript in zip(clips, transcripts):
        clip.asr = transcript.text

    with profile.stage("mt load"):
        translator = create_translator(cfg.mt, source.code, target.code)
    with profile.stage("mt"):
        flat = translator.translate_batch([s for group in sentences for s in group], source.code, target.code)
    with profile.stage("mt (gold)"):
        gold = translator.translate_batch([c.reference_source for c in clips], source.code, target.code)
    translator.close()
    del translator
    release_gpu_memory()

    translations = _unflatten(flat, [len(group) for group in sentences])
    for clip, texts, gold_text in zip(clips, translations, gold):
        clip.translation = " ".join(texts)
        clip.translation_from_gold = gold_text

    if config.tts:
        _synthesize(config, items, clips, transcripts, translations, output_dir, profile)
        _score_outputs(config, clips, inputs, profile)

    report = {
        "summary": summarize(clips, profile, target.code),
        "stages": [
            {"name": s.name, "seconds": round(s.seconds, 3), "peak_gpu_mb": s.peak_gpu_mb} for s in profile.stages
        ],
        "clips": [asdict(c) for c in clips],
        "config": asdict(config),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    report["path"] = str(report_path)
    return report


def _synthesize(config, items, clips, transcripts, translations, output_dir, profile) -> None:
    """Speak each clip's translation in that clip's own voice, as the pipeline does for one file."""
    cfg = config.pipeline
    from ..tts import create_voice_cloner

    references = [load_audio(it.audio_path, cfg.reference_sample_rate) for it in items]
    with profile.stage("tts load"):
        cloner = create_voice_cloner(cfg.tts)
    with profile.stage("tts"):
        for item, clip, transcript, texts, wav in zip(items, clips, transcripts, translations, references):
            if not texts:
                clip.error = "no speech detected"
                continue
            try:
                reference = select_reference(
                    wav, cfg.reference_sample_rate, transcript.segments,
                    cfg.reference_min_seconds, cfg.reference_max_seconds,
                )
            except ValueError as e:
                clip.error = str(e)
                continue
            if cfg.reference_condition:
                reference = condition_reference(reference)
            cloner.set_voice(reference)
            pieces, sample_rate = cloner.synthesize(texts, config.target)
            output = join_with_gaps(pieces, sample_rate, cfg.sentence_gap_seconds)
            clip.output_path = str(save_audio(output_dir / f"{item.id}.wav", output, sample_rate))
            clip.output_seconds = len(output) / sample_rate
    cloner.close()
    del cloner
    release_gpu_memory()


def _score_outputs(config, clips, inputs, profile) -> None:
    """Re-transcribe the synthesized speech, then compare its voice with the input's."""
    from .speaker import SpeakerEncoder, cosine_similarity

    done = [(clip, wav, load_audio(clip.output_path, ASR_SAMPLE_RATE)) for clip, wav in zip(clips, inputs) if clip.output_path]
    if not done:
        return

    with profile.stage("re-asr load"):
        asr = WhisperASR(config.pipeline.asr)
    with profile.stage("re-asr"):
        for clip, _, output in done:
            clip.round_trip = asr.transcribe(output, language=config.target).text
    asr.close()
    del asr
    release_gpu_memory()

    with profile.stage("speaker load"):
        encoder = SpeakerEncoder(config.pipeline.asr.device)
    with profile.stage("speaker"):
        for clip, wav, output in done:
            clip.speaker_similarity = cosine_similarity(encoder.embed(wav), encoder.embed(output))
    encoder.close()
    del encoder
    release_gpu_memory()


def summarize(clips: list[ClipResult], profile: Profile, target: str) -> dict:
    seconds = {s.name: s.seconds for s in profile.stages}
    input_seconds = sum(c.input_seconds for c in clips)
    summary = {
        "clips": len(clips),
        "input_seconds": round(input_seconds, 1),
        "asr": {
            "wer": _r(word_error_rate([c.reference_source for c in clips], [c.asr for c in clips])),
            "cer": _r(character_error_rate([c.reference_source for c in clips], [c.asr for c in clips])),
            "rtf": _r(seconds["asr"] / input_seconds, 3),
        },
        "mt": {
            "bleu": _r(bleu([c.translation for c in clips], [c.reference_translation for c in clips], target)),
            "chrf": _r(chrf([c.translation for c in clips], [c.reference_translation for c in clips])),
            "bleu_from_gold": _r(bleu([c.translation_from_gold for c in clips], [c.reference_translation for c in clips], target)),
            "chrf_from_gold": _r(chrf([c.translation_from_gold for c in clips], [c.reference_translation for c in clips])),
            "seconds_per_clip": _r(seconds["mt"] / len(clips), 3),
        },
    }

    done = [c for c in clips if c.round_trip is not None]
    if done:
        output_seconds = sum(c.output_seconds for c in done)
        similarities = [c.speaker_similarity for c in done]
        summary["tts"] = {
            "clips": len(done),
            "failed": len(clips) - len(done),
            "round_trip_wer": _r(word_error_rate([c.translation for c in done], [c.round_trip for c in done])),
            "round_trip_cer": _r(character_error_rate([c.translation for c in done], [c.round_trip for c in done])),
            "asr_bleu": _r(bleu([c.round_trip for c in done], [c.reference_translation for c in done], target)),
            "speaker_similarity_mean": _r(statistics.mean(similarities), 3),
            "speaker_similarity_std": _r(statistics.pstdev(similarities), 3),
            "duration_ratio": _r(output_seconds / sum(c.input_seconds for c in done), 2),
            "rtf": _r(seconds["tts"] / output_seconds, 2),
        }
    return summary


def format_summary(summary: dict) -> str:
    asr, mt = summary["asr"], summary["mt"]
    lines = [
        f"{summary['clips']} clips, {summary['input_seconds']} s of input audio",
        f"ASR   WER {asr['wer']}%   CER {asr['cer']}%   RTF {asr['rtf']}",
        f"MT    BLEU {mt['bleu']}   chrF {mt['chrf']}   (from correct transcript: BLEU {mt['bleu_from_gold']}, "
        f"chrF {mt['chrf_from_gold']})",
    ]
    if "tts" in summary:
        tts = summary["tts"]
        lines += [
            f"TTS   round-trip WER {tts['round_trip_wer']}%   ASR-BLEU {tts['asr_bleu']}   RTF {tts['rtf']}   "
            f"duration ratio {tts['duration_ratio']}   ({tts['clips']} clips, {tts['failed']} failed)",
            f"Voice speaker similarity {tts['speaker_similarity_mean']} ± {tts['speaker_similarity_std']}",
        ]
    return "\n".join(lines)


def _unflatten(flat: list[str], sizes: list[int]) -> list[list[str]]:
    out, i = [], 0
    for n in sizes:
        out.append(flat[i : i + n])
        i += n
    return out


def _r(value: float, digits: int = 2) -> float:
    return round(value, digits)


def _require(modules: list[str]) -> None:
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(f"Evaluation needs {', '.join(missing)}. Install with: pip install -e \".[eval]\"")
