"""The live simulation with the real models: faster-whisper, NLLB-200 and Qwen3-TTS.

    python -m semface.speech live-sim samples/me_en.wav --from en --to es --delay 5

Unlike the offline pipeline, all three models stay loaded for the whole run, as they would in a call.
They are placed to fit the RTX 2050's 4 GB: Whisper large-v3-turbo on the GPU (int8_float16, about
1.0 GB), NLLB-600M in CTranslate2 int8 on the CPU (`nllb-ct2`, about 1.1 s per sentence at beam 1),
and Qwen3-TTS on the GPU with the CUDA-graph fast path and its text embedding in CPU memory (about
3.2 GB at its peak in x-vector mode). All three together peaked at 4004 of 4096 MB in the feasibility
test, so x-vector mode is the default here: ICL mode's longer voice prompt needs more.

Before the stream starts, the voice reference is cut from the first `ENROLMENT_SECONDS` of the input
(the one-time enrolment at the start of a call) and every model is run once, so CUDA start-up costs
and CUDA-graph capture do not show up as lateness of the first unit. The stages that run on the GPU
are the ones whose calls contend for it in the simulation (`LiveConfig.gpu_stages`).
"""

import importlib.util
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from ..asr import WhisperASR
from ..audio import (
    ASR_SAMPLE_RATE, VoiceReference, condition_reference, load_audio, save_audio, select_reference,
)
from ..config import PipelineConfig
from ..languages import get_language, tts_languages
from ..mt import create_translator
from ..profiling import Profile
from ..tts import create_voice_cloner
from .latency import drift_series
from .simulate import LiveConfig, LiveRun, side_by_side, simulate
from .streaming_asr import LocalAgreementTranscriber, WhisperWordRecognizer

ENROLMENT_SECONDS = 15.0  # how much of the start of the input the voice reference may come from


@dataclass
class LiveFileResult:
    run: LiveRun
    reference: VoiceReference
    output_path: Path
    mix_path: Path
    report_path: Path
    plot_path: Path | None = None
    profile: Profile = field(default_factory=Profile)


def gpu_stages(cfg: PipelineConfig, translating: bool = True) -> tuple[str, ...]:
    """The stages whose model runs on the GPU, so their calls contend for it."""
    mt_device = cfg.mt.ct2_device if cfg.mt.backend == "nllb-ct2" else cfg.mt.device
    devices = {"asr": cfg.asr.device, "mt": mt_device if translating else "cpu", "tts": cfg.tts.device}
    return tuple(stage for stage, device in devices.items() if device.startswith("cuda"))


def run_live_file(
    input_path: str | Path,
    source_language: str,
    target_language: str,
    output_dir: str | Path,
    live: LiveConfig | None = None,
    config: PipelineConfig | None = None,
    drift: bool = True,
) -> LiveFileResult:
    """Run `live-sim` on a file. With `drift`, report.json gets the per-unit delay series, and a
    delay-over-time plot is saved if matplotlib is installed."""
    live = live or LiveConfig()
    cfg = config or PipelineConfig()
    input_path, output_dir = Path(input_path), Path(output_dir)
    source, target = get_language(source_language), get_language(target_language)
    if target.qwen_tts is None:
        raise ValueError(f"Qwen3-TTS cannot speak {target.name}. Supported: {', '.join(tts_languages('qwen'))}")
    translating = source.code != target.code
    live = replace(live, gpu_stages=gpu_stages(cfg, translating))
    profile = Profile()

    wav = load_audio(input_path, ASR_SAMPLE_RATE)
    with profile.stage("asr load"):
        asr = WhisperASR(cfg.asr)
    with profile.stage("mt load"):
        translator = create_translator(cfg.mt, source.code, target.code) if translating else None
    with profile.stage("tts load"):
        cloner = create_voice_cloner(cfg.tts)

    with profile.stage("enrolment"):
        reference = _enrol(asr, input_path, source.code, cfg)
        cloner.set_voice(reference)

    def translate(texts: list[str]) -> list[str]:
        return translator.translate_batch(texts, source.code, target.code) if translator else texts

    def synthesize(text: str) -> tuple[np.ndarray, int]:
        wavs, sample_rate = cloner.synthesize([text], target.code)
        return wavs[0], sample_rate

    def synthesize_stream(text: str):
        for piece in cloner.synthesize_stream(text, target.code):
            yield piece, cloner.sample_rate

    with profile.stage("warm-up"):
        asr.transcribe_words(wav[: ASR_SAMPLE_RATE], language=source.code)
        warm_text = translate([reference.text])[0]
        synthesize(warm_text)
        for _ in synthesize_stream(warm_text):
            pass

    transcriber = LocalAgreementTranscriber(
        WhisperWordRecognizer(asr, source.code), ASR_SAMPLE_RATE, step_s=live.asr_step_s, pause_s=live.pause_s,
    )
    with profile.stage("live"):
        run = simulate(wav, transcriber, translate, synthesize, live, synthesize_stream=synthesize_stream)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = save_audio(output_dir / "translation.wav", run.output, run.sample_rate)
    source_at_output_rate = load_audio(input_path, run.sample_rate)
    mix_path = save_audio(output_dir / "mix.wav", side_by_side(source_at_output_rate, run.output), run.sample_rate)
    report = {
        "input": str(input_path),
        "source_language": source.code,
        "target_language": target.code,
        "voice_reference": {
            "text": reference.text, "seconds": round(reference.duration, 2), "conditioned": cfg.reference_condition,
        },
        "tts_fast_path": cloner.fast,
        **run.to_dict(drift=drift),
        "stages": [{"name": s.name, "seconds": round(s.seconds, 3), "peak_gpu_mb": s.peak_gpu_mb} for s in profile.stages],
        "pipeline_config": asdict(cfg),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    plot_path = save_delay_plot(run, output_dir / "delay_over_time.png") if drift else None
    return LiveFileResult(run, reference, output_path, mix_path, report_path, plot_path, profile)


def save_delay_plot(run: LiveRun, path: Path) -> Path | None:
    """Start and end delay of every unit against its source time; None if matplotlib is not installed."""
    if importlib.util.find_spec("matplotlib") is None:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = drift_series(run.schedule)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axhline(run.config.delay_s, color="0.6", linewidth=1, linestyle="--", label=f"D = {run.config.delay_s:g} s")
    ax.plot(s["src_start"], s["start_delay"], marker="o", markersize=3, linewidth=1, label="start delay")
    ax.plot(s["src_start"], s["end_delay"], marker=".", markersize=3, linewidth=0.8, alpha=0.7, label="end delay")
    stalled = [(x, y) for x, y, st in zip(s["src_start"], s["start_delay"], s["stall_s"]) if st > 0]
    if stalled:
        ax.scatter(*zip(*stalled), marker="x", color="crimson", zorder=3, label="underrun")
    ax.set_xlabel("source time (s)")
    ax.set_ylabel("delay (s)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _enrol(asr: WhisperASR, input_path: Path, language: str, cfg: PipelineConfig) -> VoiceReference:
    """The voice reference, from the first `ENROLMENT_SECONDS` of the input, as pipeline.py does for a whole clip."""
    start = load_audio(input_path, ASR_SAMPLE_RATE)[: int(ENROLMENT_SECONDS * ASR_SAMPLE_RATE)]
    transcript = asr.transcribe(start, language=language)
    reference_wav = load_audio(input_path, cfg.reference_sample_rate)[: int(ENROLMENT_SECONDS * cfg.reference_sample_rate)]
    reference = select_reference(
        reference_wav, cfg.reference_sample_rate, transcript.segments, cfg.reference_min_seconds, cfg.reference_max_seconds,
    )
    return condition_reference(reference) if cfg.reference_condition else reference
