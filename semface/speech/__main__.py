"""Command-line interface.

    python -m semface.speech translate samples/me_en.wav --from en --to es
    python -m semface.speech evaluate --from en --to es --limit 50
    python -m semface.speech live-sim samples/me_en.wav --from en --to es --delay 5
"""

import argparse
import json
import sys
from pathlib import Path

from .config import PipelineConfig
from .languages import tts_languages
from .pipeline import SpeechTranslationPipeline

MT_BACKENDS = ["nllb", "nllb-ct2", "marian"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m semface.speech")
    commands = parser.add_subparsers(dest="command", required=True)

    t = commands.add_parser("translate", help="Translate a speech clip into another language, keeping the voice.")
    t.add_argument("input", type=Path, help="Input audio file (any common format)")
    t.add_argument("--from", dest="source", required=True,
                   help="Language spoken in the input, e.g. en (given rather than detected: faster and no misdetection)")
    t.add_argument("--to", dest="target", required=True,
                   help=f"Target language code ({', '.join(tts_languages('qwen'))})")
    t.add_argument("-o", "--output", type=Path, default=None,
                   help="Output .wav (default: outputs/<input>_<target>.wav)")
    t.add_argument("--mt", choices=MT_BACKENDS, default="nllb",
                   help="Translation backend (nllb-ct2: NLLB in CTranslate2, int8 on the CPU)")
    t.add_argument("--condition-reference", action="store_true",
                   help="Trim silence at the ends of the voice reference and normalise it to -20 dBFS")
    t.add_argument("--voice-mode", choices=["icl", "xvector"], default="icl",
                   help="icl: reference audio + transcript; xvector: speaker embedding only")
    t.add_argument("--seed", type=int, default=0, help="Sampling seed for repeatable output")

    e = commands.add_parser("evaluate", help="Score every stage on FLEURS: WER, BLEU/chrF, speaker similarity, speed.")
    e.add_argument("--from", dest="source", default="en", help="Language of the FLEURS recordings (default: en)")
    e.add_argument("--to", dest="target", default="es", help="Target language (default: es)")
    e.add_argument("--split", choices=["test", "dev"], default="test", help="FLEURS split")
    e.add_argument("--limit", type=int, default=50, help="Number of sentences, drawn at random but fixed (0 = all)")
    e.add_argument("--no-tts", action="store_true", help="Score ASR and MT only (minutes instead of tens of minutes)")
    e.add_argument("--mt", choices=MT_BACKENDS, default="nllb",
                   help="Translation backend (nllb-ct2: NLLB in CTranslate2, int8 on the CPU)")
    e.add_argument("--condition-reference", action="store_true",
                   help="Trim and loudness-normalise each voice reference (run name gets _refcond)")
    e.add_argument("--voice-mode", choices=["icl", "xvector"], default="icl", help="Voice-cloning mode")
    e.add_argument("--seed", type=int, default=0, help="TTS sampling seed")
    e.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Where report.json and the synthesized clips go (default: outputs/eval/<run name>)")

    lv = commands.add_parser("live-sim", help="Translate as if live, every translation a constant delay behind the speaker.")
    lv.add_argument("input", type=Path, help="Input audio file, played as a live stream")
    lv.add_argument("--from", dest="source", required=True, help="Language spoken in the input, e.g. en")
    lv.add_argument("--to", dest="target", required=True,
                    help=f"Target language code ({', '.join(tts_languages('qwen'))})")
    lv.add_argument("--delay", type=float, default=5.0,
                    help="Seconds from the start of each source clause to the start of its translation (default: 5)")
    lv.add_argument("--max-speedup", type=float, default=1.3, help="Fastest translated speech is played to keep pace")
    lv.add_argument("--asr-model", default="large-v3-turbo",
                    help="faster-whisper model; 'small' needs far less memory with all models loaded at once")
    lv.add_argument("--asr-device", choices=["cuda", "cpu"], default="cuda", help="Where the ASR runs")
    lv.add_argument("--asr-beam", type=int, default=1,
                    help="Whisper beam size; the buffer is re-read every second, so greedy (1) by default")
    lv.add_argument("--mt", choices=MT_BACKENDS, default="nllb-ct2",
                    help="Translation backend (default nllb-ct2: NLLB in CTranslate2, int8, leaves the GPU to ASR and TTS)")
    lv.add_argument("--mt-device", choices=["cuda", "cpu"], default="cpu", help="Where the translation model runs")
    lv.add_argument("--mt-beam", type=int, default=1,
                    help="Translation beam size (nllb-ct2 on the CPU: 1.1 s per sentence at 1, 1.9 s at 4)")
    lv.add_argument("--voice-mode", choices=["icl", "xvector"], default="xvector",
                    help="Voice-cloning mode (xvector: smaller voice prompt, fits 4 GB with all models loaded)")
    lv.add_argument("--condition-reference", action="store_true",
                    help="Trim silence at the ends of the voice reference and normalise it to -20 dBFS")
    lv.add_argument("--tts-stream", action=argparse.BooleanOptionalAction, default=True,
                    help="Stream each unit's speech piece by piece (default), or synthesize it whole")
    lv.add_argument("--gpu-contention", choices=["serial", "parallel"], default="serial",
                    help="serial: ASR and TTS calls take turns on the one GPU (default); parallel: they never wait")
    lv.add_argument("--drift", action=argparse.BooleanOptionalAction, default=True,
                    help="Per-unit delay series in report.json, and delay_over_time.png if matplotlib is installed")
    lv.add_argument("--seed", type=int, default=0, help="TTS sampling seed")
    lv.add_argument("-o", "--output-dir", type=Path, default=None,
                    help="Where translation.wav, mix.wav and report.json go (default: outputs/live/<input>_<target>_d<delay>)")
    return parser


def _translate(args: argparse.Namespace) -> int:
    config = PipelineConfig()
    config.mt.backend = args.mt
    config.reference_condition = args.condition_reference
    config.tts.mode = args.voice_mode
    config.tts.seed = args.seed
    output = args.output or Path("outputs") / f"{args.input.stem}_{args.target}.wav"

    result = SpeechTranslationPipeline(config).run(args.input, args.source, args.target, output)

    print(f"\n{result.source_language} -> {result.target_language}")
    for sentence, translation in zip(result.sentences, result.translations):
        print(f"  [{sentence.start:6.2f}-{sentence.end:6.2f}] {sentence.text}")
        print(f"  {'':15} {translation}")
    print(f"\nVoice reference: {result.reference.duration:.1f}s  \"{result.reference.text}\"")
    print(f"\n{result.profile.table()}")

    report = output.with_suffix(".json")
    report.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAudio:  {output}  ({result.output_seconds:.1f}s)\nReport: {report}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluation.runner import EvalConfig, evaluate_fleurs, format_summary

    config = EvalConfig(source=args.source, target=args.target, split=args.split,
                        limit=args.limit or None, tts=not args.no_tts, output_dir=args.output_dir)
    config.pipeline.mt.backend = args.mt
    config.pipeline.reference_condition = args.condition_reference
    config.pipeline.tts.mode = args.voice_mode
    config.pipeline.tts.seed = args.seed

    report = evaluate_fleurs(config)

    print(f"\n{format_summary(report['summary'])}\n")
    print(f"{'stage':<14}{'time (s)':>10}{'peak GPU (MB)':>16}")
    for s in report["stages"]:
        gpu = f"{s['peak_gpu_mb']:.0f}" if s["peak_gpu_mb"] is not None else "-"
        print(f"{s['name']:<14}{s['seconds']:>10.2f}{gpu:>16}")
    print(f"\nReport: {report['path']}")
    return 0


def _live_sim(args: argparse.Namespace) -> int:
    from .live.run import run_live_file
    from .live.simulate import LiveConfig

    config = PipelineConfig()
    config.asr.model = args.asr_model
    config.asr.device = args.asr_device
    config.asr.beam_size = args.asr_beam
    if args.asr_device == "cpu":
        config.asr.compute_type = "int8"  # CTranslate2 has no float16 on CPU
    config.mt.backend = args.mt
    config.mt.device = config.mt.ct2_device = args.mt_device
    config.mt.num_beams = args.mt_beam
    config.reference_condition = args.condition_reference
    config.tts.mode = args.voice_mode
    config.tts.seed = args.seed
    live = LiveConfig(delay_s=args.delay, max_speedup=args.max_speedup, tts_streaming=args.tts_stream,
                      gpu_contention=args.gpu_contention)
    output_dir = args.output_dir or Path("outputs/live") / f"{args.input.stem}_{args.target}_d{args.delay:g}"

    result = run_live_file(args.input, args.source, args.target, output_dir, live, config, drift=args.drift)

    run, latency = result.run, result.run.latency
    print(f"\n{'unit':>4} {'source':>13} {'start':>7} {'late':>6} {'speed':>6} {'stall':>6}  text")
    for s in run.schedule:
        u = s.unit.unit
        print(f"{u.id:>4} {u.src_start:6.2f}-{u.src_end:6.2f} {s.start:7.2f} {s.lateness:6.2f} {s.speedup:6.2f} "
              f"{s.stall_s:6.2f}  {u.text}")
        print(f"{'':>47}{s.unit.translation}")
    d = latency.start_delay
    print(f"\nDelay target {latency.delay_s:g} s: start delay {d.mean:.2f} ± {d.std:.2f} s "
          f"(p95 {d.p95:.2f}, max {d.max:.2f}), {latency.on_schedule}/{latency.units} units on schedule")
    print(f"TTS {'streamed' if run.tts_streaming else 'whole units'}: {latency.underruns} underruns in "
          f"{latency.stalled_units} units, {latency.stall_s:.2f} s of stall")
    wait = ", ".join(f"{k} {v:.1f} s" for k, v in run.gpu_wait.items() if k in run.config.gpu_stages)
    print(f"GPU ({run.config.gpu_contention}; {', '.join(run.config.gpu_stages) or 'none'}): waited {wait or '-'}")
    print(f"Voice reference: {result.reference.duration:.1f}s  \"{result.reference.text}\"")
    print(f"\n{result.profile.table()}")
    plot = f"\nPlot:   {result.plot_path}" if result.plot_path else ""
    print(f"\nAudio:  {result.output_path}\nMix:    {result.mix_path}  (left: source, right: translation)"
          f"\nReport: {result.report_path}{plot}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "translate":
        return _translate(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "live-sim":
        return _live_sim(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
