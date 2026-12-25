"""Run the relay:  python -m semface.server --port 8770 [options]   (see setup/server.md)."""
from __future__ import annotations

import argparse
import logging
import os
import sys

from .config import ServerConfig


def _devices(text: str) -> tuple[str, ...]:
    return tuple(d.strip() for d in text.split(",") if d.strip())


def build_parser() -> argparse.ArgumentParser:
    d = ServerConfig()
    p = argparse.ArgumentParser(prog="python -m semface.server", description="SemFace translation relay server")
    g = p.add_argument_group("network")
    g.add_argument("--host", default=d.host)
    g.add_argument("--port", type=int, default=d.port)
    g.add_argument("--token", default=os.environ.get("SEMFACE_TOKEN"), help="clients must send ?token= (env SEMFACE_TOKEN)")
    g.add_argument("--no-rtc", action="store_true", help="decline WebRTC offers; voice stays on the WebSocket")
    g.add_argument("--stun", action="append", default=[], help="STUN URL for the server's ICE candidates (repeatable)")
    g = p.add_argument_group("timing")
    g.add_argument("--delay", type=float, default=d.delay_s, help="constant delay D in seconds (default %(default)s)")
    g.add_argument("--max-speedup", type=float, default=d.max_speedup)
    g.add_argument("--keep-up-margin", type=float, default=d.keep_up_margin_s,
                   help="extra start delay (s) when the TTS stream, not D, decides a clause's start")
    g.add_argument("--asr-step", type=float, default=d.asr_step_s, help="Whisper re-read interval (s)")
    g.add_argument("--asr-silence", default=d.asr_silence, choices=["silero", "energy"], help="what confirms a pause")
    g.add_argument("--no-asr-anchor", action="store_true", help="find committed words by time instead of by text")
    g.add_argument("--asr-edge", type=float, default=d.asr_edge_s, help="hold back a last word this close to the end (s)")
    g.add_argument("--asr-agree", type=int, default=d.asr_agree, help="readings in a row that must agree on a word")
    g.add_argument("--asr-prompt-chars", type=int, default=d.asr_prompt_chars, help="committed text given to Whisper")
    g.add_argument("--asr-idle-keep", type=float, default=d.asr_idle_keep_s, help="audio kept while nothing is heard (s)")
    g.add_argument("--asr-trim-min", type=float, default=d.asr_trim_min_s,
                   help="keep a finished sentence's audio as context until the buffer is this long (s)")
    g.add_argument("--max-unit", type=float, default=d.max_unit_s, help="clause length before a split is sought (s)")
    g.add_argument("--pause", type=float, default=d.pause_s, help="silence that ends a clause (s)")
    g.add_argument("--min-unit", type=float, default=d.min_unit_s, help="shortest clause released on a pause (s)")
    g.add_argument("--max-lateness", type=float, default=d.max_lateness_s)
    g = p.add_argument_group("models")
    g.add_argument("--fake-models", action="store_true", help="CPU stand-ins, no GPU or downloads (testing)")
    g.add_argument("--asr-model", default=d.asr_model)
    g.add_argument("--asr-device", default=d.asr_device)
    g.add_argument("--asr-beam", type=int, default=d.asr_beam)
    g.add_argument("--asr-lid-sure", type=float, default=d.asr_lid_sure,
                   help="veto a clause the language identifier is this sure is another language (0: no identifier)")
    g.add_argument("--mt-model", default=d.mt_model, help="NLLB Hub name or fine-tuned model folder")
    g.add_argument("--mt-device", default=d.mt_device, help='"cuda:N" (CTranslate2, --mt-compute-type) or "cpu" (int8)')
    g.add_argument("--mt-compute-type", default=d.mt_compute_type, choices=["int8_float16", "float16"])
    g.add_argument("--mt-beam", type=int, default=d.mt_beam)
    g.add_argument("--tts-model", default=d.tts_model, help="Qwen3-TTS Base model (Hub name or folder)")
    g.add_argument("--tts-devices", type=_devices, default=d.tts_devices, help="comma list, one TTS model each")
    g.add_argument("--tts-dtype", default=d.tts_dtype, choices=["auto", "float32", "bfloat16"],
                   help="auto = bfloat16 on Ampere+, float32 on Turing (Quadro RTX); float16 breaks Qwen3-TTS")
    g.add_argument("--no-tts-fp16-talker", action="store_true",
                   help="on Turing keep the whole TTS in float32 (default: talker in float16, ~20%% faster)")
    g.add_argument("--tts-mode", default=d.tts_mode, choices=["xvector", "icl", "auto"])
    g.add_argument("--enrol-seconds", type=float, default=d.enrol_seconds)
    g.add_argument("--condition-reference", action=argparse.BooleanOptionalAction, default=d.condition_reference,
                   help="trim the voice reference and bring it to a normal loudness")
    g = p.add_argument_group("mouth")
    g.add_argument("--mouth", default=d.mouth, choices=["null", "lam", "a2m", "none"])
    g.add_argument("--mouth-device", default=d.mouth_device)
    g.add_argument("--lam-dir", default=d.lam_dir)
    g.add_argument("--lam-weight", default=d.lam_weight)
    g.add_argument("--mouth-net", default=d.mouth_net, help="checkpoint of our audio->mouth model (--mouth a2m)")
    p.add_argument("--log-dir", default=d.log_dir, help="per-clause timing log folder ('' = off)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> ServerConfig:
    return ServerConfig(
        host=args.host, port=args.port, token=args.token, rtc=not args.no_rtc, stun=tuple(args.stun),
        delay_s=args.delay, max_speedup=args.max_speedup, keep_up_margin_s=args.keep_up_margin, asr_step_s=args.asr_step, max_unit_s=args.max_unit,
        pause_s=args.pause, min_unit_s=args.min_unit,
        asr_silence=args.asr_silence, asr_anchor=not args.no_asr_anchor, asr_edge_s=args.asr_edge,
        asr_agree=args.asr_agree, asr_trim_min_s=args.asr_trim_min,
        asr_prompt_chars=args.asr_prompt_chars, asr_idle_keep_s=args.asr_idle_keep,
        max_lateness_s=args.max_lateness, fake_models=args.fake_models, asr_model=args.asr_model,
        asr_device=args.asr_device, asr_beam=args.asr_beam, asr_lid_sure=args.asr_lid_sure,
        mt_model=args.mt_model, mt_device=args.mt_device,
        mt_compute_type=args.mt_compute_type, mt_beam=args.mt_beam, tts_model=args.tts_model,
        tts_devices=tuple(args.tts_devices), tts_dtype=args.tts_dtype, tts_fp16_talker=not args.no_tts_fp16_talker,
        tts_mode=args.tts_mode,
        enrol_seconds=args.enrol_seconds, condition_reference=args.condition_reference, mouth=args.mouth,
        mouth_device=args.mouth_device, lam_dir=args.lam_dir, lam_weight=args.lam_weight,
        mouth_net=args.mouth_net,
        log_dir=args.log_dir or None,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = config_from_args(args)
    from aiohttp import web

    from .app import create_app
    from .engine import Engine
    from .opus import opus_source

    logging.getLogger("semface.server").info("Opus from %s", opus_source())
    engine = Engine.build(config)  # loads (and on first run downloads) the models, then warms them up
    try:
        web.run_app(create_app(config, engine), host=config.host, port=config.port)
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
