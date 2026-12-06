"""Settings of the relay server (all of them are command-line options of `python -m semface.server`)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ServerConfig:
    # network
    host: str = "0.0.0.0"
    port: int = 8770
    path: str = "/v1/conf"
    token: str | None = None  # if set, clients must pass ?token=
    rtc: bool = True  # answer the clients' WebRTC offers (needs aiortc); else audio stays on the WebSocket
    stun: tuple[str, ...] = ()  # STUN URLs for the server's own ICE candidates (none needed on a public IP)
    send_queue: int = 600  # per-client outgoing messages kept before the oldest is dropped

    # constant delay (semface.speech.live.scheduler): translated speech starts D after its source
    delay_s: float = 3.0
    max_speedup: float = 1.3
    min_gap_s: float = 0.15
    send_lead_s: float = 0.06  # send each 20 ms frame this much before it is due (network jitter)
    mouth_lead_s: float = 0.12  # 'M' packets go out this much before their audio
    max_lateness_s: float = 8.0  # a clause later than this is not spoken (caption only), to catch up
    stream_rtf_prior: float = 0.5  # TTS seconds per audio second, until measured (0.65-0.7 on an RTX 2050)

    # streaming ASR and clause segmentation (semface.speech.live). Shorter than the offline defaults
    # because D = 3 s needs clauses of about 1.5-2 s (docs/05_live_design.md, "What ~3 s would need").
    asr_step_s: float = 0.5
    pause_s: float = 0.7
    max_unit_s: float = 3.0
    min_unit_s: float = 1.2
    hard_max_unit_s: float = 6.0
    idle_flush_s: float = 1.5  # no packet from a speaker for this long: release what they said

    # voice enrolment: from the speaker's first `enrol_seconds`; a provisional voice as soon as
    # `enrol_min_s` of speech is there, so the first clauses need not wait
    enrol_seconds: float = 15.0
    enrol_min_s: float = 3.0
    reference_max_s: float = 10.0
    condition_reference: bool = False

    # models
    fake_models: bool = False  # CPU stand-ins (tests, network checks without a GPU)
    fake_rtf: float = 0.2
    asr_model: str = "large-v3-turbo"
    asr_device: str = "cuda:0"
    asr_compute_type: str = "int8_float16"
    asr_beam: int = 1
    mt_backend: str = "nllb-ct2"
    mt_device: str = "cuda:0"  # CTranslate2 int8_float16 on a GPU (~0.1 s); "cpu" = int8 (~1 s)
    mt_beam: int = 2
    tts_devices: tuple[str, ...] = ("cuda:0",)  # one TTS model (and worker) per entry
    tts_dtype: str = "auto"  # bfloat16 on Ampere+, float32 on Turing; never float16
    tts_mode: str = "xvector"  # "icl" clones more closely but needs an exact reference transcript

    # mouth driver on the translated audio
    mouth: str = "null"  # "null" (loudness), "lam" (LAM_Audio2Expression), "none"
    mouth_device: str = "cuda:0"
    lam_dir: str = "third_party/LAM_Audio2Expression"
    lam_weight: str | None = None
    lam_chunk_s: float = 0.4

    log_dir: str | None = "outputs/server"  # per-clause timing records (units.jsonl); None: off
    extra: dict = field(default_factory=dict)
