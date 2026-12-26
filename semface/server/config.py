"""Settings of the relay server (all of them are command-line options of `python -m semface.server`)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def default_mt_model() -> str:
    """Our own translator if its folder is here, else the model it was made from."""
    ours = Path(__file__).resolve().parents[2] / "weights" / "mt" / "nllb13_kd"
    return str(ours) if (ours / "config.json").is_file() else "facebook/nllb-200-distilled-1.3B"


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

    # constant delay (semface.speech.live.scheduler): translated speech starts D after its source.
    # 4 s + keep_up_margin 0.3 s since 10 Dec (real models, 40 FLEURS sentences heard in es,
    # outputs/relay_delay_sweep): heard delay p50 5.08 / p95 7.81 s and no mid-clause stalls, where D = 4 without the
    # margin stalled in 24 % of clauses and D = 6 heard 6.04 s. The heard delay cannot go below ~4.9 s anyway:
    # Spanish TTS runs ~1.5x the source clause, so a smaller D only makes clauses late.
    # 6 s since 11 Dec: replayed on the clauses of four relay runs (en->es, en->fr, es->en, fr->en), D = 6 is heard no
    # later than D = 4 (p50 6.5 / 6.6 / 6.9 / 7.3 s against 6.4 / 6.3 / 6.9 / 7.3), because most clauses are not ready
    # before 6 s anyway; but more of them start on time, so the voice is sped up less (mean 1.14-1.24x, was 1.26-1.29x).
    # 4 s again since 25 Dec (user's choice, replayed on recorded clauses): in back-and-forth talk (FLEURS turns, en->es)
    # p50 5.31 s against 6.31 s at D = 6; in long monologues no change (en->es 6.82 vs 7.07, en->fr 6.65 vs 6.74, es->en
    # and fr->en equal), and nearly every clause is sped up at either D (86-98 % at 6 s, 94-99 % at 4 s): what drifts
    # in a monologue is the translated voice being ~1.45x the source, not D.
    delay_s: float = 4.0
    max_speedup: float = 1.3
    min_gap_s: float = 0.15
    send_lead_s: float = 0.06  # send each 20 ms frame this much before it is due (network jitter)
    mouth_lead_s: float = 0.12  # 'M' packets go out this much before their audio
    max_lateness_s: float = 8.0  # a clause later than this is not spoken (caption only), to catch up
    stream_rtf_prior: float = 0.5  # TTS seconds per audio second, until measured (0.65-0.7 on an RTX 2050)
    # extra start delay for a clause whose start the TTS stream (not D) decides: without it ~0.1 s stalls hit 24-34 %
    # of clauses at D = 3-4 s (nearly all late clauses); with 0.3 s, 0-1 % (10 Dec)
    keep_up_margin_s: float = 0.3

    # streaming ASR and clause segmentation (semface.speech.live). Shorter than the offline defaults
    # because D = 3 s needs clauses of about 1.5-2 s (docs/05_live_design.md, "What ~3 s would need").
    # asr_step 0.3 since 10 Dec (real models, FLEURS turn-taking input heard in es): vs 0.5 the start delay p50
    # 5.96 -> 4.95 s and chrF 41.9 -> 44.9 (12 sentences); among pause {0.5, 0.7} x max {2, 3} at step 0.3 on 40
    # more sentences, 0.7 / 3 kept the best chrF (53.2) and BLEU (13.1) at the same delay (outputs/relay_seg_sweep*).
    asr_step_s: float = 0.3
    pause_s: float = 0.5
    # How words in the streaming transcript are kept (semface.speech.live.streaming_asr): what confirms a pause
    # ("silero" = the VAD in faster-whisper, "energy" = low level; fake models always use energy), whether committed
    # words are found by text, and how close to the buffer's end a last word is held back.
    # 11 Dec, overnight sweep (outputs/audio/asr_sweep, 100 FLEURS sentences x en/es/fr, then 215 unseen ones each):
    # Silero, pause 0.5, 3 agreeing readings and no prompt give 6.8 / 5.4 / 11.6 % WER on the unseen sentences, where
    # the old rules gave 24.9 / 13.9 / 22.7 and Whisper on whole sentences 5.4 / 3.7 / 9.3.
    asr_silence: str = "silero"
    asr_anchor: bool = True
    asr_edge_s: float = 0.0
    asr_agree: int = 3  # readings in a row that must agree on a word
    asr_prompt_chars: int = 0  # committed text given to Whisper as context (0: none)
    asr_idle_keep_s: float = 2.0  # audio kept while nothing is heard
    asr_trim_min_s: float = 0.0  # keep a finished sentence's audio as context until the buffer is this long
    # A clause is dropped when Whisper gives the speaker's language less than this, and thinks it is none of en/es/fr
    # (0: never). Told to write English, Whisper writes English for whatever it hears: in the first two-laptop call
    # (11 Dec 2026) that was mostly "Thank you." On clips of 1-4 s (FLEURS, callset), 0.1 keeps 99 % of English,
    # Spanish and French, and stops 5 of 6 invented phrases in Tamil and Hindi speech (train/audio/call_clips.py).
    asr_min_language: float = 0.1
    # ...and whatever Whisper thinks, when the language identifier (semface/speech/lid.py) is at least this sure of a
    # language the relay does not translate; asr_lid_sure_trusted once the speaker's clauses have mostly been in their
    # language (0: no identifier). Whisper never names Sinhala, the language of most of that call besides English: in
    # whole conversations of clips (train/audio/call_clips.py, OpenSLR 52 Sinhala, FLEURS Tamil and Hindi) this lets
    # 16 % of other-language clauses through instead of 39 %, and keeps 99 % of sentences and 98 % of short phrases.
    asr_lid_model: str = "facebook/mms-lid-126"
    asr_lid_sure: float = 0.6
    asr_lid_sure_trusted: float = 0.9
    # What such a clause becomes. True: the listeners hear the speaker's own voice for it, on the same delay as the
    # translations (two Sinhala speakers in an English-Spanish call understand each other; 12 Dec). False: dropped.
    other_language_original: bool = True
    # A clause that both Whisper and the identifier give at least this to another language the relay translates (a
    # Spanish speaker speaking English) reaches listeners of that language as said. On 1,278 clips of 1-4 s in
    # English, Spanish and French, 0.5 never mistook one for another, and found 92 % of sentences, 57 % of phrases.
    asr_switch_sure: float = 0.5
    max_unit_s: float = 3.0
    min_unit_s: float = 1.2
    hard_max_unit_s: float = 6.0
    idle_flush_s: float = 1.5  # no packet from a speaker for this long: release what they said

    # voice enrolment: from the speaker's first `enrol_seconds` (up to four times that, until 40 % of `enrol_seconds`
    # of speech is there); a provisional voice as soon as
    # `enrol_min_s` of speech is there, so the first clauses need not wait
    enrol_seconds: float = 15.0
    enrol_min_s: float = 3.0
    reference_max_s: float = 10.0
    condition_reference: bool = True  # trim the reference and bring it to -20 dBFS: the clone copies its loudness

    # models
    fake_models: bool = False  # CPU stand-ins (tests, network checks without a GPU)
    fake_rtf: float = 0.2
    asr_model: str = "large-v3-turbo"
    asr_device: str = "cuda:0"
    asr_compute_type: str = "int8_float16"
    asr_beam: int = 1
    mt_backend: str = "nllb-ct2"
    # Hub name or a fine-tuned model folder. Our NLLB-1.3B, fine-tuned + distilled (weights/mt/nllb13_kd, not in git),
    # is the best of 600M / 600M+KD / 1.3B / 1.3B+KD on the clauses the live ASR really releases (11 Dec, 6 directions:
    # BLEU 25.4 / 26.2 / 26.5 / 27.0, chrF++ 52.8 / 53.5 / 53.7 / 54.4) at ~0.17 s a clause.
    mt_model: str = field(default_factory=default_mt_model)
    mt_device: str = "cuda:0"  # CTranslate2 on a GPU (~0.1 s); "cpu" = int8 (~1 s)
    # float16, beam 4 since 10 Dec: NLLB-1.3B through this exact path on FLORES devtest (6 directions) gives BLEU
    # 35.24 / chrF++ 59.63, against 35.14 / 59.50 for int8_float16 at beam 2, at a similar ~0.35 s per sentence
    # one at a time on a shared RTX 6000 (train/audio/mt_ct2_check.py).
    mt_compute_type: str = "float16"  # GPU only: "int8_float16" or "float16"
    mt_beam: int = 4
    # Qwen3-TTS-1.7B: better than 0.6B on 120 FLEURS sentences per language (UTMOS 3.59/3.53/3.10 vs
    # 3.21/3.49/3.00 en/es/fr, WER 3.68/1.77/3.02 vs 3.97/1.67/4.28) for +40 ms first audio (10 Dec,
    # paper/results/07_speech.md 7.6). It needs a GPU of its own to stay under real time; on a 4 GB laptop
    # pass --tts-model Qwen/Qwen3-TTS-12Hz-0.6B-Base.
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    tts_devices: tuple[str, ...] = ("cuda:0",)  # one TTS model (and worker) per entry
    tts_dtype: str = "auto"  # bfloat16 on Ampere+, float32 on Turing; never float16
    tts_fp16_talker: bool = True  # where tts_dtype gives float32 (Turing): talker in float16, ~20 % faster
    # "icl" clones more closely but needs an exact reference transcript; "auto" uses icl for a voice recorded in the
    # lobby (the app's "My voice", whose text is known) and xvector for live enrolment. Since 25 Dec: tools/clone_ab.py,
    # 16 LibriSpeech speakers x 96 FLEURS sentences per language, ~30 s references: speaker similarity to a held-out
    # clip (ECAPA, real same-speaker 0.77) en/es/fr 0.67/0.66/0.66 with icl against 0.59/0.42/0.44 with xvector, and
    # UTMOS 4.46/4.40/4.42 vs 4.49/4.16/4.06; the cost is WER 0.5/6.7/9.2 % vs 1.0/3.1/2.2 % (the English speakers'
    # accent carried into Spanish and French) and speech 5 / 8 % longer in es / fr.
    tts_mode: str = "auto"

    # mouth driver on the translated audio. "a2m" (ours, semface/server/mouth_net.py) since 10 Dec: on the 54 HDTF
    # test clips (32 unseen people), against the webcam-code mouth, jawOpen r 0.66 and mean r over 10 channel groups
    # 0.47, MAE 0.018, where LAM ("lam") gives 0.33 / 0.16 / 0.097 and loudness ("null") ~0 / 0.043
    # (train/audio/mouth_eval.py). Falls back to "null" when the model is missing or fails to load.
    mouth: str = "a2m"  # "null" (loudness), "lam" (LAM_Audio2Expression), "a2m" (ours, needs mouth_net), "none"
    mouth_device: str = "cuda:0"
    lam_dir: str = "third_party/LAM_Audio2Expression"
    lam_weight: str | None = None
    lam_chunk_s: float = 0.4
    mouth_net: str | None = "weights/mouth/a2m.pt"  # "a2m": head from train/audio/mouth_train.py (mHuBERT-147)

    log_dir: str | None = "outputs/server"  # per-clause timing records (units.jsonl); None: off
    extra: dict = field(default_factory=dict)
