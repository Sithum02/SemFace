"""Pipeline configuration. Defaults are the models selected in docs/01_research_speech_translation.md."""

from dataclasses import dataclass, field


@dataclass
class ASRConfig:
    model: str = "large-v3-turbo"
    device: str = "cuda"
    # int8 weights with float16 compute: ~1.1-1.8 GB VRAM for large-v3-turbo
    compute_type: str = "int8_float16"
    device_index: int = 0  # which GPU when device is "cuda" (faster-whisper takes the index separately)
    beam_size: int = 5
    vad_filter: bool = True


@dataclass
class MTConfig:
    # "nllb" (any-to-any, PyTorch), "nllb-ct2" (the same NLLB model run by CTranslate2) or
    # "marian" (one model per language pair)
    backend: str = "nllb"
    model: str = "facebook/nllb-200-distilled-600M"
    device: str = "cuda"
    num_beams: int = 4
    max_new_tokens: int = 256
    batch_size: int = 8
    # "nllb-ct2" only. It has its own device because its point is to run on the CPU (int8, ~1 s per
    # sentence at beam 1) and leave the 4 GB GPU to ASR and TTS when all three stay loaded at once.
    ct2_device: str = "cpu"
    ct2_compute_type: str = "int8"  # also the type the model is converted to and cached in
    ct2_cpu_threads: int = 0  # 0: CTranslate2's default
    ct2_device_index: int = 0  # which GPU when ct2_device is "cuda"


@dataclass
class TTSConfig:
    backend: str = "qwen"
    model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    device: str = "cuda"  # or "cuda:N" for a given GPU
    # "auto": bfloat16 where the GPU has native bf16 (compute capability >= 8.0), else float32 (Turing,
    # e.g. Quadro RTX 6000/5000, T4: bf16 there is emulated and slow). Never "float16": Qwen3-TTS then
    # never emits its end code. See tts.resolve_dtype.
    dtype: str = "auto"
    # Where "auto"/"float32" gives float32 on a CUDA GPU (Turing): run the 28-layer talker in float16 and keep
    # the code predictor in float32 (fast_tts.use_float16_talker). Same quality, ~20 % faster: Qwen3-TTS-1.7B
    # on a T4 goes from RTF 1.01 to 0.82 (paper/results/07_speech.md section 7.6). Fast path only.
    float16_talker: bool = True
    # "icl": condition on the reference audio + its transcript (closest voice match).
    # "xvector": condition on the speaker embedding only (no reference accent carried over).
    # "auto": "icl" for a reference whose transcript is exact (VoiceReference.exact: a lobby recording of shown
    # text), else "xvector" (a live ASR transcript is not exact enough for icl).
    mode: str = "icl"
    seed: int | None = 0  # sampling is random; a fixed seed makes runs repeatable
    batch_size: int = 1  # sentences synthesized per forward pass; 1 is safest on 4 GB
    # Fast path (fast_tts.py): each 80 ms codec frame is one CUDA-graph replay, ~3x faster on the
    # RTX 2050. Used when CUDA, bfloat16/float32 and batch_size 1; otherwise stock qwen-tts runs.
    fast: bool = True
    cache_tokens: int = 1024  # fast path's talker KV cache: prompt + generated frames must fit
    text_embedding_on_cpu: bool = True  # frees ~0.5 GB VRAM at no measurable cost; only prompt building reads it
    max_new_tokens: int | None = None  # frame cap per sentence; None: from its length (fast_tts.max_frames_for_text)
    trim_silence: bool = True  # drop the leading/trailing silence Qwen3-TTS adds, shorten pauses > 0.5 s
    # synthesize_stream(): first piece after stream_first_frames frames (80 ms each), then every
    # stream_chunk_frames, each decoded with stream_context_frames of left context
    stream_first_frames: int = 4
    stream_chunk_frames: int = 8
    stream_context_frames: int = 150


@dataclass
class PipelineConfig:
    asr: ASRConfig = field(default_factory=ASRConfig)
    mt: MTConfig = field(default_factory=MTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    reference_min_seconds: float = 3.0
    reference_max_seconds: float = 10.0
    # The voice reference is cut from a 24 kHz copy of the input; ASR only needs 16 kHz.
    reference_sample_rate: int = 24_000
    # Trim silence at the ends of the voice reference and normalise its loudness
    # (audio.condition_reference). Off until a baseline evaluation has been run without it.
    reference_condition: bool = False
    sentence_max_seconds: float = 20.0
    sentence_gap_seconds: float = 0.25
