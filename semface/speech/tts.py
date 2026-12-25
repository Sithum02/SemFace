"""Text-to-speech with zero-shot, cross-lingual voice cloning (Qwen3-TTS).

Sentences go through the CUDA-graph fast path (fast_tts.py) when it can run, else through stock
qwen-tts. Both are capped at a frame count from the text length, so a sentence that never ends cannot
run on for minutes, and both trim the silence Qwen3-TTS leaves at the ends of an utterance.
"""

from collections.abc import Iterator

import numpy as np
import torch

from . import fast_tts
from .audio import VoiceReference
from .config import TTSConfig
from .languages import get_language, tts_languages


def resolve_dtype(name: str, device: str) -> torch.dtype:
    """The torch dtype for Qwen3-TTS on `device`.

    "auto" picks bfloat16 only where the GPU computes it natively (compute capability >= 8.0, Ampere
    and later) and float32 elsewhere: on Turing (sm_75: Quadro RTX 6000/5000, T4, RTX 20xx)
    `torch.cuda.is_bf16_supported()` still answers True because bf16 can be emulated, so the
    capability is checked instead. float32 is always correct for this model (it needs ~2x the memory
    of bf16, about 3 GB with the text embedding on the CPU). float16 is refused: in float16 Qwen3-TTS
    never emits its end code and talks until the frame cap.
    """
    if name == "float16":
        raise ValueError("Qwen3-TTS does not work in float16 (it never stops); use bfloat16, float32 or auto.")
    if name != "auto":
        return getattr(torch, name)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(torch.device(device))
    return torch.bfloat16 if major >= 8 else torch.float32


class QwenVoiceCloner:
    def __init__(self, config: TTSConfig | None = None):
        from qwen_tts import Qwen3TTSModel

        self.config = config or TTSConfig()
        device = self.config.device if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            device = "cuda:0"
        self.device = device
        self.dtype = resolve_dtype(self.config.dtype, device)
        from .mt import _local_snapshot

        # The cached folder, not the Hub name: given a name, transformers queries the Hub while loading
        # the processor, which fails with HF_HUB_OFFLINE=1 even when every file is cached.
        self.model = Qwen3TTSModel.from_pretrained(
            _local_snapshot(self.config.model),
            device_map=device,
            dtype=self.dtype,
            attn_implementation="sdpa",
        )
        self.sample_rate = self.model.model.speech_tokenizer.get_output_sample_rate()
        if self.config.text_embedding_on_cpu:
            fast_tts.move_text_embedding_to_cpu(self.model)
        fast = self.config.fast and self.config.batch_size == 1
        # Stock qwen-tts is not run with the mixed talker; only the CUDA-graph fast path was measured with it.
        self.float16_talker = (fast and self.config.float16_talker and self.dtype == torch.float32
                               and device.startswith("cuda"))
        if self.float16_talker:
            fast_tts.use_float16_talker(self.model)
        self._fast = None
        if fast and fast_tts.supported(self.model):
            self._fast = fast_tts.FastQwenTTS(self.model, cache_tokens=self.config.cache_tokens)
        self._voice = None
        self._silence_db = 0.0

    def export_voice(self) -> tuple:
        """The voice set by `set_voice`, as an opaque value for `use_voice` (several speakers, one model)."""
        if self._voice is None:
            raise RuntimeError("Call set_voice() first.")
        return (self._voice, self._silence_db)

    def use_voice(self, voice: tuple) -> None:
        """Speak with a voice saved by `export_voice` (no re-encoding of the reference)."""
        self._voice, self._silence_db = voice

    @property
    def fast(self) -> bool:
        """Whether sentences go through the CUDA-graph fast path."""
        return self._fast is not None

    @torch.no_grad()
    def set_voice(self, reference: VoiceReference) -> None:
        """Encode the speaker once (speaker embedding + reference audio codes).

        The resulting prompt is reused for every sentence. In the conferencing system this is the
        one-time voice reference sent at the start of a call.
        """
        # "auto": in-context cloning when the transcript is exact (a lobby recording of shown text), else x-vector
        icl = self.config.mode == "icl" or (self.config.mode == "auto" and getattr(reference, "exact", False))
        self._voice = self.model.create_voice_clone_prompt(
            ref_audio=(reference.wav, reference.sample_rate),
            ref_text=reference.text if icl else None,
            x_vector_only_mode=not icl,
        )
        # Output loudness follows the reference, so streamed output is gated relative to it.
        self._silence_db = fast_tts.speech_level_db(reference.wav, reference.sample_rate) - fast_tts.TRIM_BELOW_SPEECH_DB

    @torch.no_grad()
    def synthesize(self, texts: list[str], language: str) -> tuple[list[np.ndarray], int]:
        """Speak each text in `language` with the voice set by `set_voice`. Returns (waveforms, sample_rate).

        With a seed, output is repeatable, but the fast path draws its samples differently from stock
        qwen-tts, so the same seed gives different (equally likely) speech on the two paths.
        """
        qwen_language = self._qwen_language(language)
        self._seed()
        if self._fast is not None:
            wavs = [self._fast.generate(t, qwen_language, self._voice, self._max_frames(t)) for t in texts]
        else:
            wavs = []
            step = self.config.batch_size
            for i in range(0, len(texts), step):
                batch = texts[i : i + step]
                out, _ = self.model.generate_voice_clone(
                    text=batch,
                    language=qwen_language,
                    voice_clone_prompt=self._voice,
                    # HF counts the token that ends generation; frames are one fewer
                    max_new_tokens=max(self._max_frames(t) for t in batch) + 1,
                )
                wavs.extend(np.asarray(w, dtype=np.float32) for w in out)
        if self.config.trim_silence:
            wavs = [fast_tts.trim_silence(w, self.sample_rate) for w in wavs]
        return wavs, self.sample_rate

    def synthesize_stream(self, text: str, language: str) -> Iterator[np.ndarray]:
        """Speak one text, yielding 24 kHz float32 pieces as soon as they are generated.

        Played back to back, the pieces are the whole utterance. Leading silence is held back, so the
        first piece is the start of speech; the silence gate is set from the voice reference's level
        (`synthesize` uses each output's own level, so the two can trim slightly differently). Without
        the fast path the utterance comes as one piece.
        """
        qwen_language = self._qwen_language(language)
        self._seed()
        if self._fast is None:
            wavs, _ = self.synthesize([text], language)
            yield wavs[0]
            return
        cfg = self.config
        pieces = self._fast.stream(
            text, qwen_language, self._voice, self._max_frames(text),
            first_chunk=cfg.stream_first_frames, chunk=cfg.stream_chunk_frames, context=cfg.stream_context_frames,
        )
        if not cfg.trim_silence:
            yield from pieces
            return
        trimmer = fast_tts.SilenceTrimmer(self.sample_rate, self._silence_db)
        for piece in pieces:
            out = trimmer.push(piece)
            if len(out):
                yield out
        out = trimmer.flush()
        if len(out):
            yield out

    def _qwen_language(self, language: str) -> str:
        if self._voice is None:
            raise RuntimeError("Call set_voice() before synthesizing.")
        lang = get_language(language)
        if lang.qwen_tts is None:
            raise ValueError(f"Qwen3-TTS cannot speak {lang.name}. Supported: {', '.join(tts_languages('qwen'))}")
        return lang.qwen_tts

    def _max_frames(self, text: str) -> int:
        return self.config.max_new_tokens or fast_tts.max_frames_for_text(text)

    def _seed(self) -> None:
        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)

    def close(self):
        self._voice = None
        self._fast = None
        del self.model


def create_voice_cloner(config: TTSConfig) -> QwenVoiceCloner:
    if config.backend == "qwen":
        return QwenVoiceCloner(config)
    raise ValueError(f"Unknown TTS backend '{config.backend}'. Available: 'qwen'.")
