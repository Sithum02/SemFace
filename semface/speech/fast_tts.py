"""Fast Qwen3-TTS: one CUDA-graph replay per 80 ms codec frame, and audio streamed while it is generated.

Stock qwen-tts makes each 80 ms frame with HuggingFace `generate()`: one step of the 28-layer talker,
then a whole `generate()` of the 5-layer code predictor for the other 15 codebooks, about 16 eager
forward passes launched kernel by kernel from Python. On the RTX 2050 the GPU mostly waits for the CPU,
and speech comes out 2-5x slower than real time (RTF 2.2 on mains power, 4-5 in earlier runs).

Here the whole frame step (15 code-predictor steps, the talker step, the codec head and the sampling of
the next first code) is recorded once as a CUDA graph over fixed-size key/value caches and replayed for
every frame; only the prompt (prefill) runs eagerly. Nothing in qwen_tts is modified: the prompt is
built by qwen-tts's own code (its `talker.generate` is intercepted just long enough to hand it over)
and the frames are decoded by its own codec.

Sampling uses the stock settings (repetition penalty on the first codebook, suppressed control codes,
no end code in the first two frames, temperature, top-k), but each draw is an exponential race
(argmax p/E, E ~ Exp(1)): the same distribution as `torch.multinomial`, without a host sync. A fixed
seed therefore gives repeatable output, but not the same output as the stock path. bfloat16 or
float32 only: in float16 the model never emits its end code.

The 12 Hz codec decoder is causal (causal convolutions, attention over a 72-frame window), so frames
can be decoded a few at a time as they arrive, each piece with the frames before it as left context
(`StreamingDecoder`).

Ideas taken from Pasidu Nethmina's fast_tts.py and live_voice.py (SemCon branch `pipeline`): sampling
inside the graph, the voice prompt's reference codes as decoder context in ICL mode, gating the leading
silence Qwen3-TTS produces (`SilenceTrimmer`) and a frame cap from the text length.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch

FRAME_RATE = 12.5  # codec frames per second; one frame is 1920 samples at 24 kHz

# Frame cap. Qwen3-TTS sometimes never emits its end code and talks on until max_new_tokens, which the
# model's generate_config sets to 8192 frames (11 minutes). The cap is CAP_FACTOR x the typical spoken
# length of the text plus CAP_EXTRA_S, which leaves room for the 0.3-1.2 s of leading silence.
# Typical length: 0.35 s per word, 0.22 s per CJK character, 0.15 s per punctuation pause
# (Pasidu's live_voice.expected_seconds). FLEURS Spanish clips (trimmed, xvector, 50 clips)
# measured 0.64-1.89x of it, median 1.14; Pasidu measured run-ons up to 3.45x.
SECONDS_PER_WORD = 0.35
SECONDS_PER_CJK_CHAR = 0.22
SECONDS_PER_PAUSE = 0.15
CAP_FACTOR = 2.5
CAP_EXTRA_S = 2.0

CONV_CONTEXT_FRAMES = 8  # left context for the codec's convolutional upsampler when streaming


def _is_cjk(c: str) -> bool:
    return "぀" <= c <= "ヿ" or "一" <= c <= "鿿" or "가" <= c <= "힯"


def speech_seconds(text: str) -> float:
    """Typical spoken length of `text`, from its words, CJK characters and punctuation."""
    cjk = sum(_is_cjk(c) for c in text)
    pauses = sum(1 for c in text if not c.isalnum() and not c.isspace() and not _is_cjk(c))
    spaced = "".join(" " if _is_cjk(c) else c for c in text)
    words = sum(1 for w in spaced.split() if any(c.isalnum() for c in w))
    return SECONDS_PER_WORD * words + SECONDS_PER_CJK_CHAR * cjk + SECONDS_PER_PAUSE * pauses


def max_frames_for_text(text: str) -> int:
    """Most codec frames a sentence may take before it is cut off as a run-on."""
    return math.ceil(FRAME_RATE * (CAP_FACTOR * speech_seconds(text) + CAP_EXTRA_S))


# Silence gate: frames more than this far below the speaker's speech level are silence. Qwen3-TTS
# output follows the loudness of the voice reference (FLEURS recordings peak around -55 dBFS, the
# JFK sample around -15), and its noise floor sits ~30 dB below the speech, so the gate must be
# relative: a fixed -35 dBFS gate cut most of the speech of quiet voices in the FLEURS evaluation.
TRIM_BELOW_SPEECH_DB = 25.0


def speech_level_db(wav: np.ndarray, sample_rate: int) -> float:
    """Speech level of a recording: the 95th percentile of its 20 ms frame levels, in dBFS."""
    hop = sample_rate // 50
    n = len(wav) // hop
    if n == 0:
        return -100.0
    rms = np.sqrt(np.mean(np.asarray(wav[: n * hop], dtype=np.float64).reshape(n, hop) ** 2, axis=1))
    return float(np.percentile(20 * np.log10(rms + 1e-10), 95))


class SilenceTrimmer:
    """Drops leading and trailing silence from streamed audio and shortens long pauses.

    Qwen3-TTS starts a cloned utterance with 0.3-1.2 s of near-silence and often ends with some.
    Audio is judged in 20 ms frames against `threshold_db` (dBFS; set it TRIM_BELOW_SPEECH_DB below
    the voice's speech level); quiet frames are held back until sound follows. Before the first sound
    only `lead_s` is kept, pauses inside the utterance are kept up to `max_pause_s` (the middle of a
    longer pause is cut), and `tail_s` is kept after the last sound. Feeding a whole waveform at once
    gives exactly the same result as streaming it. If no frame is ever loud, the audio is returned
    unchanged rather than dropped.
    """

    def __init__(
        self,
        sample_rate: int,
        threshold_db: float,
        lead_s: float = 0.1,
        tail_s: float = 0.15,
        max_pause_s: float = 0.5,
    ):
        self.frame = sample_rate // 50
        self.threshold = 10 ** (threshold_db / 20)
        self.lead, self.tail, self.max_pause = (int(s * sample_rate) for s in (lead_s, tail_s, max_pause_s))
        self.removed = 0  # samples dropped so far
        self._carry = np.zeros(0, np.float32)
        self._quiet: list[np.ndarray] = []
        self._started = False

    def push(self, wav: np.ndarray) -> np.ndarray:
        x = np.concatenate([self._carry, np.asarray(wav, dtype=np.float32)])
        n = len(x) // self.frame
        self._carry = x[n * self.frame :]
        if n == 0:
            return np.zeros(0, np.float32)
        frames = x[: n * self.frame].reshape(n, self.frame)
        loud = np.sqrt(np.mean(frames**2, axis=1)) >= self.threshold
        out: list[np.ndarray] = []
        for frame, is_loud in zip(frames, loud):
            if not is_loud:
                self._quiet.append(frame)
                continue
            if self._quiet:
                out.append(self._release_quiet())
            self._started = True
            out.append(frame)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        rest = np.concatenate(self._quiet + [self._carry])
        self._quiet, self._carry = [], np.zeros(0, np.float32)
        if not self._started:
            return rest
        self.removed += max(0, len(rest) - self.tail)
        return rest[: self.tail]

    def _release_quiet(self) -> np.ndarray:
        quiet = np.concatenate(self._quiet)
        self._quiet = []
        if not self._started:
            keep = quiet[len(quiet) - min(len(quiet), self.lead) :]
        elif len(quiet) > self.max_pause:
            head = self.max_pause // 2  # keep both edges: the end of one word and the onset of the next
            keep = np.concatenate([quiet[:head], quiet[len(quiet) - (self.max_pause - head) :]])
        else:
            keep = quiet
        self.removed += len(quiet) - len(keep)
        return keep


def trim_silence(wav: np.ndarray, sample_rate: int, threshold_db: float | None = None, **kwargs) -> np.ndarray:
    """`SilenceTrimmer` applied to a whole waveform; by default gated relative to its own speech level."""
    if threshold_db is None:
        threshold_db = speech_level_db(wav, sample_rate) - TRIM_BELOW_SPEECH_DB
    trimmer = SilenceTrimmer(sample_rate, threshold_db, **kwargs)
    return np.concatenate([trimmer.push(wav), trimmer.flush()])


class StreamingDecoder:
    """Codec frames in, audio out as soon as a chunk of frames is complete.

    The first chunk is `first_chunk` frames (small, for an early start), later ones `chunk` frames.
    Each chunk is decoded with up to `context` frames before it as left context (in ICL mode the voice
    prompt's reference codes come first, so even the first chunk has some) and only the new frames'
    audio is kept. The codec's transformer has 8 layers that each look 72 frames back, so the context
    must reach well past one window; on a 130-frame sentence the streamed audio against decoding it
    whole measured 25 dB SNR with 72 frames, 34 dB with 100 and 36 dB with 150 (the bfloat16 floor).

    `decode(frames, context)` turns frames (T, 16) into the audio of all but the first `context` of them.
    """

    def __init__(
        self,
        decode: Callable[[torch.Tensor, int], np.ndarray],
        samples_per_frame: int,
        prefix: torch.Tensor | None = None,
        first_chunk: int = 4,
        chunk: int = 8,
        context: int = 150,
    ):
        if first_chunk < 1 or chunk < 1 or context < 0:
            raise ValueError("Chunk sizes must be >= 1 and the context >= 0.")
        self._decode = decode
        self.hop = samples_per_frame
        self.first_chunk, self.chunk, self.context = first_chunk, chunk, context
        self._frames: list[torch.Tensor] = list(prefix) if prefix is not None else []
        self._start = len(self._frames)  # index of the sentence's first frame
        self._done = self._start  # frames already turned into audio
        self.chunks: list[tuple[int, int, int]] = []  # (first context frame, first new frame, end), sentence-relative

    @property
    def frames(self) -> int:
        return len(self._frames) - self._start

    def push(self, frame: torch.Tensor) -> np.ndarray | None:
        self._frames.append(frame)
        size = self.first_chunk if self._done == self._start else self.chunk
        return self._emit() if len(self._frames) - self._done >= size else None

    def flush(self) -> np.ndarray | None:
        return self._emit() if len(self._frames) > self._done else None

    def _emit(self) -> np.ndarray:
        end = len(self._frames)
        lo = max(0, self._done - self.context)
        wav = self._decode(torch.stack(self._frames[lo:end]), self._done - lo)
        self.chunks.append((lo - self._start, self._done - self._start, end - self._start))
        new, self._done = end - self._done, end
        return wav[: new * self.hop]


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    max_frames: int = 0
    frames: int = 0
    stopped: bool = False  # the model emitted its end code (False: cut at max_frames)


def supported(tts) -> bool:
    """Whether the fast path can run this loaded `qwen_tts.Qwen3TTSModel`."""
    talker = tts.model.talker
    return (
        torch.cuda.is_available()
        and talker.device.type == "cuda"
        and (talker.dtype in (torch.bfloat16, torch.float32) or float16_talker(tts))
    )


def float16_talker(tts) -> bool:
    """Whether `use_float16_talker` was applied (float16 talker layers, float32 code predictor)."""
    talker = tts.model.talker
    return talker.model.layers[0].mlp.down_proj.weight.dtype == torch.float16 and talker.code_predictor.dtype == torch.float32


def use_float16_talker(tts) -> None:
    """Run the 28-layer talker in float16 and keep the code predictor in float32 (load the model in float32).

    For GPUs without native bfloat16 (Turing: the server's Quadro RTX 6000/5000, T4), where the whole
    model otherwise runs in float32. Plain float16 fails because of the code predictor, not the talker:
    measured on the 0.6B model (9 Dec), the code predictor's residual stream reaches 63,776 in float32
    (layers 2-4), at the edge of float16's 65,504, so in float16 it overflows to inf/nan and the
    sampler breaks (stock path: a device assert; fast path: no end code). The talker's activations
    peak at ~1,100. The codec and the speaker encoder stay as loaded (float32).
    """
    talker = tts.model.talker
    cp = talker.code_predictor
    talker.half()
    cp.float()
    # qwen-tts casts the speaker encoder's mel input to the model's dtype, which now reads float16
    # (the first parameter is the talker's); the encoder stays float32, so its input is cast back.
    enc = getattr(tts.model, "speaker_encoder", None)
    if enc is not None and not getattr(enc, "_float32_input", False):
        enc.register_forward_pre_hook(
            lambda _mod, args: tuple(a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args))
        enc._float32_input = True
    text_embedding = talker.model.text_embedding
    if isinstance(text_embedding, _CpuTextEmbedding):  # not a registered submodule, so .half() missed it
        text_embedding.table.half()


class _CpuTextEmbedding(torch.nn.Module):
    """The talker's text embedding (151k x 2048, ~0.6 GB in bfloat16) kept in CPU memory.

    Only prompt building reads it, a few dozen rows per sentence. The CPU table is not a registered
    submodule, so a later `model.to("cuda")` cannot move it back.
    """

    def __init__(self, embedding: torch.nn.Embedding, device: torch.device):
        super().__init__()
        self.__dict__["table"] = embedding.to("cpu")
        self.target = device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table(ids.cpu()).to(self.target)


def move_text_embedding_to_cpu(tts) -> None:
    talker = tts.model.talker
    if not isinstance(talker.model.text_embedding, _CpuTextEmbedding):
        talker.model.text_embedding = _CpuTextEmbedding(talker.model.text_embedding, talker.device)
        torch.cuda.empty_cache()


class _PromptReady(Exception):
    def __init__(self, inputs: dict):
        super().__init__("prompt built")
        self.inputs = inputs


def _draw(scores: torch.Tensor, do_sample: bool, temperature: float, top_k: int) -> torch.Tensor:
    """One token (1, 1) from float32 scores (1, V): temperature, top-k, then an exponential race."""
    if not do_sample:
        return scores.argmax(-1, keepdim=True)
    values, indices = torch.topk(scores / temperature, top_k, dim=-1)
    race = values.softmax(-1) / torch.empty_like(values).exponential_()
    return indices.gather(-1, race.argmax(-1, keepdim=True))


class FastQwenTTS:
    """CUDA-graph voice-clone generation for a loaded `qwen_tts.Qwen3TTSModel`, one sentence at a time.

    The graph is captured in the constructor (a few seconds); `cache_tokens` bounds prompt + frames
    (the ICL prompt with a 10 s reference is ~150 tokens, a 20 s sentence 250 frames).
    """

    def __init__(self, tts, cache_tokens: int = 1024, text_embedding_on_cpu: bool = False):
        if not supported(tts):
            raise ValueError("The fast TTS path needs CUDA and a bfloat16 or float32 model.")
        self.tts = tts
        model = tts.model
        self.talker, self.cp = model.talker, model.talker.code_predictor
        self.codec = model.speech_tokenizer
        self.decoder = self.codec.model.decoder
        self.sample_rate = self.codec.get_output_sample_rate()
        self.samples_per_frame = int(self.decoder.total_upsample)
        if text_embedding_on_cpu:
            move_text_embedding_to_cpu(tts)

        params = tts._merge_generate_kwargs()
        if params["top_p"] < 1.0 or params["subtalker_top_p"] < 1.0:
            raise ValueError("The fast TTS path does not support top-p sampling.")
        self._params = params
        self._min_new_tokens = 2  # as Qwen3TTSForConditionalGeneration.generate
        talker_cfg = model.config.talker_config
        self.groups = talker_cfg.num_code_groups
        self.eos = talker_cfg.codec_eos_token_id
        vocab = talker_cfg.vocab_size

        dev, dt = self.talker.device, self.talker.dtype
        self._cp_dtype = self.cp.dtype  # float32 under use_float16_talker, else the talker's dtype
        hidden = self.talker.config.hidden_size
        self.cache_tokens = cache_tokens
        self.device = dev
        self.last = GenerationStats()

        from transformers.cache_utils import StaticCache

        self._talker_cache = StaticCache(config=self.talker.config, max_cache_len=cache_tokens)
        self._cp_cache = StaticCache(config=self.cp.config, max_cache_len=self.groups)
        # graph inputs, state and outputs: fixed addresses, updated in place
        self._positions = torch.arange(cache_tokens, device=dev)
        self._pos = torch.zeros(1, dtype=torch.long, device=dev)  # talker position of the next step
        self._step = torch.zeros(1, dtype=torch.long, device=dev)  # frames generated in this sentence
        self._token = torch.zeros(1, 1, dtype=torch.long, device=dev)  # first code of the frame to complete
        self._hidden = torch.zeros(1, 1, hidden, dtype=dt, device=dev)  # talker state after that code
        self._text = torch.zeros(1, cache_tokens, hidden, dtype=dt, device=dev)  # text input per step
        self._seen = torch.zeros(1, vocab, dtype=torch.bool, device=dev)  # for the repetition penalty
        self._codes = torch.zeros(1, self.groups, dtype=torch.long, device=dev)
        self._eos_mask = torch.zeros(1, vocab, dtype=torch.bool, device=dev)
        self._eos_mask[0, self.eos] = True
        self._suppress = torch.zeros(1, vocab, dtype=torch.bool, device=dev)
        self._suppress[0, vocab - 1024 :] = True  # control codes, except the end code
        self._suppress[0, self.eos] = False
        # code predictor: 2-token prefill (talker state, first code), then 14 single steps
        ar = torch.arange(self.groups, device=dev)
        prefill_mask = (ar[None, :] <= torch.arange(2, device=dev)[:, None])[None, None]
        self._cp_masks = [prefill_mask] + [(ar <= g + 1)[None, None, None, :] for g in range(1, self.groups - 1)]
        self._cp_positions = [torch.arange(2, device=dev)] + [
            torch.tensor([g + 1], device=dev) for g in range(1, self.groups - 1)
        ]
        self._graph = None
        self._capture()

    @torch.inference_mode()
    def _capture(self) -> None:
        # On the model's own GPU, whichever is current (multi-GPU servers put models on cuda:N).
        with torch.cuda.device(self.device):
            # One eager prefill allocates the static caches outside the graph's memory pool.
            self._prefill(torch.zeros_like(self._hidden))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):  # cuBLAS handles and workspaces must exist before capture
                    self._frame()
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._frame()
            torch.cuda.synchronize()

    def _sample_first_code(self, logits: torch.Tensor) -> torch.Tensor:
        p = self._params
        scores = logits.float()
        r = p["repetition_penalty"]
        scores = torch.where(self._seen, torch.where(scores < 0, scores * r, scores / r), scores)
        scores = scores.masked_fill(self._suppress, float("-inf"))
        scores = scores.masked_fill(self._eos_mask & (self._step < self._min_new_tokens), float("-inf"))
        token = _draw(scores, p["do_sample"], p["temperature"], p["top_k"])
        self._seen.scatter_(1, token, True)
        return token

    def _sample_sub_code(self, logits: torch.Tensor) -> torch.Tensor:
        p = self._params
        return _draw(logits.float(), p["subtalker_dosample"], p["subtalker_temperature"], p["subtalker_top_k"])

    def _prefill(self, embeds: torch.Tensor) -> None:
        n = embeds.shape[1]
        mask = torch.zeros(1, 1, n, self.cache_tokens, dtype=torch.bool, device=self.device)
        mask[0, 0, :, :n] = torch.ones(n, n, dtype=torch.bool, device=self.device).tril()
        positions = torch.arange(n, device=self.device)
        h = self.talker.model(
            inputs_embeds=embeds, attention_mask=mask, past_key_values=self._talker_cache, use_cache=True,
            cache_position=positions, position_ids=positions.view(1, 1, -1).expand(3, 1, -1),
        ).last_hidden_state
        self._seen.zero_()
        self._step.zero_()
        self._pos.fill_(n)
        self._hidden.copy_(h[:, -1:])
        self._token.copy_(self._sample_first_code(self.talker.codec_head(h[:, -1])))

    def _frame(self) -> None:
        """Complete the current frame's 15 codes, take the talker step, sample the next first code."""
        talker, cp = self.talker, self.cp
        first = talker.get_input_embeddings()(self._token)
        out = cp(inputs_embeds=torch.cat((self._hidden, first), 1).to(self._cp_dtype), past_key_values=self._cp_cache,
                 use_cache=True, attention_mask=self._masks(self._cp_masks[0]), cache_position=self._cp_positions[0])
        code = self._sample_sub_code(out.logits[:, -1])
        codes, embeds = [code], [first, cp.get_input_embeddings()[0](code)]
        for g in range(1, self.groups - 1):
            out = cp(input_ids=code, past_key_values=self._cp_cache, use_cache=True, generation_steps=g,
                     attention_mask=self._masks(self._cp_masks[g]), cache_position=self._cp_positions[g])
            code = self._sample_sub_code(out.logits[:, -1])
            codes.append(code)
            embeds.append(cp.get_input_embeddings()[g](code))
        # one sum over the 16 code embeddings, as stock (sequential bfloat16 adds round differently)
        if self._cp_dtype == self._hidden.dtype:
            x = torch.cat(embeds, 1).sum(1, keepdim=True) + self._text.index_select(1, self._step)
        else:  # float16 talker, float32 code predictor: add in float32, feed the talker float16
            x = torch.cat([e.float() for e in embeds], 1).sum(1, keepdim=True) + self._text.index_select(1, self._step).float()
            x = x.to(self._hidden.dtype)
        h = talker.model(
            inputs_embeds=x, attention_mask=(self._positions <= self._pos).view(1, 1, 1, -1),
            past_key_values=self._talker_cache, use_cache=True,
            cache_position=self._pos, position_ids=self._pos.view(1, 1, 1).expand(3, 1, 1),
        ).last_hidden_state
        self._codes.copy_(torch.cat([self._token] + codes, 1))
        self._step.add_(1)
        self._pos.add_(1)
        self._hidden.copy_(h[:, -1:])
        self._token.copy_(self._sample_first_code(talker.codec_head(h[:, -1])))

    @staticmethod
    def _masks(mask: torch.Tensor) -> dict:
        return {"full_attention": mask, "sliding_attention": mask}

    def _prompt(self, text: str, language: str, voice: list) -> dict:
        """The talker inputs qwen-tts builds for `generate_voice_clone(text, language, voice)`."""
        tts, talker = self.tts, self.talker
        if len(voice) != 1:
            raise ValueError("The fast TTS path takes one voice prompt.")
        tts._validate_languages([language])
        input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        ref_text = voice[0].ref_text
        ref_ids = [tts._tokenize_texts([tts._build_ref_text(ref_text)])[0] if ref_text else None]

        def hand_over(**inputs):
            raise _PromptReady(inputs)

        patched = talker.__dict__.get("generate")
        talker.generate = hand_over
        try:
            tts.model.generate(
                input_ids=input_ids, ref_ids=ref_ids, voice_clone_prompt=tts._prompt_items_to_voice_clone_prompt(voice),
                languages=[language], non_streaming_mode=False, **self._params,
            )
        except _PromptReady as ready:
            return ready.inputs
        finally:
            if patched is None:
                del talker.generate
            else:
                talker.generate = patched
        raise RuntimeError("qwen-tts did not call talker.generate().")

    @torch.inference_mode()
    def frames(self, text: str, language: str, voice: list, max_frames: int | None = None) -> Iterator[torch.Tensor]:
        """Codec frames (16 codes each, on the GPU) as they are generated. `language` is Qwen's name, e.g. "Spanish"."""
        inputs = self._prompt(text, language, voice)
        # under use_float16_talker the prompt mixes float32 code-predictor embeddings in, so it comes out float32
        embeds = inputs["inputs_embeds"].to(self._hidden.dtype)
        n = embeds.shape[1]
        limit = min(max_frames or max_frames_for_text(text), self.cache_tokens - n)
        if limit < 1:
            raise ValueError(f"Prompt of {n} tokens does not fit the {self.cache_tokens}-token cache.")
        trailing = inputs["trailing_text_hidden"][:, : self.cache_tokens]
        self._text[:, : trailing.shape[1]] = trailing
        self._text[:, trailing.shape[1] :] = inputs["tts_pad_embed"]
        self._prefill(embeds)
        self.last = stats = GenerationStats(prompt_tokens=n, max_frames=limit)
        while stats.frames < limit:
            if int(self._token) == self.eos:  # the one host sync per frame
                stats.stopped = True
                break
            self._graph.replay()
            stats.frames += 1
            yield self._codes[0].clone()

    @torch.inference_mode()
    def _decode_new(self, frames: torch.Tensor, context: int) -> np.ndarray:
        """Audio of frames[context:], with frames[:context] as left context.

        The codec decoder's forward split in two: the transformer runs over all frames (~25 ms however
        many, up to ~150), the convolutional upsampler (~4 ms per frame) only over the new frames plus
        CONV_CONTEXT_FRAMES, which covers its receptive field (SNR saturated at 4 frames).
        """
        dec = self.decoder
        hidden = dec.pre_conv(dec.quantizer.decode(frames.T.unsqueeze(0).clamp(min=0))).transpose(1, 2)
        hidden = dec.pre_transformer(inputs_embeds=hidden).last_hidden_state.permute(0, 2, 1)
        keep = min(context, CONV_CONTEXT_FRAMES)
        wav = hidden[..., context - keep :]
        for blocks in dec.upsample:
            for block in blocks:
                wav = block(wav)
        for block in dec.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1)[0, 0, keep * self.samples_per_frame :].float().cpu().numpy()

    @staticmethod
    def _reference_codes(voice: list) -> torch.Tensor | None:
        item = voice[0]
        return item.ref_code if item.icl_mode and item.ref_code is not None else None

    @torch.inference_mode()
    def generate(self, text: str, language: str, voice: list, max_frames: int | None = None) -> np.ndarray:
        """One sentence, decoded whole exactly as qwen-tts decodes it (24 kHz float32)."""
        frames = list(self.frames(text, language, voice, max_frames))
        if not frames:
            return np.zeros(0, np.float32)
        codes = torch.stack(frames)
        ref = self._reference_codes(voice)
        if ref is not None:
            codes = torch.cat([ref.to(codes.device), codes])
        wavs, _ = self.codec.decode([{"audio_codes": codes}])
        wav = wavs[0]
        if ref is not None:  # drop the reference audio, as generate_voice_clone does
            wav = wav[int(len(ref) / max(len(codes), 1) * wav.shape[0]) :]
        return np.asarray(wav, dtype=np.float32)

    @torch.inference_mode()
    def stream(
        self,
        text: str,
        language: str,
        voice: list,
        max_frames: int | None = None,
        first_chunk: int = 4,
        chunk: int = 8,
        context: int = 150,
    ) -> Iterator[np.ndarray]:
        """One sentence as consecutive 24 kHz float32 pieces, each ready as soon as its frames are."""
        ref = self._reference_codes(voice)
        decoder = StreamingDecoder(
            self._decode_new, self.samples_per_frame,
            prefix=ref.to(self.device) if ref is not None else None,
            first_chunk=first_chunk, chunk=chunk, context=context,
        )
        for frame in self.frames(text, language, voice, max_frames):
            wav = decoder.push(frame)
            if wav is not None:
                yield wav
        wav = decoder.flush()
        if wav is not None:
            yield wav
