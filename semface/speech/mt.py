"""Machine translation with NLLB-200 (any-to-any) or MarianMT (one model per language pair).

Text is translated sentence by sentence rather than as one long string: each sentence keeps its
timestamps (needed later for lip-sync), and NLLB degrades on inputs near its 512-token limit.

NLLB runs either in PyTorch (`nllb`) or in CTranslate2 (`nllb-ct2`). The CTranslate2 copy, int8 on
the CPU by default, is for the live pipeline: there ASR, MT and TTS stay loaded together, and they only
fit in 4 GB of VRAM if the translation model takes none of it.
"""

import hashlib
import os
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# NLLB and opus-mt repos publish only pytorch_model.bin. When transformers loads a .bin it starts
# a non-daemon thread that downloads a 2.4 GB safetensors conversion from a pull-request branch,
# and the process cannot exit until it finishes. `use_safetensors=False` does not stop it; this
# variable does. The .bin is read with torch.load(weights_only=True), so it cannot execute code.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

from .config import MTConfig
from .languages import get_language
from .phrases import lookup, one_sentence
from .segments import split_sentences


class _Translator:
    """Shared interface: subclasses implement `_translate` for a flat list of single sentences."""

    config: MTConfig

    def translate(self, text: str, source: str, target: str) -> str:
        return self.translate_batch([text], source, target)[0]

    def translate_batch(self, texts: list[str], source: str, target: str) -> list[str]:
        """Translate each text one sentence at a time and rejoin.

        A text can hold several sentences even after `group_sentences`, because Whisper sometimes
        returns two sentences as one segment. Given two sentences at once, NLLB sometimes translates
        only the first and silently drops the rest (found in the FLEURS evaluation, docs/04_results.md).
        """
        pieces = [split_sentences(text) for text in texts]
        sentences = [s for sentences in pieces for s in sentences]
        # A call's short phrases come from a table: the model adds words to them (phrases.py).
        flat = [lookup(s, source, target) for s in sentences]
        rest = [i for i, done in enumerate(flat) if done is None]
        if rest:
            for i, text in zip(rest, self._translate([sentences[i] for i in rest], source, target)):
                flat[i] = one_sentence(sentences[i], text)
        joiner = "" if target in ("zh", "ja") else " "
        out, i = [], 0
        for sentences in pieces:
            out.append(joiner.join(flat[i : i + len(sentences)]))
            i += len(sentences)
        return out

    def _translate(self, sentences: list[str], source: str, target: str) -> list[str]:
        raise NotImplementedError

    def close(self):
        del self.model


class _Seq2SeqTranslator(_Translator):
    """A Hugging Face seq2seq model run in PyTorch."""

    def __init__(self, model_name: str, config: MTConfig):
        self.config = config
        self.device = config.device if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype)
        self.model.to(self.device).eval()

    def _generate(self, texts: list[str], **generate_kwargs) -> list[str]:
        outputs: list[str] = []
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i : i + self.config.batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.inference_mode():
                tokens = self.model.generate(
                    **inputs,
                    num_beams=self.config.num_beams,
                    max_new_tokens=self.config.max_new_tokens,
                    **generate_kwargs,
                )
            outputs.extend(self.tokenizer.batch_decode(tokens, skip_special_tokens=True))
        return outputs


class NLLBTranslator(_Seq2SeqTranslator):
    def __init__(self, config: MTConfig | None = None):
        config = config or MTConfig()
        super().__init__(config.model, config)

    def _translate(self, texts: list[str], source: str, target: str) -> list[str]:
        self.tokenizer.src_lang = get_language(source).nllb
        target_token = self.tokenizer.convert_tokens_to_ids(get_language(target).nllb)
        return self._generate(texts, forced_bos_token_id=target_token)


class NLLBCT2Translator(_Translator):
    """NLLB run by CTranslate2: int8 on the CPU by default (see `MTConfig.ct2_*`).

    The Hugging Face model is converted once, on first use, into `<HF_HOME>/ctranslate2/<model>-<type>`
    and loaded from there afterwards. Converting once and caching follows Imansha's Opus-MT loader in
    LivePortrait-encodec/webrtc_conference/translator.py.
    """

    def __init__(self, config: MTConfig | None = None):
        import ctranslate2
        from transformers import NllbTokenizerFast

        self.config = config or MTConfig(backend="nllb-ct2")
        self.device = self.config.ct2_device
        index = self.config.ct2_device_index
        if self.device.startswith("cuda:"):  # "cuda:N" is accepted too
            self.device, index = "cuda", int(self.device.split(":", 1)[1])
        path = ensure_ct2_model(self.config.model, self.config.ct2_compute_type)
        # Named outright: the folder's config.json is CTranslate2's, not a transformers model config.
        # Without a transformers version in that config, transformers 4.57 warns that the tokenizer may
        # need its Mistral regex fix; NLLB's does not, and saying so explicitly silences the false alarm.
        self.tokenizer = NllbTokenizerFast.from_pretrained(str(path), fix_mistral_regex=False)
        self.model = ctranslate2.Translator(
            str(path),
            device=self.device,
            device_index=index,
            compute_type=self.config.ct2_compute_type,
            intra_threads=self.config.ct2_cpu_threads,
        )

    def _translate(self, texts: list[str], source: str, target: str) -> list[str]:
        if not texts:
            return []
        self.tokenizer.src_lang = get_language(source).nllb
        # CTranslate2 takes token strings: "eng_Latn ▁And ▁so ... </s>", the same input the PyTorch model gets.
        ids = self.tokenizer(texts, truncation=True).input_ids
        source_tokens = [self.tokenizer.convert_ids_to_tokens(x) for x in ids]
        results = self.model.translate_batch(
            source_tokens,
            target_prefix=[[get_language(target).nllb]] * len(texts),
            beam_size=self.config.num_beams,
            max_batch_size=self.config.batch_size,
            max_decoding_length=self.config.max_new_tokens,
        )
        # Each hypothesis starts with the target-language token, dropped here as a special token.
        hypotheses = [self.tokenizer.convert_tokens_to_ids(r.hypotheses[0]) for r in results]
        return self.tokenizer.batch_decode(hypotheses, skip_special_tokens=True)


class MarianTranslator(_Seq2SeqTranslator):
    """Loads `Helsinki-NLP/opus-mt-{source}-{target}`; fixed to the pair it was created for."""

    def __init__(self, source: str, target: str, config: MTConfig | None = None):
        config = config or MTConfig(backend="marian")
        self.pair = (source, target)
        super().__init__(f"Helsinki-NLP/opus-mt-{source}-{target}", config)

    def _translate(self, texts: list[str], source: str, target: str) -> list[str]:
        if (source, target) != self.pair:
            raise ValueError(f"This Marian model translates {self.pair[0]}->{self.pair[1]}, not {source}->{target}.")
        return self._generate(texts)


# Copied next to the converted model so that the tokenizer loads from the same folder, offline.
_NLLB_TOKENIZER_FILES = ["sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def ct2_model_dir(model_name: str, compute_type: str) -> Path:
    """Where the CTranslate2 copy of `model_name` is cached: `<HF_HOME>/ctranslate2/<name>-<weight type>`,
    e.g. `D:/FYP/hf_cache/ctranslate2/nllb-200-distilled-600M-int8`.

    A local folder (a fine-tuned model, often named `best` or `last`) is named after its parent and
    itself plus a fingerprint of its absolute path and weight files, so two `best` folders, or a folder
    retrained in place, never share a stale conversion: `nllb600-best-1a2b3c4d-int8`.
    """
    from huggingface_hub.constants import HF_HOME

    parts = model_name.rstrip("/\\").replace("\\", "/").split("/")
    name = parts[-1]
    if os.path.isdir(model_name):
        name = f"{parts[-2]}-{name}-{_folder_fingerprint(Path(model_name))}" if len(parts) > 1 else             f"{name}-{_folder_fingerprint(Path(model_name))}"
    return Path(HF_HOME) / "ctranslate2" / f"{name}-{_ct2_quantization(compute_type)}"


def _folder_fingerprint(folder: Path) -> str:
    h = hashlib.sha1(str(folder.resolve()).encode())
    for f in sorted(folder.glob("*")):
        if f.is_file() and f.suffix in (".safetensors", ".bin", ".json"):
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:8]


def ensure_ct2_model(model_name: str, compute_type: str = "int8") -> Path:
    """Convert `model_name` to CTranslate2 unless a converted copy is cached; return its folder.

    The conversion loads the full PyTorch model into system memory (~2.5 GB for NLLB-600M, about a
    minute). It writes to a temporary folder that is renamed only when complete, so an interrupted
    conversion is never mistaken for a finished one.
    """
    out = ct2_model_dir(model_name, compute_type)
    if (out / "model.bin").exists():
        return out
    from ctranslate2.converters import TransformersConverter

    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    TransformersConverter(_local_snapshot(model_name), copy_files=_NLLB_TOKENIZER_FILES).convert(
        str(partial), quantization=_ct2_quantization(compute_type), force=True
    )
    shutil.rmtree(out, ignore_errors=True)
    partial.rename(out)
    return out


def _local_snapshot(model_name: str) -> str:
    """The model's folder in the Hugging Face cache if it is downloaded, else its Hub name.

    Given a Hub name, transformers 4.57 queries the Hub while loading the tokenizer (a Mistral-regex
    check), which fails with HF_HUB_OFFLINE=1 even when every file is cached; a local folder skips it.
    """
    if os.path.isdir(model_name):
        return model_name
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(model_name, local_files_only=True)
    except LocalEntryNotFoundError:
        return model_name


def _ct2_quantization(compute_type: str) -> str:
    """Weight type to store: the first part of the compute type ("int8_float16" -> "int8"); full
    precision for "default"/"auto", which CTranslate2 then converts when it loads the model."""
    quantization = compute_type.split("_")[0]
    return quantization if quantization in ("int8", "int16", "float16", "bfloat16", "float32") else "float32"


def create_translator(config: MTConfig, source: str, target: str) -> _Translator:
    if config.backend == "nllb":
        return NLLBTranslator(config)
    if config.backend == "nllb-ct2":
        return NLLBCT2Translator(config)
    if config.backend == "marian":
        return MarianTranslator(source, target, config)
    raise ValueError(f"Unknown MT backend '{config.backend}'. Use 'nllb', 'nllb-ct2' or 'marian'.")
