# Copied from D:/FYP/SemCon/Speech/tests/test_mt.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

"""The CTranslate2 NLLB backend, wired with stand-ins for the model and tokenizer (no downloads)."""

from pathlib import Path

import pytest

from semface.speech import mt
from semface.speech.__main__ import _build_parser
from semface.speech.config import MTConfig, PipelineConfig
from semface.speech.evaluation.runner import EvalConfig


class _FakeTokenizer:
    """Splits on spaces and echoes ids as tokens, like a sentencepiece tokenizer would round-trip."""

    def __init__(self):
        self.src_lang = None

    def __call__(self, texts, truncation=True):
        class Encoding:
            input_ids = [[self.src_lang] + text.split() + ["</s>"] for text in texts]

        return Encoding()

    def convert_ids_to_tokens(self, ids):
        return list(ids)

    def convert_tokens_to_ids(self, tokens):
        return list(tokens)

    def batch_decode(self, sequences, skip_special_tokens=True):
        special = {"spa_Latn", "eng_Latn", "</s>"}
        return [" ".join(t for t in seq if not (skip_special_tokens and t in special)) for seq in sequences]


class _FakeCT2:
    """Returns each source sentence upper-cased, after the forced target-language token."""

    def __init__(self):
        self.calls = []

    def translate_batch(self, source, target_prefix, **kwargs):
        self.calls.append({"source": source, "target_prefix": target_prefix, **kwargs})

        class Result:
            def __init__(self, hypothesis):
                self.hypotheses = [hypothesis]

        return [Result(prefix + [t.upper() for t in tokens[1:-1]]) for tokens, prefix in zip(source, target_prefix)]


def _stub_translator(config: MTConfig) -> mt.NLLBCT2Translator:
    translator = object.__new__(mt.NLLBCT2Translator)
    translator.config, translator.tokenizer, translator.model = config, _FakeTokenizer(), _FakeCT2()
    return translator


def test_ct2_translator_passes_language_tokens_and_decoding_settings():
    translator = _stub_translator(MTConfig(backend="nllb-ct2", num_beams=1, batch_size=4, max_new_tokens=64))
    assert translator.translate_batch(["The cat sleeps. Who is he?"], "en", "es") == ["THE CAT SLEEPS. WHO IS HE?"]
    (call,) = translator.model.calls
    # one sentence per input to the model, each starting with the source-language token
    assert call["source"] == [["eng_Latn", "The", "cat", "sleeps.", "</s>"], ["eng_Latn", "Who", "is", "he?", "</s>"]]
    assert call["target_prefix"] == [["spa_Latn"], ["spa_Latn"]]
    assert (call["beam_size"], call["max_batch_size"], call["max_decoding_length"]) == (1, 4, 64)


def test_ct2_translator_handles_empty_input():
    translator = _stub_translator(MTConfig(backend="nllb-ct2"))
    assert translator.translate_batch([], "en", "es") == []
    assert translator.model.calls == []


def test_create_translator_dispatches_nllb_ct2(monkeypatch):
    monkeypatch.setattr(mt, "NLLBCT2Translator", lambda config: ("ct2", config))
    config = MTConfig(backend="nllb-ct2")
    assert mt.create_translator(config, "en", "es") == ("ct2", config)
    with pytest.raises(ValueError, match="nllb-ct2"):
        mt.create_translator(MTConfig(backend="nope"), "en", "es")


def test_ct2_cache_dir_is_under_hf_home(monkeypatch, tmp_path):
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(tmp_path))
    expected = tmp_path / "ctranslate2" / "nllb-200-distilled-600M-int8"
    assert mt.ct2_model_dir("facebook/nllb-200-distilled-600M", "int8") == expected
    assert mt.ct2_model_dir("facebook/nllb-200-distilled-600M", "int8_float16") == expected
    assert mt.ct2_model_dir("facebook/nllb-200-distilled-600M", "default").name == "nllb-200-distilled-600M-float32"


def test_ct2_model_is_converted_once_and_reused(monkeypatch, tmp_path):
    pytest.importorskip("ctranslate2")      # server-side package; the laptops do not have it
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(tmp_path))
    monkeypatch.setattr(mt, "_local_snapshot", lambda name: name)
    conversions = []

    class FakeConverter:
        def __init__(self, model_name, copy_files=None):
            self.model_name, self.copy_files = model_name, copy_files

        def convert(self, output_dir, quantization=None, force=False):
            conversions.append((self.model_name, quantization, Path(output_dir).name))
            Path(output_dir).mkdir(parents=True)
            (Path(output_dir) / "model.bin").write_bytes(b"")
            return output_dir

    monkeypatch.setattr("ctranslate2.converters.TransformersConverter", FakeConverter)
    first = mt.ensure_ct2_model("facebook/nllb-200-distilled-600M", "int8")
    second = mt.ensure_ct2_model("facebook/nllb-200-distilled-600M", "int8")
    assert first == second == tmp_path / "ctranslate2" / "nllb-200-distilled-600M-int8"
    assert (first / "model.bin").exists()
    # written to a temporary folder first, renamed when complete
    assert conversions == [("facebook/nllb-200-distilled-600M", "int8", "nllb-200-distilled-600M-int8.partial")]
    assert not (tmp_path / "ctranslate2" / "nllb-200-distilled-600M-int8.partial").exists()


@pytest.mark.parametrize("command", [["translate", "in.wav", "--from", "en", "--to", "es"], ["evaluate"]])
def test_cli_accepts_ct2_backend_and_reference_conditioning(command):
    args = _build_parser().parse_args(command + ["--mt", "nllb-ct2", "--condition-reference"])
    assert args.mt == "nllb-ct2" and args.condition_reference
    assert not _build_parser().parse_args(command).condition_reference


def test_reference_conditioning_is_off_by_default_and_named_in_eval_runs():
    assert PipelineConfig().reference_condition is False
    config = EvalConfig()
    baseline = config.default_output_dir()
    config.pipeline.reference_condition = True
    assert config.default_output_dir().name == baseline.name + "_refcond"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_ct2_cache_dir_of_a_local_folder_is_unique_and_follows_its_weights(monkeypatch, tmp_path):
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(tmp_path / "hf"))
    a, b = tmp_path / "nllb600" / "best", tmp_path / "nllb13" / "best"
    for d in (a, b):
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"x")
    da, db = mt.ct2_model_dir(str(a), "int8"), mt.ct2_model_dir(str(b), "int8")
    assert da.name.startswith("nllb600-best-") and da.name.endswith("-int8")
    assert db.name.startswith("nllb13-best-") and da != db
    (a / "model.safetensors").write_bytes(b"retrained, a different size")
    assert mt.ct2_model_dir(str(a), "int8") != da          # retrained in place: converted again
    assert mt.ct2_model_dir(str(a), "int8_float16") == mt.ct2_model_dir(str(a), "int8")
