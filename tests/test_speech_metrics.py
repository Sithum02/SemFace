# Copied from D:/FYP/SemCon/Speech/tests/test_metrics.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import math

import pytest

from semface.speech.evaluation.metrics import normalize_text


def test_normalization_ignores_case_and_punctuation():
    assert normalize_text("¿Qué tal, Señor García?") == "qué tal señor garcía"
    assert normalize_text("And so, my fellow Americans...") == "and so my fellow americans"


def test_normalization_keeps_accents_and_digits():
    assert normalize_text("Año 2026") == "año 2026"


def test_wer_counts_words_not_formatting():
    pytest.importorskip("jiwer")
    from semface.speech.evaluation.metrics import word_error_rate

    assert word_error_rate(["Hello, world!"], ["hello world"]) == 0.0
    assert word_error_rate(["one two three four"], ["one two four"]) == pytest.approx(25.0)


def test_wer_skips_empty_references_and_scores_empty_hypotheses():
    pytest.importorskip("jiwer")
    from semface.speech.evaluation.metrics import word_error_rate

    assert math.isnan(word_error_rate(["..."], ["anything"]))
    assert word_error_rate(["one two", "three"], ["one two", ""]) == pytest.approx(100 / 3)


def test_bleu_is_100_for_identical_text():
    pytest.importorskip("sacrebleu")
    from semface.speech.evaluation.metrics import bleu, chrf

    text = ["Y así, mis compatriotas estadounidenses, no pregunten lo que su país puede hacer por ustedes."]
    assert bleu(text, text) == pytest.approx(100.0)
    assert chrf(text, text) == pytest.approx(100.0)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
