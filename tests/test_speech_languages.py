# Copied from D:/FYP/SemCon/Speech/tests/test_languages.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import pytest

from semface.speech.languages import LANGUAGES, get_language, tts_languages


def test_lookup_is_case_insensitive():
    assert get_language("ES").nllb == "spa_Latn"


def test_unknown_language_lists_supported_codes():
    with pytest.raises(ValueError, match="Supported:"):
        get_language("xx")


def test_every_qwen_language_is_translatable():
    for code in tts_languages("qwen"):
        assert LANGUAGES[code].nllb


def test_qwen_supports_the_ten_documented_languages():
    assert sorted(tts_languages("qwen")) == sorted(["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"])


def test_xtts_supports_seventeen_languages():
    assert len(tts_languages("xtts")) == 17


def test_sinhala_is_source_only():
    si = get_language("si")
    assert si.nllb == "sin_Sinh"
    assert si.qwen_tts is None and si.xtts is None


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
