"""One registry mapping each language to the code every stage of the pipeline expects.

Each model family names languages differently:
    Whisper (ASR)    ISO 639-1        "es"
    NLLB-200 (MT)    FLORES-200       "spa_Latn"
    Qwen3-TTS        English name     "Spanish"
    XTTS-v2          ISO-like code    "es"  (Chinese is "zh-cn")
A `None` TTS code means that backend cannot speak the language (it can still be a source language).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    nllb: str
    qwen_tts: str | None
    xtts: str | None


_LANGUAGES = [
    Language("en", "English", "eng_Latn", "English", "en"),
    Language("es", "Spanish", "spa_Latn", "Spanish", "es"),
    Language("fr", "French", "fra_Latn", "French", "fr"),
    Language("de", "German", "deu_Latn", "German", "de"),
    Language("it", "Italian", "ita_Latn", "Italian", "it"),
    Language("pt", "Portuguese", "por_Latn", "Portuguese", "pt"),
    Language("ru", "Russian", "rus_Cyrl", "Russian", "ru"),
    Language("zh", "Chinese", "zho_Hans", "Chinese", "zh-cn"),
    Language("ja", "Japanese", "jpn_Jpan", "Japanese", "ja"),
    Language("ko", "Korean", "kor_Hang", "Korean", "ko"),
    Language("pl", "Polish", "pol_Latn", None, "pl"),
    Language("tr", "Turkish", "tur_Latn", None, "tr"),
    Language("nl", "Dutch", "nld_Latn", None, "nl"),
    Language("cs", "Czech", "ces_Latn", None, "cs"),
    Language("ar", "Arabic", "arb_Arab", None, "ar"),
    Language("hu", "Hungarian", "hun_Latn", None, "hu"),
    Language("hi", "Hindi", "hin_Deva", None, "hi"),
    Language("si", "Sinhala", "sin_Sinh", None, None),
    Language("ta", "Tamil", "tam_Taml", None, None),
]

LANGUAGES: dict[str, Language] = {lang.code: lang for lang in _LANGUAGES}


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code.lower()]
    except KeyError:
        supported = ", ".join(sorted(LANGUAGES))
        raise ValueError(f"Unsupported language '{code}'. Supported: {supported}") from None


def tts_languages(backend: str) -> list[str]:
    """Codes of the languages a TTS backend ('qwen' or 'xtts') can speak."""
    attr = {"qwen": "qwen_tts", "xtts": "xtts"}[backend]
    return [lang.code for lang in _LANGUAGES if getattr(lang, attr) is not None]
