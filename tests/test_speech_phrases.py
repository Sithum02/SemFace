"""Short phrases never reach the translation model (semface/speech/phrases.py), and it may not add to short sentences."""
import pytest

from semface.speech.mt import _Translator
from semface.speech.phrases import _PHRASES, LANGUAGES, lookup, one_sentence


@pytest.mark.parametrize("text, src, tgt, want", [
    ("Hello.", "en", "es", "Hola."),
    ("hello", "en", "fr", "Bonjour."),
    ("Thank you.", "en", "es", "Gracias."),
    ("No.", "en", "fr", "Non."),
    ("¡Hola!", "es", "en", "Hello."),
    ("Gracias.", "es", "en", "Thank you."),
    ("Ça va ?", "fr", "en", "How are you?"),
    ("Ça va.", "fr", "es", "Estoy bien."),
    ("S’il te plaît", "fr", "en", "Please."),
    ("What is your name", "en", "es", "¿Cómo te llamas?"),
    ("No, thank you.", "en", "es", "No, gracias."),
    ("Hello, good morning.", "en", "fr", "Bonjour, bonjour."),
    ("Hi, how are you?", "en", "es", "Hola, ¿cómo estás?"),
    ("Yes, I understand.", "en", "fr", "Oui, je comprends."),
])
def test_lookup(text, src, tgt, want):
    assert lookup(text, src, tgt).lower() == want.lower()


@pytest.mark.parametrize("text", ["I am your mother.", "Hello, my name is Sam.", "", "...", "How are you, and where is my book?", "no thank"])
def test_other_sentences_go_to_the_model(text):
    assert lookup(text, "en", "es") is None


def test_unknown_languages_go_to_the_model():
    assert lookup("Hello.", "en", "de") is None
    assert lookup("Hallo.", "de", "en") is None
    assert lookup("Hello.", "en", "en") is None


def test_every_phrase_has_all_languages():
    for lang in LANGUAGES:
        assert len(_PHRASES[lang]) > 100
        for row in _PHRASES[lang].values():
            assert set(row) == set(LANGUAGES) and all(row.values())


@pytest.mark.parametrize("source, got, want", [
    ("Oh, hello Sam.", "Hola, Sam. ¿Cómo estás?", "Hola, Sam."),
    ("Yes please.", "Por favor, por favor.", "Por favor."),
    ("Where is he?", "¿Dónde está? ¿Dónde está?", "¿Dónde está?"),
    ("Where is he?", "- ¿Dónde está? - Aquí.", "¿Dónde está?"),
    ("No, no, no, stop it.", "No, no, no, para.", "No, no, no, para."),
    ("I told him that we would come later today.", "Se lo dije. Vendremos hoy.", "Se lo dije. Vendremos hoy."),
])
def test_one_sentence(source, got, want):
    assert one_sentence(source, got) == want


class _Fake(_Translator):
    def __init__(self):
        self.seen = []

    def _translate(self, sentences, source, target):
        self.seen += sentences
        return [f"[{s}] Más." for s in sentences]


def test_translator_sends_only_the_rest_to_the_model():
    mt = _Fake()
    out = mt.translate_batch(["Hello. This is my sister.", "Thank you.", ""], "en", "es")
    assert mt.seen == ["This is my sister."]
    assert out == ["Hola. [This is my sister.]", "Gracias.", ""] or out == ["Hola. [This is my sister.] Más.", "Gracias.", ""]
