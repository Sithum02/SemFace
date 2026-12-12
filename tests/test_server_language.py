"""The relay does not translate what is not in the speaker's language (SpeakerPipeline._in_language)."""
import threading
from types import SimpleNamespace

import pytest

from semface.server.config import ServerConfig
from semface.server.speaker import SpeakerPipeline
from semface.speech.live.units import SourceUnit


class _Loop:
    def call_soon_threadsafe(self, fn, *args):
        fn(*args)


def _pipeline(probabilities, speaks="en", floor=0.1, identified=None, trust=0.5, **cfg):
    sent = []
    s = object.__new__(SpeakerPipeline)
    s.cfg = ServerConfig(fake_models=True, asr_min_language=floor, **cfg)
    s.room, s.peer_id, s.speaks, s.loop, s._lock = "room", "me", speaks, _Loop(), threading.Lock()
    s._language_told, s._language_trust = -1e9, trust
    recognizer = lambda *a: []  # noqa: E731
    if probabilities is not None:
        recognizer = SimpleNamespace(language_probabilities=lambda: probabilities)
        if identified is not None:
            recognizer.language_id = lambda: identified
    s._transcriber = SimpleNamespace(recognizer=recognizer)
    s.hub = SimpleNamespace(rooms={"room": {"me": SimpleNamespace(link=SimpleNamespace(send_json=sent.append))}})
    return s, sent


def _units():
    return [SourceUnit(0, "Thank you.", 1.0, 1.5, 2.0)]


def _heard(s) -> list[str]:
    """What became of each clause: "" translated, else the language it is passed on in, as said."""
    return [u.spoken for u in s._in_language(_units())]


@pytest.mark.parametrize("probabilities, spoken", [
    ({"en": 0.97, "si": 0.01}, ""),
    ({"en": 0.15, "si": 0.60}, ""),     # an accent
    ({"en": 0.02, "si": 0.80}, "si"),
    ({"en": 0.02, "ta": 0.80}, "ta"),
    ({"en": 0.02, "es": 0.80}, ""),     # "No." could be either: the language the speaker chose counts
    ({"si": 0.90}, ""),                 # Whisper gave no figure for English
    ({}, ""),
    (None, ""),                         # stand-in models
])
def test_only_the_speakers_language_is_translated(probabilities, spoken):
    s, sent = _pipeline(probabilities)
    assert _heard(s) == [spoken]
    assert bool(sent) == bool(spoken)
    if sent:
        assert "own voice" in sent[0]["message"]


def test_dropped_instead_when_asked():
    s, sent = _pipeline({"en": 0.02, "si": 0.80}, other_language_original=False)
    assert s._in_language(_units()) == []
    assert "not translated" in sent[0]["message"]


def test_switched_off():
    s, _ = _pipeline({"en": 0.0, "si": 1.0}, floor=0.0)
    assert _heard(s) == [""]


def test_the_speaker_is_told_but_not_every_time():
    s, sent = _pipeline({"es": 0.01, "si": 0.9}, speaks="es")
    for _ in range(3):
        _heard(s)
    assert len(sent) == 1 and sent[0]["type"] == "error" and "Spanish" in sent[0]["message"]


def test_nothing_said_asks_nothing():
    s, _ = _pipeline(None)
    s._transcriber.recognizer = SimpleNamespace(language_probabilities=lambda: pytest.fail("asked"))
    assert s._in_language([]) == []


def test_a_short_phrase_of_someone_who_speaks_it_gets_the_benefit_of_the_doubt():
    s, _ = _pipeline({"en": 0.99})
    for _ in range(4):
        _heard(s)
    s._transcriber.recognizer.language_probabilities = lambda: {"en": 0.08, "pt": 0.3}
    assert _heard(s) == [""]
    s._transcriber.recognizer.language_probabilities = lambda: {"en": 0.01, "si": 0.95}
    assert _heard(s) == ["si"]


@pytest.mark.parametrize("identified, trust, spoken", [
    ({"si": 0.80, "en": 0.05}, 0.5, "si"),    # Whisper heard English; the identifier is sure it was Sinhala
    ({"si": 0.80, "en": 0.05}, 0.8, ""),      # ...not sure enough against someone who has been speaking English
    ({"si": 0.95, "en": 0.01}, 0.8, "si"),
    ({"si": 0.40, "fo": 0.30}, 0.5, ""),      # unsure: Whisper decides
    ({"es": 0.90, "en": 0.05}, 0.5, ""),      # a language the relay translates is no reason not to translate
    ({}, 0.5, ""),                            # too short to identify
])
def test_the_language_identifier_vetoes_only_when_sure(identified, trust, spoken):
    s, sent = _pipeline({"en": 0.6, "id": 0.2}, identified=identified, trust=trust)
    assert _heard(s) == [spoken]
    assert bool(sent) == bool(spoken)


def test_whisper_alone_names_what_it_heard_or_nothing():
    s, _ = _pipeline({"en": 0.01, "id": 0.6})                   # Whisper's guess for Sinhala, often
    assert _heard(s) == ["id"]


@pytest.mark.parametrize("probabilities, identified, spoken", [
    ({"es": 0.05, "en": 0.90}, {"en": 0.85}, "en"),             # a Spanish speaker speaking English
    ({"es": 0.30, "en": 0.60}, {"en": 0.40, "es": 0.50}, ""),   # the identifier does not agree: translated
    ({"es": 0.05, "en": 0.90}, {}, ""),                         # no identifier: Whisper alone is not enough
])
def test_another_translated_language_is_passed_to_its_listeners(probabilities, identified, spoken):
    s, sent = _pipeline(probabilities, speaks="es", identified=identified)
    assert _heard(s) == [spoken]
    assert not sent                                             # nothing to tell them: it is not an error


def test_the_language_identifier_can_be_switched_off():
    s, _ = _pipeline({"en": 0.6}, identified=None, asr_lid_sure=0.0)
    s._transcriber.recognizer.language_id = lambda: pytest.fail("asked")
    assert _heard(s) == [""]


def test_a_vetoed_clause_lowers_the_trust():
    s, _ = _pipeline({"en": 0.9}, identified={"si": 0.97}, trust=0.8)
    for _ in range(3):
        assert _heard(s) == ["si"]
    assert s._language_trust < 0.6


class _Stream:
    def __init__(self):
        self.original, self.translated = [], []

    def on_original(self, unit, utterance, audio):
        self.original.append((unit, audio))

    def on_translation(self, unit, utterance, text):
        self.translated.append(text)


def _routed(spoken, targets=("en", "fr")):
    """Each target stream's share of one clause, with a speaker whose audio sample i is i (24 kHz)."""
    import numpy as np

    from semface.server.speaker import RECENT_S

    s, _ = _pipeline({}, speaks="es")
    s._enrol_final, s._resampler = True, None
    s.streams = {t: _Stream() for t in targets}
    s.units = {0: SourceUnit(0, "antes", 0.0, 0.9, 1.0)}
    n = int((RECENT_S + 5) * 24_000)
    s._recent, s._recent_first, s._recent_n = __import__("collections").deque(), 0, 0
    for k in range(0, n, 480):
        s._append(np.arange(k, k + 480, dtype=np.float32))
    assert s._recent_n <= RECENT_S * 24_000 + 480 and s._recent_first + s._recent_n == n
    unit = SourceUnit(1, "Thank you.", 30.0, 31.5, 32.0, pause_after=0.8, spoken=spoken)
    s.units[1] = unit
    done = []
    s.engine = SimpleNamespace(mt=SimpleNamespace(submit=lambda job: done.append(job) or SimpleNamespace(
        add_done_callback=lambda cb: None)))
    s._translate(unit, 0)
    return s.streams, done


def test_a_clause_in_a_language_nobody_hears_translated_is_passed_to_everyone_as_said():
    streams, mt = _routed("si")
    assert not mt                                     # nothing to translate
    for st in streams.values():
        (unit, audio), = st.original
        assert unit.src_start == pytest.approx(29.7) and unit.src_end == pytest.approx(31.8)   # padded 0.3 s
        assert audio[0] == pytest.approx(29.7 * 24_000) and audio.size == round(2.1 * 24_000)  # the speaker's audio


def test_english_to_english():
    streams, mt = _routed("en")
    assert len(streams["en"].original) == 1 and not streams["fr"].original
    assert len(mt) == 1                               # French listeners still get a translation


def test_a_clause_in_the_chosen_language_is_translated():
    streams, mt = _routed("")
    assert not any(st.original for st in streams.values()) and len(mt) == 1


def test_reference_keeps_only_speech(monkeypatch):
    import sys

    import numpy as np

    from semface.speech.audio import VoiceReference, without_pauses
    spans = [{"start": 16_000, "end": 48_000}, {"start": 80_000, "end": 96_000}, {"start": 400_000, "end": 480_000}]
    vad = SimpleNamespace(VadOptions=lambda **k: None, get_speech_timestamps=lambda wav, opts: spans)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(vad=vad))
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    ref = VoiceReference(np.arange(10 * 24_000, dtype=np.float32), 24_000, "said")
    out = without_pauses(ref, np.zeros(160_000, np.float32))
    assert out.duration == 3.0 and out.wav[0] == 24_000          # the third span lies past the end of the clip
    with pytest.raises(ValueError):
        without_pauses(VoiceReference(ref.wav[:0], 24_000, ""), np.zeros(0, np.float32))
