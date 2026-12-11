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


UNITS = [SourceUnit(0, "Thank you.", 1.0, 1.5, 2.0)]


@pytest.mark.parametrize("probabilities, kept", [
    ({"en": 0.97, "si": 0.01}, True),
    ({"en": 0.15, "si": 0.60}, True),   # an accent
    ({"en": 0.02, "si": 0.80}, False),
    ({"en": 0.02, "es": 0.80}, True),   # "No." could be either: the language the speaker chose counts
    ({"si": 0.90}, True),               # Whisper gave no figure for English
    ({}, True),
    (None, True),                       # stand-in models
])
def test_only_the_speakers_language(probabilities, kept):
    s, sent = _pipeline(probabilities)
    assert s._in_language(UNITS) == (UNITS if kept else [])
    assert bool(sent) == (not kept)


def test_switched_off():
    s, _ = _pipeline({"en": 0.0, "si": 1.0}, floor=0.0)
    assert s._in_language(UNITS) == UNITS


def test_the_speaker_is_told_but_not_every_time():
    s, sent = _pipeline({"es": 0.01, "si": 0.9}, speaks="es")
    for _ in range(3):
        s._in_language(UNITS)
    assert len(sent) == 1 and sent[0]["type"] == "error" and "Spanish" in sent[0]["message"]


def test_nothing_said_asks_nothing():
    s, _ = _pipeline(None)
    s._transcriber.recognizer = SimpleNamespace(language_probabilities=lambda: pytest.fail("asked"))
    assert s._in_language([]) == []


def test_a_short_phrase_of_someone_who_speaks_it_gets_the_benefit_of_the_doubt():
    s, _ = _pipeline({"en": 0.99})
    for _ in range(4):
        s._in_language(UNITS)
    s._transcriber.recognizer.language_probabilities = lambda: {"en": 0.08, "pt": 0.3}
    assert s._in_language(UNITS) == UNITS
    s._transcriber.recognizer.language_probabilities = lambda: {"en": 0.01, "si": 0.95}
    assert s._in_language(UNITS) == []


@pytest.mark.parametrize("identified, trust, kept", [
    ({"si": 0.80, "en": 0.05}, 0.5, False),   # Whisper heard English; the identifier is sure it was Sinhala
    ({"si": 0.80, "en": 0.05}, 0.8, True),    # ...not sure enough against someone who has been speaking English
    ({"si": 0.95, "en": 0.01}, 0.8, False),
    ({"si": 0.40, "fo": 0.30}, 0.5, True),    # unsure: Whisper decides
    ({"es": 0.90, "en": 0.05}, 0.5, True),    # a language the relay translates is no reason to drop
    ({}, 0.5, True),                          # too short to identify
])
def test_the_language_identifier_vetoes_only_when_sure(identified, trust, kept):
    s, sent = _pipeline({"en": 0.6, "id": 0.2}, identified=identified, trust=trust)
    assert s._in_language(UNITS) == (UNITS if kept else [])
    assert bool(sent) == (not kept)


def test_the_language_identifier_can_be_switched_off():
    s, _ = _pipeline({"en": 0.6}, identified=None, asr_lid_sure=0.0)
    s._transcriber.recognizer.language_id = lambda: pytest.fail("asked")
    assert s._in_language(UNITS) == UNITS


def test_a_vetoed_clause_lowers_the_trust():
    s, _ = _pipeline({"en": 0.9}, identified={"si": 0.97}, trust=0.8)
    for _ in range(3):
        assert s._in_language(UNITS) == []
    assert s._language_trust < 0.6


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
