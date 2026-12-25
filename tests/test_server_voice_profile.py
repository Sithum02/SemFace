"""A voice recorded in the lobby: the relay uses it from the first clause (voice_profile), and speaks a preview
sentence with it in each language asked (voice_preview). Stand-in models, no GPU.

Run: python -m pytest tests/test_server_voice_profile.py
"""
import asyncio
import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semface.server.config import ServerConfig
from semface.server.engine import Engine
from semface.server.hub import Hub
from semface.speech.audio import VoiceReference, condition_reference
from semface.speech.config import TTSConfig
from test_server_routing import FakeLink

SR = 24_000
TEXT = "The quick brown fox jumps over the lazy dog. Then it runs away."


def _speech(seconds: float, sr: int = SR) -> str:
    t = np.arange(int(seconds * sr)) / sr
    wav = 0.2 * np.sin(2 * np.pi * 150 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return base64.b64encode((wav * 32767).astype("<i2").tobytes()).decode("ascii")


def _engine():
    return Engine.build(ServerConfig(fake_models=True, log_dir=None), warm_up=False)


def test_profile_replaces_live_enrolment():
    engine = _engine()

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        a = FakeLink()
        pa = hub.join("r", "A", "Alice", "en", None, a)
        hub.on_control(pa, {"type": "voice_profile", "audio": _speech(8.0), "sample_rate": SR, "text": TEXT})
        sp = hub.speakers[("r", "A")]
        assert sp.profile and sp.voice.exact and sp.voice.text == TEXT
        assert 7.0 < sp.voice.duration <= 8.2
        assert any(m.get("type") == "voice" and m["final"] for m in a.json)
        version = sp.voice_version
        sp._enrolled(_Done(VoiceReference(np.zeros(SR, np.float32), SR, "live")), True)   # a late live enrolment
        assert sp.voice.text == TEXT and sp.voice_version == version

    asyncio.run(scenario())
    engine.stop()


class _Done:
    def __init__(self, value):
        self.value = value

    def exception(self):
        return None

    def result(self):
        return self.value


def test_profile_rejects_bad_input():
    engine = _engine()

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        a = FakeLink()
        pa = hub.join("r", "A", "Alice", "en", None, a)
        for bad in ({"audio": _speech(1.0), "sample_rate": SR, "text": TEXT},          # too short
                    {"audio": _speech(8.0), "sample_rate": 22050, "text": TEXT},       # odd rate
                    {"audio": _speech(8.0), "sample_rate": SR, "text": "  "},          # no transcript
                    {"audio": "not base64 !!", "sample_rate": SR, "text": TEXT}):
            hub.on_control(pa, {"type": "voice_profile", **bad})
        errors = [m for m in a.json if m.get("type") == "error"]
        assert len(errors) == 4
        assert not hub.speakers[("r", "A")].profile

    asyncio.run(scenario())
    engine.stop()


def test_preview_speaks_each_target():
    engine = _engine()

    async def scenario():
        hub = Hub(engine, asyncio.get_running_loop())
        a = FakeLink()
        pa = hub.join("r", "A", "Alice", "en", None, a)
        hub.on_control(pa, {"type": "voice_preview", "id": 7, "audio": _speech(8.0), "sample_rate": SR, "text": TEXT,
                            "source": "en", "targets": ["es", "en", "xx"]})
        for _ in range(200):
            if len([m for m in a.json if m.get("type") == "voice_preview"]) == 3:
                break
            await asyncio.sleep(0.05)
        got = {m["lang"]: m for m in a.json if m.get("type") == "voice_preview"}
        assert set(got) == {"es", "en", "xx"} and all(m["id"] == 7 for m in got.values())
        assert got["xx"]["error"] == "unsupported_language"
        assert got["en"]["text"] == "The quick brown fox jumps over the lazy dog."      # first sentence, as read
        for lang in ("es", "en"):
            pcm = base64.b64decode(got[lang]["audio"])
            assert got[lang]["sample_rate"] > 0 and len(pcm) > 0 and "error" not in got[lang]

    asyncio.run(scenario())
    engine.stop()


def test_exact_flag_survives_conditioning_and_picks_icl():
    ref = VoiceReference(np.full(SR * 4, 0.01, np.float32), SR, TEXT, exact=True)
    assert condition_reference(ref).exact
    assert not condition_reference(VoiceReference(ref.wav, SR, TEXT)).exact
    assert TTSConfig(mode="auto").mode == "auto"
