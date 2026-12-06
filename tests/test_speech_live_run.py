# Copied from D:/FYP/SemCon/Speech/tests/test_live_run.py (imports renamed semcon_speech -> semface.speech).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

"""live/run.py wiring, with the three models replaced by stand-ins (no GPU, no downloads)."""

import json

import numpy as np
import pytest

from semface.speech.asr import Transcript
from semface.speech.audio import _rms, save_audio
from semface.speech.config import PipelineConfig
from semface.speech.live import run as live_run
from semface.speech.live.simulate import LiveConfig
from semface.speech.live.stubs import ScriptedRecognizer, script_audio, script_words
from semface.speech.segments import TimedText

SR = 16_000
TTS_SR = 24_000


class FakeWhisper:
    def __init__(self, config):
        self.config = config

    def transcribe(self, audio, language=None):
        segments = [TimedText(0.5, 2.6, "Hello there, we are testing."), TimedText(2.7, 5.2, "It works well today.")]
        return Transcript(" ".join(s.text for s in segments), language, 1.0, len(audio) / SR, segments)

    def transcribe_words(self, audio, language, prompt=None):
        return []


class FakeTranslator:
    def translate_batch(self, texts, source, target):
        return [t.upper() for t in texts]


class FakeCloner:
    sample_rate = TTS_SR
    fast = True

    def __init__(self):
        self.voice = None
        self.streamed = 0

    def set_voice(self, reference):
        self.voice = reference

    def synthesize(self, texts, language):
        return [self._tone(len(t.split())) for t in texts], TTS_SR

    def synthesize_stream(self, text, language):
        self.streamed += 1
        for _ in text.split():
            yield self._tone(1)

    @staticmethod
    def _tone(words):
        t = np.arange(int(words * 0.3 * TTS_SR)) / TTS_SR
        return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.fixture
def fakes(monkeypatch):
    words = script_words("Hello there, we are testing. It works well today. Thank you all.", 0.5)
    cloner = FakeCloner()
    monkeypatch.setattr(live_run, "WhisperASR", FakeWhisper)
    monkeypatch.setattr(live_run, "create_translator", lambda config, source, target: FakeTranslator())
    monkeypatch.setattr(live_run, "create_voice_cloner", lambda config: cloner)
    monkeypatch.setattr(live_run, "WhisperWordRecognizer", lambda asr, language: ScriptedRecognizer(words, SR))
    return words, cloner


def _config(condition=False) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.mt.backend, cfg.mt.ct2_device = "nllb-ct2", "cpu"
    cfg.reference_condition = condition
    return cfg


def test_live_file_run_writes_audio_and_report(fakes, tmp_path):
    words, cloner = fakes
    path = save_audio(tmp_path / "in.wav", script_audio(words, words[-1].end + 2.0, SR), SR)
    result = live_run.run_live_file(path, "en", "es", tmp_path / "out", LiveConfig(delay_s=4.0), _config())

    assert result.output_path.exists() and result.mix_path.exists()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["tts_streaming"] and report["tts_fast_path"]
    assert report["gpu"] == {"contention": "serial", "stages": ["asr", "tts"],
                             "wait_seconds": report["gpu"]["wait_seconds"]}
    assert report["latency"]["units"] == len(report["units"]) > 0
    assert len(report["drift"]["start_delay"]) == len(report["units"])
    assert report["units"][0]["translation"] == report["units"][0]["source"].upper()
    assert cloner.streamed >= 1 + len(report["units"])  # warm-up, then one stream per unit
    assert report["voice_reference"]["conditioned"] is False
    # the reference is the longest run of transcript segments within the first 15 s
    assert result.reference.text == "Hello there, we are testing. It works well today."
    assert result.reference.sample_rate == 24_000
    if result.plot_path is None:  # matplotlib not installed
        assert not (tmp_path / "out" / "delay_over_time.png").exists()


def test_reference_conditioning_is_applied_when_asked(fakes, tmp_path):
    words, _ = fakes
    path = save_audio(tmp_path / "in.wav", script_audio(words, words[-1].end + 2.0, SR), SR)
    result = live_run.run_live_file(path, "en", "es", tmp_path / "out", LiveConfig(), _config(condition=True), drift=False)
    assert 20 * np.log10(_rms(result.reference.wav)) == pytest.approx(-20.0, abs=0.1)
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["voice_reference"]["conditioned"] is True
    assert "drift" not in report


def test_gpu_stages_follow_model_placement():
    cfg = _config()
    assert live_run.gpu_stages(cfg) == ("asr", "tts")
    cfg.mt.backend, cfg.mt.device = "nllb", "cuda"
    assert live_run.gpu_stages(cfg) == ("asr", "mt", "tts")
    assert live_run.gpu_stages(cfg, translating=False) == ("asr", "tts")
    cfg.asr.device = "cpu"
    assert live_run.gpu_stages(cfg) == ("mt", "tts")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
