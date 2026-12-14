"""Mic denoisers (semface/app/denoise.py): RNNoise by default, a clean fallback when a denoiser is missing or not
ready, and a reported latency that equals the measured one (lip sync and the evaluation rely on it)."""
import numpy as np
import pytest

from semface.app.denoise import DEFAULT_DENOISER, make_denoiser, rnnoise_available
from semface.app.dsp import VoiceProcessor


def test_default_is_rnnoise():
    assert DEFAULT_DENOISER == "rnnoise"


def test_deepfilter_not_ready_falls_back(monkeypatch):
    monkeypatch.delenv("SEMFACE_DF_EXPERIMENTAL", raising=False)
    vp = VoiceProcessor(48000, 24000, denoise="deepfilter")
    assert vp.denoise == "classic" and "not ready" in (vp.denoise_notice or "")


def test_unknown_denoiser_is_an_error():
    with pytest.raises(ValueError):
        make_denoiser("magic", 48000)


@pytest.mark.skipif(not rnnoise_available(), reason="pyrnnoise not installed")
def test_rnnoise_path_reported_latency_is_the_true_one():
    """Bypassed RNNoise keeps RNNoise's own delay (2 frames, measured on 15 Dec 2026 by cross-correlating clean
    FLEURS speech with RNNoise's output on the server: true 32 ms = reported 32 ms); white noise through the
    bypass gives one sharp correlation peak, which must sit at the reported latency."""
    x = (0.1 * np.random.default_rng(0).standard_normal(48000)).astype(np.float32)
    vp = VoiceProcessor(48000, 24000, aec=False, ns=True, denoise="rnnoise")
    assert vp.denoise == "rnnoise"
    vp.ns = False                                   # RNNoise bypassed, with its delay kept
    y = np.concatenate([vp.process(x[i:i + 960]) for i in range(0, x.size, 960)])
    n = x.size - 4800
    lag = int(np.argmax([np.dot(x[:n], y[L:L + n]) for L in range(0, 4800)]))
    assert abs(lag - vp.latency_samples) <= 48                          # within 1 ms
    assert abs(vp.latency_ms - 32.0) < 2.0


@pytest.mark.skipif(not rnnoise_available(), reason="pyrnnoise not installed")
def test_rnnoise_bypass_keeps_length_and_delay():
    vp = VoiceProcessor(48000, 24000, aec=False, ns=True, denoise="rnnoise")
    x = np.zeros(960, np.float32)
    before = vp.latency_samples
    vp.ns = False
    assert vp.process(x).shape == x.shape and vp.latency_samples == before
