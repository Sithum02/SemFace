"""Echo cancellation and noise suppression (semface.app.dsp) on synthetic calls.

No audio files: speech-like signals (gliding harmonic voices through moving
formants, syllables, pauses), a synthetic room (exponentially decaying noise
plus early reflections, laptop-speaker band limits), a bulk delay and mic noise.
Fed exactly as the app does: far() at 24 kHz in 480-sample blocks, process()
at the mic rate in 20 ms chunks. Run with pytest, or directly:

    python tests/test_dsp.py
"""

from __future__ import annotations

import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from semface.app import dsp  # noqa: E402
from semface.app.dsp import EchoCanceller, NoiseSuppressor, VoiceProcessor  # noqa: E402

FS = 24000          # far / synthesis rate
BLOCK = 480         # speaker block, 20 ms


# ── synthetic signals ───────────────────────────────────────────────────────

def _curve(n, rate_hz, rng):
    k = max(3, int(n * rate_hz / FS) + 3)
    return np.interp(np.arange(n), np.linspace(0, n - 1, k), rng.uniform(-1, 1, k))


@lru_cache(maxsize=None)
def speech_like(seconds: float, seed: int, f0_lo: float = 100.0, f0_hi: float = 180.0,
                level_db: float = -26.0) -> np.ndarray:
    """A voice-like signal at 24 kHz: gliding pitch, ~30 harmonics through three
    moving formants, 120-300 ms syllables, some fricatives, 1-2.5 s talk spurts
    separated by 0.25-0.7 s pauses. RMS of the active part = level_db."""
    n = int(seconds * FS)
    rng = np.random.default_rng(seed)
    f0 = f0_lo + (f0_hi - f0_lo) * 0.5 * (1 + _curve(n, 3.0, rng))
    phase = 2 * np.pi * np.cumsum(f0) / FS
    src = np.zeros(n)
    for k in range(1, int(5000 / f0_lo) + 1):
        src += ((k * f0) < 5000) * np.sin(k * phase + rng.uniform(0, 2 * np.pi)) / k ** 0.7
    src += 0.05 * rng.standard_normal(n)
    hop, nfr = 256, 512
    nframes = n // hop + 2
    formants = np.zeros((nframes, 3))
    env = np.zeros(n)
    fric = np.zeros(n)
    a = 0
    while a < n:
        b = min(a + int(rng.uniform(0.12, 0.3) * FS), n)
        t = np.arange(b - a) / (b - a)
        env[a:b] = np.sin(np.pi * t) ** 0.8 * rng.uniform(0.5, 1.0)
        if rng.random() < 0.3:
            fric[a:a + int(0.05 * FS)] = rng.uniform(0.2, 0.5)
        formants[a // hop:min(b // hop + 1, nframes)] = [
            rng.uniform(300, 850), rng.uniform(900, 2300), rng.uniform(2400, 3300)]
        a = b
    for i in range(3):
        formants[:, i] = np.convolve(formants[:, i], np.ones(5) / 5, "same")
        formants[:, i] = np.where(formants[:, i] < 100, 500 * (i + 1), formants[:, i])
    win = np.sqrt(np.hanning(nfr + 1)[:-1])
    freqs = np.fft.rfftfreq(nfr, 1 / FS)
    xpad = np.concatenate([np.zeros(nfr), src, np.zeros(2 * nfr)])
    nseg = (len(xpad) - nfr) // hop
    fi = np.clip(np.arange(nseg) - nfr // hop, 0, nframes - 1)
    F = formants[fi]                                                     # (nseg, 3)
    A = 0.02 + sum(g / (1 + ((freqs[None, :] - F[:, j:j + 1]) / bw) ** 2)
                   for j, (g, bw) in enumerate([(1.0, 90), (0.6, 130), (0.3, 200)]))
    frames = np.lib.stride_tricks.sliding_window_view(xpad, nfr)[::hop][:nseg] * win
    shaped = np.fft.irfft(np.fft.rfft(frames, axis=1) * A, nfr, axis=1) * win
    out = np.zeros_like(xpad)
    for i in range(nseg):
        out[i * hop:i * hop + nfr] += shaped[i]
    voiced = out[nfr:nfr + n]
    spec = np.fft.rfft(rng.standard_normal(n))
    fq = np.fft.rfftfreq(n, 1 / FS)
    hiss = np.fft.irfft(spec * (fq > 2500) * (fq < 9000), n)
    sig = voiced * env / np.std(voiced) + 0.6 * fric * hiss / np.std(hiss)
    gate = np.zeros(n)
    t = int(rng.uniform(0, 0.3) * FS)
    while t < n:
        length = int(rng.uniform(1.0, 2.5) * FS)
        gate[t:t + length] = 1
        t += length + int(rng.uniform(0.25, 0.7) * FS)
    k = int(0.02 * FS)
    sig *= np.convolve(gate, np.ones(k) / k, "same")
    sig *= 10 ** (level_db / 20) / np.sqrt(np.mean(sig[np.abs(sig) > 0] ** 2))
    sig.setflags(write=False)
    return sig


def room_ir(rt60: float = 0.15, length: float = 0.25, seed: int = 7) -> np.ndarray:
    """Unit-energy room response at 24 kHz: direct path, early reflections, an
    exponentially decaying diffuse tail, and a laptop speaker's band (~300 Hz-8 kHz)."""
    rng = np.random.default_rng(seed)
    n = int(length * FS)
    t = np.arange(n) / FS
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60) * 0.25
    h[0] = 1.0
    for d, g in [(0.0021, 0.5), (0.0047, -0.35), (0.0093, 0.25)]:
        h[int(d * FS)] += g
    f = np.fft.rfftfreq(2 * n, 1 / FS)
    resp = (f / 300) ** 2 / (1 + (f / 300) ** 2) / (1 + (f / 8000) ** 4)
    h = np.fft.irfft(np.fft.rfft(h, 2 * n) * resp, 2 * n)[:n]
    return h / np.sqrt(np.sum(h ** 2))


def fft_resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    n = len(x)
    m = int(round(n * dst / src))
    X = np.fft.rfft(x)
    Y = np.zeros(m // 2 + 1, complex)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, m) * (m / n)


def fftconv(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    nf = 1 << int(np.ceil(np.log2(len(x) + len(h) - 1)))
    return np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(h, nf), nf)[:len(x)]


def echo_of(played: np.ndarray, delay_ms: float, gain_db: float = -6.0, nonlin: float = 0.0,
            rt60: float = 0.15) -> np.ndarray:
    x = np.tanh(nonlin * played) / nonlin if nonlin > 0 else played
    e = fftconv(x, room_ir(rt60))
    d = int(round(delay_ms * 1e-3 * FS))
    return np.concatenate([np.zeros(d), e])[:len(played)] * 10 ** (gain_db / 20)


def pink_noise(n: int, fs: int, level_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = np.fft.rfft(rng.standard_normal(n))
    W /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / fs), 50) / 50)
    p = np.fft.irfft(W, n)
    return p / np.std(p) * 10 ** (level_db / 20)


def db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-20))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b) + 1e-30))


def run_call(proc, far24: np.ndarray, mic: np.ndarray, mic_rate: int, skip_far=None):
    """Feed like the app: far() one speaker block, then process() one 20 ms mic chunk.
    Returns the output re-aligned to the input (latency removed) and per-chunk times."""
    mc = int(mic_rate * 0.02)
    nblk = min(len(far24) // BLOCK, len(mic) // mc)
    outs, times = [], []
    for k in range(nblk):
        t0 = time.perf_counter()
        if skip_far is None or not skip_far(k):
            proc.far(far24[k * BLOCK:(k + 1) * BLOCK].astype(np.float32))
        o = proc.process(mic[k * mc:(k + 1) * mc].astype(np.float32))
        times.append(time.perf_counter() - t0)
        assert o.dtype == np.float32 and o.size == mc
        outs.append(o)
    out = np.concatenate(outs).astype(np.float64)
    lat = int(round(proc.latency_samples))
    return out[lat:], np.array(times)


class Call:
    """A synthetic call at one mic rate (all signals already at mic rate)."""

    def __init__(self, mic_rate=48000, seconds=30.0, delay_ms=120.0, echo_db=-6.0,
                 noise_db=-60.0, nonlin=0.0, near=((12, 20), (26, 30)), far_off=26.0,
                 delay2=None, t_switch=None, stall=None):
        self.fs = mic_rate
        n = int(seconds * FS)
        far = speech_like(seconds, 1, 95, 160, -20.0).copy()
        far[int(far_off * FS):] = 0.0
        played = far.copy()
        if stall is not None:                      # speaker stopped: nothing played, no far()
            played[int(stall[0] * FS):int((stall[0] + stall[1]) * FS)] = 0.0
        echo24 = echo_of(played, delay_ms, echo_db, nonlin)
        if delay2 is not None:
            k = int(t_switch * FS)
            echo24[k:] = echo_of(played, delay2, echo_db, nonlin)[k:]
        voice = speech_like(seconds, 2, 170, 260, -26.0)
        near24 = np.zeros(n)
        for a, b in near:
            near24[int(a * FS):int(b * FS)] = voice[int(a * FS):int(b * FS)]
        self.far = far
        self.stall = stall
        self.echo = fft_resample(echo24, FS, mic_rate)
        self.near = fft_resample(near24, FS, mic_rate)
        self.noise = pink_noise(len(self.echo), mic_rate, noise_db, 3)
        self.mic = np.clip(self.echo + self.near + self.noise, -1.0, 1.0)

    def run(self, proc):
        skip = None
        if self.stall is not None:
            a, b = self.stall[0] * 50, (self.stall[0] + self.stall[1]) * 50
            skip = lambda k: a <= k < b  # noqa: E731
        out, times = run_call(proc, self.far, self.mic, self.fs, skip)
        return out, times

    def seg(self, a, b):
        return slice(int(a * self.fs), int(b * self.fs))

    def erle(self, out, a, b):
        s = self.seg(a, b)
        return db(self.mic[s]) - db(out[s])


# ── shared runs (each is one full simulated call) ───────────────────────────

@pytest.fixture(scope="module")
def call48():
    c = Call(48000)
    ec = EchoCanceller(48000)
    out, times = c.run(ec)
    return c, ec, out, times


@pytest.fixture(scope="module")
def call48_vp():
    c = Call(48000)
    vp = VoiceProcessor(48000)
    out, times = c.run(vp)
    return c, vp, out, times


# ── resampling and streaming plumbing ───────────────────────────────────────

@pytest.mark.parametrize("src,dst", [(48000, 24000), (24000, 48000), (44100, 24000),
                                     (24000, 44100), (16000, 24000), (24000, 16000)])
def test_resampler_chunked_equals_one_shot(src, dst):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(src // 2)
    whole = dsp._Resampler(src, dst)(x)
    r = dsp._Resampler(src, dst)
    parts, i = [], 0
    for size in [0, 1, 7, 960, 333, 0, 2, 4801, 50, 1000000]:
        parts.append(r(x[i:i + size]))
        i += size
    chunked = np.concatenate(parts)
    assert chunked.size == whole.size
    assert np.allclose(chunked, whole, atol=1e-12)


@pytest.mark.parametrize("rate", [48000, 44100, 16000])
def test_resampler_round_trip_is_a_clean_delay(rate):
    """mic rate -> 24 kHz -> mic rate in 20 ms chunks = the same tones, delayed,
    with no discontinuity at chunk edges."""
    n = rate * 2
    t = np.arange(n)
    tones = lambda d: (0.3 * np.sin(2 * np.pi * 1000 * (t - d) / rate)  # noqa: E731
                       + 0.2 * np.sin(2 * np.pi * 3100 * (t - d) / rate + 1.0))
    x = tones(0.0)
    down, up = dsp._Resampler(rate, 24000), dsp._Resampler(24000, rate)
    c = int(rate * 0.02)
    y = np.concatenate([up(down(x[i:i + c])) for i in range(0, n, c)])
    delay = down.delay + up.delay * rate / 24000
    ref = tones(delay)
    s = slice(int(0.1 * rate), n)
    assert db(y[s] - ref[s]) - db(ref[s]) < -55.0
    jumps = np.abs(np.diff(y[s]))
    edges = np.arange(c, n, c) - 1 - int(0.1 * rate)
    edges = edges[(edges >= 0) & (edges < jumps.size)]
    assert jumps[edges].max() <= jumps.max() * 1.0001


def test_noise_suppressor_at_zero_strength_is_exact_delay():
    """Exact reconstruction of the STFT through any chunk sizes."""
    rng = np.random.default_rng(1)
    sizes = rng.integers(0, 1500, 200)
    x = 0.1 * rng.standard_normal(int(sizes.sum())).astype(np.float32)
    ns = NoiseSuppressor(48000, strength=0.0)
    out, i = [], 0
    for s in sizes:
        out.append(ns.process(x[i:i + s]))
        i += s
    y = np.concatenate(out)
    lat = int(round(ns.latency_samples))
    assert ns.latency_ms <= 20.1            # 10 ms hop + at most one hop of priming
    assert np.allclose(y[lat:], x[:i - lat], atol=1e-6)


@pytest.mark.parametrize("rate", [48000, 44100, 16000])
def test_latency_is_small(rate):
    vp = VoiceProcessor(rate)
    c = int(rate * 0.02)
    for _ in range(5):
        vp.process(np.zeros(c, np.float32))
    assert vp.latency_ms <= 13.0        # 10 ms hop + ~2 ms resampling for 20 ms chunks
    assert NoiseSuppressor(rate).latency_ms <= 10.5


# ── pass-through when nothing is played ─────────────────────────────────────

@pytest.mark.parametrize("far_mode", ["never", "zeros"])
def test_passthrough_when_far_is_silent(far_mode):
    rate = 48000
    voice = fft_resample(speech_like(4.0, 5, 120, 220, -26.0), FS, rate)
    mic = voice + pink_noise(len(voice), rate, -55, 4) * 0      # band-limited input
    procs = [EchoCanceller(rate), VoiceProcessor(rate, ns=False)]
    for proc in procs:
        far = np.zeros(4 * FS) if far_mode == "zeros" else None
        c = int(rate * 0.02)
        outs = []
        for k in range(len(mic) // c):
            if far is not None:
                proc.far(far[k * BLOCK:(k + 1) * BLOCK].astype(np.float32))
            outs.append(proc.process(mic[k * c:(k + 1) * c].astype(np.float32)))
        y = np.concatenate(outs).astype(np.float64)
        lat = int(round(proc.latency_samples))
        o, ref = y[lat:], mic[:len(y) - lat]
        assert proc.delay_ms is None
        assert db(o - ref) - db(ref) < -40.0, type(proc).__name__


# ── echo cancellation ───────────────────────────────────────────────────────

def test_erle_after_convergence_48k(call48):
    c, ec, out, _ = call48
    erle = c.erle(out, 7, 12)                  # last 5 s of the 12 s far-only part
    print(f"\n48 kHz EchoCanceller: ERLE[7-12 s] {erle:.1f} dB, delay {ec.delay_ms:.1f} ms, "
          f"stats {ec.stats()}")
    assert erle >= 20.0
    assert c.erle(out, 21, 26) >= 20.0         # still converged after double talk


def test_delay_estimate(call48):
    _, ec, _, _ = call48
    assert ec.delay_ms is not None
    assert abs(ec.delay_ms - 120.0) <= 10.0


def test_double_talk_keeps_near_speech(call48):
    c, _, out, _ = call48
    s = c.seg(12.5, 20)
    near, o = c.near[s], out[s]
    r = corr(o, near)
    gain_db = 20 * np.log10(abs(np.dot(o, near) / np.dot(near, near)))
    print(f"\ndouble talk: corr {r:.3f} (mic {corr(c.mic[s], near):.3f}), near-end gain {gain_db:.2f} dB")
    assert r >= 0.8
    assert gain_db > -6.0


def test_near_only_after_far_stops(call48):
    c, _, out, _ = call48
    s = c.seg(27, 29.5)
    assert corr(out[s], c.near[s]) >= 0.95


def test_voice_processor_both_stages(call48_vp):
    c, vp, out, times = call48_vp
    erle = c.erle(out, 7, 12)
    s = c.seg(12.5, 20)
    r = corr(out[s], c.near[s])
    print(f"\n48 kHz VoiceProcessor (AEC+NS): ERLE[7-12 s] {erle:.1f} dB, DT corr {r:.3f}, "
          f"{times.mean() * 1e3:.3f} ms per 20 ms chunk (max {times.max() * 1e3:.2f})")
    assert erle >= 20.0
    assert r >= 0.8
    assert vp.erle_db > 10.0


def test_cpu_per_chunk(call48_vp):
    _, _, _, times = call48_vp
    mean_ms = times.mean() * 1e3
    print(f"\nVoiceProcessor 48 kHz, both stages: {mean_ms:.3f} ms per 20 ms chunk")
    assert mean_ms < 5.0          # target < 3 ms; generous here for slow CI machines


def test_erle_44k_nonlinear_loud_echo():
    c = Call(44100, seconds=14.0, echo_db=0.0, noise_db=-55.0, nonlin=2.0, near=(), far_off=14.0)
    ec = EchoCanceller(44100)
    out, _ = c.run(ec)
    erle = c.erle(out, 8, 13)
    print(f"\n44.1 kHz, louder echo + speaker distortion: ERLE[8-13 s] {erle:.1f} dB, delay {ec.delay_ms:.1f} ms")
    assert erle >= 20.0
    assert abs(ec.delay_ms - 120.0) <= 10.0


def test_delay_change_is_tracked():
    c = Call(48000, seconds=20.0, near=(), far_off=20.0, delay2=200.0, t_switch=10.0)
    ec = EchoCanceller(48000)
    out, _ = c.run(ec)
    print(f"\ndelay 120 -> 200 ms at 10 s: ERLE[12-14] {c.erle(out, 12, 14):.1f}, "
          f"[14-19] {c.erle(out, 14, 19):.1f} dB, delay {ec.delay_ms:.1f} ms")
    assert abs(ec.delay_ms - 200.0) <= 10.0
    assert c.erle(out, 14, 19) >= 20.0


def test_speaker_stall_reanchors_without_relearning():
    c = Call(48000, seconds=18.0, near=(), far_off=18.0, stall=(10.0, 1.0))
    ec = EchoCanceller(48000)
    out, _ = c.run(ec)
    assert abs(ec.delay_ms - 120.0) <= 10.0
    assert c.erle(out, 12, 17) >= 20.0


def test_no_echo_no_false_delay():
    """Headphones: far plays but nothing reaches the mic; nothing is locked or removed."""
    c = Call(48000, seconds=16.0, echo_db=-300.0, near=((0, 16),), far_off=16.0)
    ec = EchoCanceller(48000)
    out, _ = c.run(ec)
    assert ec.delay_ms is None
    s = c.seg(2, 15)
    assert corr(out[s], c.near[s]) >= 0.99


# ── noise suppression ───────────────────────────────────────────────────────

@pytest.mark.parametrize("rate", [48000, 44100])
def test_noise_suppression_snr(rate):
    clean = fft_resample(speech_like(12.0, 11, 110, 220, -26.0), FS, rate)
    k = int(0.02 * rate)
    vad = np.convolve(clean ** 2, np.ones(k) / k, "same") > 10 ** (-45 / 10)
    noise = pink_noise(len(clean), rate, 0.0, 9)
    noise *= np.sqrt(np.mean(clean[vad] ** 2) / 10 ** 0.5 / np.mean(noise ** 2))   # 5 dB SNR
    x = clean + noise
    ns = NoiseSuppressor(rate)
    out, _ = run_call(_NsOnly(ns), np.zeros(len(x)), x, rate)
    m = len(out)
    s = slice(int(2 * rate), m)                  # after the noise floor has settled
    sp, pa = vad[:m][s], ~vad[:m][s]
    o, xi, cl = out[s], x[:m][s], clean[:m][s]
    snr_in = 10 * np.log10((np.mean(xi[sp] ** 2) - np.mean(xi[pa] ** 2)) / np.mean(xi[pa] ** 2))
    snr_out = 10 * np.log10((np.mean(o[sp] ** 2) - np.mean(o[pa] ** 2)) / np.mean(o[pa] ** 2))
    noise_cut = 10 * np.log10(np.mean(xi[pa] ** 2) / np.mean(o[pa] ** 2))
    speech_gain = 20 * np.log10(np.dot(o, cl) / np.dot(cl, cl))
    print(f"\nNS {rate} Hz, pink noise 5 dB SNR: SNR {snr_in:.1f} -> {snr_out:.1f} dB, noise -{noise_cut:.1f} dB, "
          f"speech {speech_gain:+.2f} dB, corr {corr(xi, cl):.3f} -> {corr(o, cl):.3f}")
    assert snr_out - snr_in >= 6.0
    assert noise_cut >= 10.0
    assert speech_gain > -3.0
    assert corr(o, cl) >= max(corr(xi, cl), 0.9)


class _NsOnly:
    """Adapts NoiseSuppressor to run_call's far()/process() interface."""

    def __init__(self, ns):
        self.ns = ns

    def far(self, pcm):
        pass

    def process(self, pcm):
        return self.ns.process(pcm)

    @property
    def latency_samples(self):
        return self.ns.latency_samples


# ── robustness ──────────────────────────────────────────────────────────────

def test_reset_restores_a_fresh_state():
    c = Call(48000, seconds=4.0, near=((2, 4),), far_off=4.0)
    a = VoiceProcessor(48000)
    first, _ = c.run(a)
    a.reset()
    again, _ = c.run(a)
    fresh, _ = c.run(VoiceProcessor(48000))
    assert np.array_equal(again, fresh)
    assert np.array_equal(first, fresh)
    assert a.delay_ms is not None


def test_auto_gain_makes_quiet_and_loud_voices_equally_loud():
    from semface.app.dsp import AutoGain
    rng = np.random.default_rng(0)
    sr = 16000
    speech = np.concatenate([np.concatenate([rng.standard_normal(sr // 2), np.zeros(sr // 4)]) for _ in range(16)])

    def level(x):
        return 10 * np.log10(np.mean(x[np.abs(x) > 0] ** 2))

    for db in (-60, -40, -23, -15):
        x = (speech * 10 ** (db / 20) + rng.standard_normal(speech.size) * 10 ** (-95 / 20)).astype(np.float32)
        g = AutoGain(sr)
        y = np.concatenate([g.process(x[i:i + 320]) for i in range(0, len(x), 320)])
        voiced = y[len(y) * 3 // 4:][np.repeat(np.arange(len(y) // 4) % (sr * 3 // 4) < sr // 2, 1)]
        assert abs(10 * np.log10(np.mean(voiced ** 2)) + 23) < 2.5, db
        assert np.abs(y).max() <= 1.0 and y.dtype == np.float32 and len(y) == len(x)


def test_auto_gain_ignores_silence_steady_noise_and_the_far_side():
    from semface.app.dsp import AutoGain
    rng = np.random.default_rng(1)
    g = AutoGain(16000)
    for _ in range(500):
        g.process((rng.standard_normal(320) * 1e-3).astype(np.float32))      # 10 s of steady room noise
    assert abs(g.gain_db) < 1.5
    g.process(np.zeros(320, np.float32))
    for _ in range(100):
        g.process((rng.standard_normal(320) * 0.02).astype(np.float32), hold=True)
    assert abs(g.gain_db) < 1.5


@pytest.mark.parametrize("rate", [48000, 44100, 16000, 8000, 96000, 22050])
def test_weird_inputs_never_raise(rate):
    rng = np.random.default_rng(2)
    vp = VoiceProcessor(rate)
    ns = NoiseSuppressor(rate)
    sizes = [0, 1, 7, 160, 333, 4801, 2, int(rate * 0.02), 9600, 1]
    for i, s in enumerate(sizes * 3):
        x = 0.1 * rng.standard_normal(s).astype(np.float32)
        if s > 3:
            x[1], x[2] = np.nan, np.inf
            x[3] = -5.0                                  # out of range / clipped
        if i % 4 == 1:
            x = (x[:, None] if s else x)                 # (n, 1) column
        if i % 4 == 2:
            x = (np.nan_to_num(x, posinf=0, neginf=0) * 32767).astype(np.int16)
        far = 0.2 * rng.standard_normal(rng.integers(0, 1000)).astype(np.float32)
        if far.size > 2:
            far[0] = np.nan
        vp.far(far)
        y = vp.process(x)
        z = ns.process(x)
        for out in (y, z):
            assert out.dtype == np.float32 and out.size == np.asarray(x).size
            assert np.isfinite(out).all()
    vp.far(np.zeros(0, np.float32))
    assert vp.process(np.zeros(0, np.float32)).size == 0


def test_toggles_from_another_thread():
    c = Call(48000, seconds=6.0, near=((3, 6),), far_off=6.0)
    vp = VoiceProcessor(48000)
    stop = threading.Event()

    def flip():
        rng = np.random.default_rng(3)
        while not stop.is_set():
            vp.aec, vp.ns = bool(rng.integers(2)), bool(rng.integers(2))
            time.sleep(0.001)

    th = threading.Thread(target=flip, daemon=True)
    th.start()
    try:
        out, _ = c.run(vp)
    finally:
        stop.set()
        th.join()
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.5


def test_far_from_another_thread():
    """far() on a 'speaker' thread while process() runs on this one."""
    rate = 48000
    vp = VoiceProcessor(rate)
    far = speech_like(4.0, 1, 95, 160, -20.0)
    done = threading.Event()

    def speaker():
        for k in range(len(far) // BLOCK):
            vp.far(far[k * BLOCK:(k + 1) * BLOCK].astype(np.float32))
            time.sleep(0.0005)
        done.set()

    th = threading.Thread(target=speaker, daemon=True)
    th.start()
    rng = np.random.default_rng(4)
    while not done.is_set():
        y = vp.process((0.01 * rng.standard_normal(960)).astype(np.float32))
        assert y.size == 960 and np.isfinite(y).all()
    th.join()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
