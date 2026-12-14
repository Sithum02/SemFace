"""Acoustic echo cancellation (AEC) and noise suppression (NS) for speaker-phone
calls, in pure numpy and in real time.

Two laptops on loudspeakers: the far party's voice leaves my speaker, my mic
picks it up and they hear themselves. ``VoiceProcessor`` removes that echo and
the stationary background noise from the mic before it is encoded.

Signal flow (``VoiceProcessor`` with both stages on)::

    far(pcm)     speaker block as played (24 kHz) --> lock-protected ring buffer
    process(mic) mic chunk (mic_rate) --> resample to 24 kHz --> 10 ms hops:
                   bulk-delay alignment + linear echo canceller   --> e, y
                   one STFT post-filter: residual-echo suppression
                   + noise suppression + comfort noise
                 --> resample back to mic_rate, same length out

Design and why
--------------
* **Internal rate 24 kHz.** The speaker plays 24 kHz, so ``far()`` needs no
  resampling on the audio thread, and the relay resamples the mic to 24 kHz
  before Opus anyway: nothing above 12 kHz is ever sent, so working there
  loses nothing. Mic <-> 24 kHz uses streaming polyphase windowed-sinc
  resamplers (Kaiser, 2 ms span, flat to ~10 kHz, ~70 dB stop band) that carry
  their history across calls: chunked output is identical to resampling the
  whole signal at once, so there are no clicks at chunk edges.
* **Alignment.** Both streams are counted in samples. ``far written - mic
  received`` at each ``process()`` call gives the stream offset; its minimum
  over a short window is the anchor (zero-delay mapping). Stalls or restarts
  (``far()`` not called for >250 ms, or a jump of >80 ms) re-anchor without
  touching the acoustic estimate. The bulk acoustic delay on top of the
  anchor comes from accumulated GCC-PHAT (beta = 0.8) between mic and far,
  decimated to 8 kHz, 250-3600 Hz, one 0.5 s segment at a time over
  ``0..max_delay_ms``, with a peak-to-average confidence test and hysteresis
  (a different delay must repeat 2-3 times before it is adopted, or appear
  once with high confidence while the current filter is clearly failing).
  When the delay changes, the adaptive filter is shifted in the time domain,
  not reset.
* **Linear canceller:** MDF (multi-delay block frequency-domain adaptive
  filter): overlap-save, 10 ms blocks, 20 ms FFTs, ``filter_ms`` of taps that
  start 15 ms before the bulk delay; constrained gradient; proportionate
  (PNLMS-like) partition weighting. The per-bin step size follows Valin's
  "optimal step" rule (estimated residual echo / error power, from an online
  leakage estimate), so it throttles itself during double talk without an
  explicit detector. A foreground/background (two-path) pair copies the
  adapting filter to the output filter only when it is significantly better,
  and rolls it back when it diverges; a watchdog resets on NaN or runaway
  output; adaptation pauses on clipped mic blocks. This is the structure of
  the Speex echo canceller, re-derived for float signals.
* **Post-filter:** one STFT (20 ms sqrt-Hann, 50 % overlap: exact
  reconstruction). Residual echo power = 2 x leak x |echo estimate|^2 with a
  -3 dB/10 ms release, where leak is the larger of the slow leakage estimate
  and a fast (~100 ms) regression of the output on the echo estimate (the
  latter reacts at once to an echo-path change or an unconverged filter, and
  stays ~0 in double talk). Stationary noise by MCRA (minima-controlled
  recursive averaging, ~1 s minimum window). One decision-directed Wiener gain
  treats noise + residual echo as interference, with separate floors (noise
  -18 dB x ``strength``, echo -45 dB); bins >9 dB above the interference skip
  the decision-directed lag so speech onsets are not clipped. Comfort noise
  shaped like the background fills whatever the echo floor removed, so the
  line never sounds gated. In ``VoiceProcessor`` the RES and the NS share this
  one STFT, which keeps the latency at one hop.
* **Latency:** 10 ms (STFT hop) + ~2 ms (two resamplers) = ~12 ms for 20 ms
  mic chunks. If chunks are not a multiple of 10 ms, up to one more hop
  (10 ms) is added once, the first time the output would otherwise run short.
  ``latency_ms`` reports the exact figure.
* **Threads:** ``far()`` only resamples (if needed) and copies into a ring under
  a lock; all heavy work runs in ``process()``. Toggles (``aec``/``ns``) are
  plain attributes, read once per hop.
* **Robustness:** far silent or absent -> the mic passes through (only the NS
  acts) and nothing adapts; NaN/inf are zeroed, input is clipped to [-1, 1],
  int16 input is scaled; any chunk length works (0 included).

Measured (tests/test_dsp.py, synthetic speech, 150 ms RT room, 120 ms delay):
ERLE ~30 dB (AEC alone) / ~34 dB (with NS) after convergence, double-talk
near-end correlation 0.99 at -0.2 dB; delay error < 1 ms; NS at 5 dB SNR
pink noise: -17.5 dB noise, +16 dB SNR (speech/pause), -1.9 dB speech.
CPU (this laptop): ~0.5 ms per 20 ms chunk at 48 kHz (AEC+NS), ~1 ms at
44.1 kHz; ``far()`` ~10 us.

Limits: clock drift between separate mic and speaker devices is tracked only
by the adaptive filter (10 ppm ~23 dB ERLE, 40 ppm ~12-16 dB); a delay jump
leaks echo for ~1 s; strong speaker distortion bounds the linear part (the
RES then works harder); the first ~0.7 s of far speech passes before the delay
locks.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Callable, Optional

import numpy as np

__all__ = ["EchoCanceller", "NoiseSuppressor", "VoiceProcessor", "PROC_RATE"]

PROC_RATE = 24000          # internal processing rate (= speaker and relay rate)
_HOP_S = 0.010             # block / STFT hop
_TINY = 1e-20


def _sanitize(pcm) -> np.ndarray:
    """Any array-like -> finite mono float64 in [-1, 1] (always a new array)."""
    a = np.asarray(pcm)
    if a.dtype.kind in "iu":
        x = a.astype(np.float64).reshape(-1) / 32768.0
    else:
        x = np.asarray(a, dtype=np.float64).reshape(-1)
    if x.size and not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -1.0, 1.0)


# ── streaming resampler ─────────────────────────────────────────────────────

class _Resampler:
    """Streaming rational-ratio resampler: polyphase windowed sinc (Kaiser).

    Takes any chunk length and returns every output sample the input so far
    determines. The filter history carries across calls, so the chunked
    output is identical to resampling the whole signal in one go."""

    def __init__(self, src_rate: int, dst_rate: int, span_ms: float = 2.0,
                 beta: float = 7.0, rolloff: float = 0.92):
        self.src, self.dst = int(src_rate), int(dst_rate)
        g = math.gcd(self.src, self.dst)
        self.L, self.M = self.dst // g, self.src // g
        self.identity = self.L == self.M
        self.K = 1
        self.delay = 0.0                       # group delay, in input samples
        if not self.identity:
            K = max(4, int(math.ceil(span_ms * 1e-3 * self.src)))   # taps per phase
            n_taps = K * self.L
            cutoff = rolloff * 0.5 * min(self.src, self.dst) / (self.L * self.src)
            n = np.arange(n_taps) - (n_taps - 1) / 2.0
            h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.kaiser(n_taps, beta)
            hp = h.reshape(K, self.L).T.copy()             # [phase, tap] = h[phase + tap*L]
            hp /= hp.sum(axis=1, keepdims=True)            # unit DC gain on every phase
            self.K = K
            self.hp = hp
            self.h = hp[0].copy()                          # the only phase when L == 1
            self.delay = (n_taps - 1) / (2.0 * self.L)
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros(self.K - 1)
        self.n_in = 0
        self.j = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.identity:
            return x
        m = x.size
        if m == 0:
            return np.zeros(0)
        K, L, M = self.K, self.L, self.M
        total = self.n_in + m
        j_end = (total * L - 1) // M + 1
        buf = np.concatenate((self.hist, x))   # buf[i] <-> input n_in - (K-1) + i
        if L == 1:                              # integer decimation
            full = np.convolve(buf, self.h, "valid")        # full[i] <-> newest input n_in + i
            y = full[self.j * M - self.n_in::M][: j_end - self.j]
        elif M == 1:                            # integer interpolation
            y = np.empty((m, L))
            for ph in range(L):
                y[:, ph] = np.convolve(buf, self.hp[ph], "valid")
            y = y.reshape(-1)
        else:
            js = np.arange(self.j, j_end)
            p = js * M
            n = p // L
            ph = p - n * L
            idx = (n - self.n_in + K - 1)[:, None] - np.arange(K)[None, :]
            y = np.einsum("jk,jk->j", buf[idx], self.hp[ph])
        if K > 1:
            self.hist = buf[-(K - 1):].copy()
        self.n_in = total
        self.j = j_end
        return y


# ── far-end history ─────────────────────────────────────────────────────────

class _Ring:
    """Far-end samples by absolute index; written by the speaker thread."""

    def __init__(self, size: int):
        self.size = int(size)
        self.buf = np.zeros(self.size)
        self.n = 0
        self.lock = threading.Lock()

    def clear(self) -> None:
        with self.lock:
            self.buf[:] = 0.0
            self.n = 0

    def write(self, x: np.ndarray) -> None:
        m = x.size
        if m == 0:
            return
        with self.lock:
            if m > self.size:
                self.n += m - self.size
                x, m = x[-self.size:], self.size
            pos = self.n % self.size
            first = min(m, self.size - pos)
            self.buf[pos:pos + first] = x[:first]
            if first < m:
                self.buf[:m - first] = x[first:]
            self.n += m

    def read(self, start: int, count: int) -> np.ndarray:
        """Samples [start, start+count); zeros where not (or no longer) held."""
        out = np.zeros(count)
        with self.lock:
            n = self.n
            lo = max(start, n - self.size, 0)
            hi = min(start + count, n)
            if hi > lo:
                a = lo % self.size
                length = hi - lo
                first = min(length, self.size - a)
                o = lo - start
                out[o:o + first] = self.buf[a:a + first]
                if first < length:
                    out[o + first:o + length] = self.buf[:length - first]
        return out

    @property
    def written(self) -> int:
        return self.n


# ── bulk delay ──────────────────────────────────────────────────────────────

class _DelayEstimator:
    """Bulk echo delay by accumulated GCC-PHAT(beta) at PROC_RATE / 3."""

    DEC = 3

    def __init__(self, rate: int, max_delay_ms: float, seg_s: float = 0.5,
                 neg_ms: float = 10.0):
        self.fs = rate / self.DEC
        self.seg = int(round(seg_s * self.fs))
        self.dmax = int(round(max_delay_ms * 1e-3 * self.fs))
        self.dneg = int(round(neg_ms * 1e-3 * self.fs))
        self.hlen = self.seg + self.dmax + self.dneg
        self.nfft = 1 << int(math.ceil(math.log2(self.hlen)))
        f = np.fft.rfftfreq(self.nfft, 1.0 / self.fs)
        self.band = ((f >= 250.0) & (f <= 3600.0)).astype(np.float64)
        self.far_thr = self.hlen * 9.0 * 10 ** (-58 / 10)   # ~ -58 dBFS over the window
        self.last_par = 0.0
        self.reset()

    def reset(self) -> None:
        self.acc = np.zeros(self.nfft // 2 + 1, complex)
        self.clear_history()

    def clear_history(self) -> None:
        self.far = np.zeros(self.hlen)
        self.mic = np.zeros(self.hlen)
        self.count = 0
        self.filled = 0

    def push(self, far: np.ndarray, mic: np.ndarray):
        k = far.size // self.DEC
        if k == 0:
            return None
        f = far[:k * self.DEC].reshape(k, self.DEC).sum(1)
        m = mic[:k * self.DEC].reshape(k, self.DEC).sum(1)
        self.far[:-k] = self.far[k:]
        self.far[-k:] = f
        self.mic[:-k] = self.mic[k:]
        self.mic[-k:] = m
        self.count += k
        self.filled += k
        if self.count < self.seg or self.filled < self.seg + self.dneg:
            return None
        self.count = 0
        return self._estimate()

    def _estimate(self):
        m = self.mic[self.dmax:self.dmax + self.seg]
        f = self.far
        ef, em = float(f @ f), float(m @ m)
        if ef < self.far_thr or em < 1e-10:
            return None
        cross = np.conj(np.fft.rfft(m, self.nfft)) * np.fft.rfft(f, self.nfft)
        cross *= self.band / math.sqrt(ef * em)
        self.acc = 0.5 * self.acc + cross
        mag = np.abs(self.acc)
        w = 1.0 / (mag ** 0.8 + 1e-3 * mag.max() + 1e-30)
        r = np.abs(np.fft.irfft(self.acc * w, self.nfft)[: self.dmax + self.dneg + 1])
        j = int(np.argmax(r))
        par = float(r[j] / (r.mean() + 1e-30))
        self.last_par = par
        return (self.dmax - j) * self.DEC, par          # delay in PROC_RATE samples


# ── linear echo canceller ───────────────────────────────────────────────────

class _EchoPath:
    """Alignment, bulk delay and the MDF adaptive filter, at PROC_RATE."""

    MIN_LEAK = 0.005
    PAR_HI = 12.0           # adopt a first delay at once (no-echo peaks stay below ~7)
    PAR_LO = 9.0            # ... or after two agreeing estimates

    def __init__(self, ring: _Ring, rate: int, block: int, filter_ms: float,
                 max_delay_ms: float, mic_delay: float):
        self.ring = ring
        self.fs = rate
        self.B, self.N, self.K = block, 2 * block, block + 1
        self.P = max(2, int(math.ceil(filter_ms * 1e-3 * rate / block)))
        self.pre = min(int(round(0.015 * rate)), (self.P * block) // 4)
        self.mic_delay = mic_delay          # mic resampler group delay, PROC_RATE samples
        self.est = _DelayEstimator(rate, max_delay_ms)
        t = (np.arange(block) + 0.5) / block
        self.fade_in = 0.5 - 0.5 * np.cos(np.pi * t)
        self.fade_out = 1.0 - self.fade_in
        self.zeros_b = np.zeros(block)
        self.ss = 0.35 / self.P
        self.spec_avg = block / rate
        self.beta0 = 2.0 * block / rate
        self.beta_max = 0.5 * block / rate
        self.delta = self.N * 1e-9                       # far power regulariser
        self.x_thr = block * 10 ** (-60 / 10)            # "far active": > -60 dBFS
        self.idle_max = int(0.25 * rate)
        self.collect_min = int(0.2 * rate)
        self.jump_tol = int(0.08 * rate)
        self.reset()

    # state ------------------------------------------------------------------

    def reset(self) -> None:
        P, K = self.P, self.K
        self.X = np.zeros((P, K), complex)
        self.Wf = np.zeros((P, K), complex)
        self.Wb = np.zeros((P, K), complex)
        self.x_prev = np.zeros(self.B)
        self.xe = np.zeros(P)
        self.power = np.zeros(K)
        self._reset_filter()
        self.est.reset()
        self.anchor: Optional[int] = None
        self.D: Optional[int] = None
        self._cand: Optional[int] = None
        self._hits = 0
        self._collect: list = []
        self._collect_n = 0
        self._lags: deque = deque()
        self._low = 0
        self._fw_last = -1
        self._idle = 0
        self._s_next: Optional[int] = None
        self._m_next: Optional[int] = None
        self.far_active = False
        self.Pd_lin = self.Pe_lin = 0.0
        self.erle_lin_db = 0.0
        self.Pd_fast = self.Pe_fast = 0.0
        self.erle_fast_db = 0.0
        self.echo_dominant = False
        self.saturated = 0
        self.sey = 0.0
        self.syy = 0.0
        self.res_leak = 1.0

    def _reset_filter(self) -> None:
        self.Wf[:] = 0.0
        self.Wb[:] = 0.0
        self.Eh = np.zeros(self.K)
        self.Yh = np.zeros(self.K)
        self.Pey = self.Pyy = 1e-9
        self.leak = 1.0
        self.adapted = False
        self.sum_adapt = 0.0
        self.Davg1 = self.Davg2 = self.Dvar1 = self.Dvar2 = 0.0
        self.screwed = 0
        self.prop = np.full(self.P, 0.99 / self.P)

    # stream alignment (once per process() call) -----------------------------

    def note_call(self, n_total: int, n_new: int) -> None:
        fw = self.ring.written
        if fw != self._fw_last:
            self._fw_last, self._idle = fw, 0
        else:
            self._idle += n_new
        if fw == 0 or self._idle > self.idle_max:          # speaker stream not running
            if self.anchor is not None or self._collect:
                self._set_anchor(None)
            return
        lag = fw - n_total
        if self.anchor is None:
            self._collect.append(lag)
            self._collect_n += n_new
            if self._collect_n >= self.collect_min:
                self._set_anchor(min(self._collect))
            return
        self._lags.append((n_total, lag))
        while n_total - self._lags[0][0] > int(1.5 * self.fs):
            self._lags.popleft()
        if lag < self.anchor - self.jump_tol:              # far stalled / restarted
            self._low += 1
            if self._low >= 3:
                self._set_anchor(min(l for _, l in list(self._lags)[-3:]))
            return
        self._low = 0
        if n_total - self._lags[0][0] >= int(1.2 * self.fs):
            lo = min(l for _, l in self._lags)
            if lo > self.anchor + self.jump_tol:           # mic dropped samples
                self._set_anchor(lo)

    def _set_anchor(self, anchor: Optional[int]) -> None:
        self.anchor = anchor
        self._collect, self._collect_n = [], 0
        self._lags.clear()
        self._low = 0
        self._s_next = None
        self.est.clear_history()

    # bulk delay ---------------------------------------------------------------

    def _on_estimate(self, tau: int, par: float) -> None:
        tol_same = int(0.002 * self.fs)
        tol_hit = int(0.001 * self.fs)
        if self.D is None:
            if par >= self.PAR_HI:
                self._set_delay(tau)
            elif par >= self.PAR_LO:
                if self._cand is not None and abs(tau - self._cand) <= tol_hit:
                    self._set_delay(tau)
                else:
                    self._cand = tau
            return
        if abs(tau - self.D) <= tol_same:
            self._cand, self._hits = None, 0
            return
        if par < self.PAR_LO:
            return
        if par >= self.PAR_HI and self.erle_fast_db < 6.0:
            self._set_delay(tau)                           # the filter is failing: move now
            return
        if self._cand is not None and abs(tau - self._cand) <= tol_hit:
            self._hits += 1
        else:
            self._cand, self._hits = tau, 1
        if self._hits >= (3 if self.erle_lin_db > 12.0 else 2):
            self._set_delay(tau)

    def _offset(self, D: int) -> int:
        return max(D - self.pre, 0)

    def _set_delay(self, tau: int) -> None:
        if self.D is not None:
            self._shift_filter(self._offset(tau) - self._offset(self.D))
        self.D = int(tau)
        self._cand, self._hits = None, 0
        self._s_next = None

    def _shift_filter(self, delta: int) -> None:
        if delta == 0:
            return
        P, B, N = self.P, self.B, self.N
        for W in (self.Wf, self.Wb):
            w = np.fft.irfft(W, N, axis=1)[:, :B].reshape(-1)
            w2 = np.zeros_like(w)
            if 0 < delta < w.size:
                w2[:w.size - delta] = w[delta:]
            elif -w.size < delta < 0:
                w2[-delta:] = w[:w.size + delta]
            pad = np.zeros((P, N))
            pad[:, :B] = w2.reshape(P, B)
            W[:] = np.fft.rfft(pad, axis=1)

    def _rebuild(self, s: int) -> None:
        """Far spectra history for a new alignment (block starting at s)."""
        P, B = self.P, self.B
        seg = self.ring.read(s - P * B, P * B)
        frames = np.lib.stride_tricks.sliding_window_view(seg, 2 * B)[::B]
        self.X[1:] = np.fft.rfft(frames, axis=1)[::-1]
        self.x_prev = seg[-B:].copy()
        e = (seg.reshape(P, B) ** 2).sum(1)
        self.xe[1:] = e[::-1][:P - 1]

    # one 10 ms block ----------------------------------------------------------

    def block(self, d: np.ndarray, m0: int):
        """Mic block d (internal index m0) -> (echo-free e, echo estimate y or None)."""
        B, N = self.B, self.N
        if self._m_next is not None and m0 != self._m_next:
            self.est.clear_history()                       # we skipped blocks (AEC was off)
            self._s_next = None
        self._m_next = m0 + B
        self.far_active = False
        self.echo_dominant = False
        if self.anchor is None:
            return d, None
        z0 = m0 + self.anchor
        r = self.est.push(self.ring.read(z0, B), d)
        if r is not None:
            self._on_estimate(*r)
        if self.D is None:
            return d, None
        s = z0 - self._offset(self.D)
        if s != self._s_next:
            self._rebuild(s)
        else:
            self.X[1:] = self.X[:-1]
            self.xe[1:] = self.xe[:-1]
        x = self.ring.read(s, B)
        self.X[0] = np.fft.rfft(np.concatenate((self.x_prev, x)))
        self.x_prev = x
        self._s_next = s + B
        Sxx = float(x @ x)
        self.xe[0] = Sxx
        span = float(self.xe.sum())
        if span < 1e-12:                                   # nothing played: nothing to cancel
            return d, self.zeros_b
        self.far_active = span > self.x_thr

        X = self.X
        yf = np.fft.irfft(np.einsum("pk,pk->k", X, self.Wf), N)[B:]
        yb = np.fft.irfft(np.einsum("pk,pk->k", X, self.Wb), N)[B:]
        ef = d - yf
        eb = d - yb
        Sff, See = float(ef @ ef), float(eb @ eb)
        Syy, Sey, Sdd = float(yb @ yb), float(eb @ yb), float(d @ d)
        dy = yb - yf
        Dbf = float(dy @ dy) + 1e-10

        # watchdog: garbage, or the filter adding lots of echo for a while
        if not math.isfinite(Sff + See + Syy) or Sff > 4.0 * N or See > 4.0 * N:
            self._reset_filter()
            return d, self.zeros_b
        if 0.25 * Sff > Sdd + N * 1.5e-7:
            self.screwed += 1
            if self.screwed >= 50:
                self._reset_filter()
                return d, self.zeros_b
        else:
            self.screwed = 0

        # two-path logic: promote the background filter when it is clearly better,
        # roll it back when it is clearly worse (Speex rules)
        diff = Sff - See
        self.Davg1 = 0.6 * self.Davg1 + 0.4 * diff
        self.Davg2 = 0.85 * self.Davg2 + 0.15 * diff
        self.Dvar1 = 0.36 * self.Dvar1 + 0.16 * Sff * Dbf
        self.Dvar2 = 0.7225 * self.Dvar2 + 0.0225 * Sff * Dbf
        if (diff * abs(diff) > Sff * Dbf
                or self.Davg1 * abs(self.Davg1) > 0.5 * self.Dvar1
                or self.Davg2 * abs(self.Davg2) > 0.25 * self.Dvar2):
            self.Davg1 = self.Davg2 = self.Dvar1 = self.Dvar2 = 0.0
            self.Wf[:] = self.Wb
            e_out = self.fade_out * ef + self.fade_in * eb
        else:
            e_out = ef
            if (-diff * abs(diff) > 4.0 * Sff * Dbf
                    or -self.Davg1 * abs(self.Davg1) > 4.0 * self.Dvar1
                    or -self.Davg2 * abs(self.Davg2) > 4.0 * self.Dvar2):
                self.Wb[:] = self.Wf
                eb, yb = ef, yf
                See, Syy = Sff, float(yf @ yf)
                Sey = float(eb @ yb)
                self.Davg1 = self.Davg2 = self.Dvar1 = self.Dvar2 = 0.0
        y_out = d - e_out

        # ERLE statistics, only where the echo estimate claims most of the mic
        # (far-end single talk); double talk and near-only speech are left out
        Syo = float(y_out @ y_out)
        self.echo_dominant = self.far_active and Syo > 0.5 * Sdd
        if self.echo_dominant:
            Soo = float(e_out @ e_out)
            self.Pd_lin = 0.99 * self.Pd_lin + 0.01 * Sdd
            self.Pe_lin = 0.99 * self.Pe_lin + 0.01 * Soo
            self.erle_lin_db = 10.0 * math.log10((self.Pd_lin + 1e-20) / (self.Pe_lin + 1e-20))
            self.Pd_fast = 0.9 * self.Pd_fast + 0.1 * Sdd
            self.Pe_fast = 0.9 * self.Pe_fast + 0.1 * Soo
            self.erle_fast_db = 10.0 * math.log10((self.Pd_fast + 1e-20) / (self.Pe_fast + 1e-20))

        # adaptation (Valin's variable step from the leakage estimate)
        if np.abs(d).max() >= 0.99:
            self.saturated = self.P + 1
        E = np.fft.rfft(np.concatenate((self.zeros_b, eb)))
        Ys = np.fft.rfft(np.concatenate((self.zeros_b, yb)))
        Rf = E.real ** 2 + E.imag ** 2
        Yf = Ys.real ** 2 + Ys.imag ** 2
        X0 = X[0]
        self.power = (1.0 - self.ss) * self.power + self.ss * (X0.real ** 2 + X0.imag ** 2)

        # residual echo the filter output itself explains (regression of e on y,
        # ~100 ms): reacts at once when the path changes or the filter is still
        # converging, while the leakage estimate below takes seconds
        self.sey = 0.9 * self.sey + 0.1 * float(e_out @ y_out)
        self.syy = 0.9 * self.syy + 0.1 * Syo
        leak_c = min((self.sey / (self.syy + 1e-20)) ** 2, 1.0)

        Ehd = Rf - self.Eh
        Yhd = Yf - self.Yh
        Pyy_i = math.sqrt(float(Yhd @ Yhd))
        Pey_i = float(Ehd @ Yhd) / (Pyy_i + 1e-30)
        self.Eh += self.spec_avg * (Rf - self.Eh)
        self.Yh += self.spec_avg * (Yf - self.Yh)
        alpha = min(self.beta0 * Syy, self.beta_max * See) / (See + 1e-30)
        self.Pey = (1.0 - alpha) * self.Pey + alpha * Pey_i
        self.Pyy = max((1.0 - alpha) * self.Pyy + alpha * Pyy_i, 1e-12)
        self.Pey = min(max(self.Pey, self.MIN_LEAK * self.Pyy), self.Pyy)
        self.leak = self.Pey / self.Pyy
        self.res_leak = max(self.leak, leak_c)

        if not self.far_active:
            return e_out, y_out
        if self.saturated:
            self.saturated -= 1
            return e_out, y_out

        RER = (1e-4 * Sxx + 3.0 * self.leak * Syy) / (See + 1e-30)
        RER = min(max(RER, Sey * Sey / (See * Syy + 1e-30)), 0.5)
        if not self.adapted and self.sum_adapt > self.P and self.leak > 0.03:
            self.adapted = True
        if self.adapted:
            e = Rf + 1e-20
            rr = np.minimum(self.leak * Yf, 0.5 * e)
            rr = 0.7 * rr + 0.3 * RER * e
            mu = rr / (e * (self.power + self.delta))
        else:
            rate = 0.0
            if Sxx > N * 1e-7:
                rate = min(0.25 * Sxx, 0.25 * See) / (See + 1e-30)
            self.sum_adapt += rate
            mu = rate / (self.power + self.delta)
        mu[0] = 0.0
        phi = np.fft.irfft(np.conj(X) * (mu * E)[None, :] * self.prop[:, None], N, axis=1)
        phi[:, B:] = 0.0
        self.Wb += np.fft.rfft(phi, axis=1)

        wp = np.sqrt((self.Wb.real ** 2 + self.Wb.imag ** 2).sum(1))
        wp += 0.1 * wp.max() + 1e-12
        self.prop = 0.99 * wp / wp.sum()
        return e_out, y_out


# ── spectral post-filter (residual echo + noise) ────────────────────────────

class _Postfilter:
    """One STFT (sqrt-Hann, 50 % overlap): residual-echo suppression, noise
    suppression and comfort noise. Latency: one hop."""

    def __init__(self, rate: int, hop: int, seed: int = 0x5EED):
        self.rate, self.H, self.L, self.K = rate, hop, 2 * hop, hop + 1
        n = np.arange(self.L)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.L))
        scale = (hop / rate) / 0.010                       # constants are per 10 ms
        self.a_s = 0.8 ** scale                            # MCRA power smoothing
        self.a_d = 0.95 ** scale                           # noise update
        self.a_p = 0.2 ** scale                            # presence smoothing
        self.a_dd = 0.96 ** scale                          # decision-directed weight
        self.r_dec = 0.5 ** scale                          # residual echo release, -3 dB / 10 ms
        self.Lw = max(4, int(round(0.8 * rate / hop)))     # minimum-search sub-window
        self.n_init = max(2, int(round(0.08 * rate / hop)))
        self.delta = 5.0
        self.over = 2.0                                    # residual echo over-estimate
        self.ns_over = 0.25                                # noise over-estimate per unit strength
        self.onset_gamma = 8.0                             # bins this far above noise open at once
        self.g_echo2 = 10 ** (-45 / 10)
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.ebuf = np.zeros(self.L)
        self.ybuf = np.zeros(self.L)
        self.ola = np.zeros(self.H)
        self.N = np.zeros(self.K)
        self.S = np.zeros(self.K)
        self.Smin = np.zeros(self.K)
        self.Stmp = np.zeros(self.K)
        self.p = np.zeros(self.K)
        self.cnt = 0
        self.frames = 0
        self.R = np.zeros(self.K)
        self.Gp = np.ones(self.K)
        self.Pp = np.zeros(self.K)
        self.rng = np.random.default_rng(self.seed)

    def _track_noise(self, Pe: np.ndarray, R: np.ndarray) -> None:
        Sf = Pe.copy()
        Sf[1:-1] = 0.25 * Pe[:-2] + 0.5 * Pe[1:-1] + 0.25 * Pe[2:]
        if self.frames < self.n_init:                     # first ~80 ms: plain average
            f = self.frames
            self.N = (self.N * f + Pe) / (f + 1)
            self.S = (self.S * f + Sf) / (f + 1)
            self.Smin = self.S.copy()
            self.Stmp = self.S.copy()
            self.frames += 1
            return
        self.frames += 1
        self.S = self.a_s * self.S + (1.0 - self.a_s) * Sf
        np.minimum(self.Smin, self.S, out=self.Smin)
        np.minimum(self.Stmp, self.S, out=self.Stmp)
        self.cnt += 1
        if self.cnt >= self.Lw:
            self.Smin = np.minimum(self.Stmp, self.S)
            self.Stmp = self.S.copy()
            self.cnt = 0
        present = (self.S > self.delta * self.Smin) | (R > self.N)
        self.p = self.a_p * self.p + (1.0 - self.a_p) * present
        ad = self.a_d + (1.0 - self.a_d) * self.p
        self.N = ad * self.N + (1.0 - ad) * Pe

    def process(self, e: np.ndarray, y: Optional[np.ndarray], leak: float,
                res: bool, ns: bool, strength: float = 1.0) -> np.ndarray:
        H = self.H
        self.ebuf[:H] = self.ebuf[H:]
        self.ebuf[H:] = e
        E = np.fft.rfft(self.win * self.ebuf)
        Pe = E.real ** 2 + E.imag ** 2
        self.ybuf[:H] = self.ybuf[H:]
        if res and y is not None:
            self.ybuf[H:] = y
            Yw = np.fft.rfft(self.win * self.ybuf)
            R = np.maximum(self.over * leak * (Yw.real ** 2 + Yw.imag ** 2), self.r_dec * self.R)
        else:
            self.ybuf[H:] = 0.0
            R = self.r_dec * self.R if res else np.zeros(self.K)
        self.R = R
        self._track_noise(Pe, R)
        s = min(max(float(strength), 0.0), 3.0)
        if not ns and float(R.max()) <= 1e-14:            # nothing to remove: exact pass-through
            out_spec = E
            self.Gp = np.ones(self.K)
        else:
            N = self.N
            gn2 = 10 ** (-1.8 * s) if ns else 1.0         # noise floor, -18 dB x strength
            interf = ((1.0 + self.ns_over * s) * N if ns else 0.0) + R + _TINY
            gamma = Pe / interf
            gm1 = np.maximum(gamma - 1.0, 0.0)
            xi = self.a_dd * self.Gp * self.Gp * self.Pp / interf + (1.0 - self.a_dd) * gm1
            # decision-directed smoothing lags speech onsets by a frame or two;
            # bins far above the interference (never noise alone) skip that lag
            xi = np.where(gamma > self.onset_gamma, np.maximum(xi, 0.5 * gm1), xi)
            G = xi / (1.0 + xi)
            floor2 = (gn2 * N + self.g_echo2 * R) / (N + R + _TINY)
            G = np.minimum(np.maximum(G, np.sqrt(floor2)), 1.0)
            out_spec = G * E
            cn = np.maximum(gn2 - G * G, 0.0) * N
            if float(cn.max()) > 0.0:
                amp = np.sqrt(cn)
                out_spec = out_spec + amp * (self.rng.standard_normal(self.K)
                                             + 1j * self.rng.standard_normal(self.K))
            self.Gp = G
        self.Pp = Pe
        frame = np.fft.irfft(out_spec, self.L) * self.win
        out = self.ola + frame[:H]
        self.ola = frame[H:].copy()
        return out


# ── chunk <-> hop plumbing ──────────────────────────────────────────────────

class _HopStream:
    """io_rate chunks of any length -> fixed hops at proc_rate -> io_rate, same
    length out, constant latency. The output FIFO is primed (once, by at most
    one hop) only if the chunk sizes ever leave it short."""

    def __init__(self, io_rate: int, proc_rate: int, hop: int, algo_delay: int):
        self.io_rate, self.proc_rate, self.hop = int(io_rate), int(proc_rate), int(hop)
        self.algo_delay = algo_delay                       # proc samples (the STFT hop)
        self.down = _Resampler(io_rate, proc_rate)
        self.up = _Resampler(proc_rate, io_rate)
        # largest possible output shortfall: one hop, plus resampler rounding
        self.worst = (hop if self.down.identity
                      else int(math.ceil(hop * io_rate / proc_rate)) + 2)
        self.reset()

    def reset(self) -> None:
        self.down.reset()
        self.up.reset()
        self.inq = np.zeros(0)
        self.outq = np.zeros(0)
        self.primed = 0

    @property
    def latency(self) -> float:
        """Input-to-output delay in io samples."""
        r = self.io_rate / self.proc_rate
        return self.primed + self.down.delay + (self.algo_delay + self.up.delay) * r

    def run(self, x: np.ndarray, hop_fn: Callable[[np.ndarray], np.ndarray],
            on_input: Optional[Callable[[int], None]] = None) -> np.ndarray:
        z = self.down(x)
        if on_input is not None:
            on_input(z.size)
        q = np.concatenate((self.inq, z)) if self.inq.size else z
        h = self.hop
        nb = q.size // h
        if nb:
            o = self.up(np.concatenate([hop_fn(q[i * h:(i + 1) * h]) for i in range(nb)]))
            self.outq = np.concatenate((self.outq, o)) if self.outq.size else o
        self.inq = q[nb * h:].copy()
        need = x.size
        if self.outq.size < need:
            pad = max(need - self.outq.size, self.worst - self.primed)
            self.outq = np.concatenate((np.zeros(pad), self.outq))
            self.primed += pad
        y = self.outq[:need]
        self.outq = self.outq[need:]
        return y


# ── public API ──────────────────────────────────────────────────────────────

class EchoCanceller:
    """Removes the echo of what the speaker played from the mic signal.

    ``far()`` runs on the speaker callback thread, ``process()`` on the mic
    thread. Output = linear echo canceller + residual echo suppressor (with
    comfort noise), at ``mic_rate``, same length as the input."""

    def __init__(self, mic_rate: int, far_rate: int = 24000, *, filter_ms: float = 150.0,
                 max_delay_ms: float = 400.0):
        self.mic_rate = int(mic_rate)
        self.far_rate = int(far_rate)
        filter_ms = float(min(max(filter_ms, 20.0), 500.0))
        max_delay_ms = float(min(max(max_delay_ms, 20.0), 1500.0))
        self._hop = int(round(PROC_RATE * _HOP_S))
        self._stream = _HopStream(self.mic_rate, PROC_RATE, self._hop, self._hop)
        self._ring = _Ring(int((max_delay_ms + filter_ms) * 1e-3 * PROC_RATE) + 2 * PROC_RATE)
        self._far_rs = _Resampler(self.far_rate, PROC_RATE)
        self._far_lock = threading.Lock()
        self._lock = threading.Lock()
        mic_delay = self._stream.down.delay * PROC_RATE / self.mic_rate
        self._path = _EchoPath(self._ring, PROC_RATE, self._hop, filter_ms, max_delay_ms, mic_delay)
        self._post = _Postfilter(PROC_RATE, self._hop)
        self._ns_strength = 1.0
        self._reset_counters()

    def _reset_counters(self) -> None:
        self._n_mic = 0
        self._m0 = 0
        self._Pd = self._Po = 0.0
        self._erle = 0.0
        self._aec_on = True
        self._ns_on = False

    # speaker thread
    def far(self, pcm: np.ndarray) -> None:
        """Speaker output exactly as played (far_rate, mono float32), called from the
        speaker callback thread every block. Cheap and thread-safe."""
        x = _sanitize(pcm)
        if x.size == 0:
            return
        with self._far_lock:
            self._ring.write(self._far_rs(x))

    # mic thread
    def process(self, mic: np.ndarray) -> np.ndarray:
        """One mic chunk (mic_rate, mono, any length) -> same length, echo removed."""
        return self._run(mic, True, False)

    def _run(self, mic, aec: bool, ns: bool) -> np.ndarray:
        x = _sanitize(mic)
        with self._lock:
            self._aec_on, self._ns_on = aec, ns
            y = self._stream.run(x, self._hop_fn, self._on_input)
        if not np.isfinite(y).all():                       # belt and braces
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y.astype(np.float32)

    def _on_input(self, n_new: int) -> None:
        self._n_mic += n_new
        if self._aec_on:
            self._path.note_call(self._n_mic, n_new)

    def _hop_fn(self, d: np.ndarray) -> np.ndarray:
        m0 = self._m0
        self._m0 += d.size
        path = self._path
        if self._aec_on:
            e, y = path.block(d, m0)
        else:
            e, y = d, None
            path.far_active = path.echo_dominant = False
        out = self._post.process(e, y, path.res_leak, res=self._aec_on, ns=self._ns_on,
                                 strength=self._ns_strength)
        if self._aec_on and path.echo_dominant:
            self._Pd = 0.99 * self._Pd + 0.01 * float(d @ d)
            self._Po = 0.99 * self._Po + 0.01 * float(out @ out)
            self._erle = 10.0 * math.log10((self._Pd + 1e-20) / (self._Po + 1e-20))
        return out

    @property
    def delay_ms(self) -> Optional[float]:
        """Bulk echo delay (far() hand-off to mic arrival), None until known."""
        D = self._path.D
        if D is None:
            return None
        return (D - self._path.mic_delay) * 1000.0 / PROC_RATE

    @property
    def erle_db(self) -> float:
        """Smoothed echo return loss enhancement of the output (dB), over far activity."""
        return self._erle

    @property
    def erle_linear_db(self) -> float:
        """The same for the linear filter alone (before residual echo suppression)."""
        return self._path.erle_lin_db

    @property
    def latency_ms(self) -> float:
        """Processing delay added to the mic signal, in ms."""
        return self._stream.latency * 1000.0 / self.mic_rate

    @property
    def latency_samples(self) -> float:
        return self._stream.latency

    def stats(self) -> dict:
        p = self._path
        return {"delay_ms": self.delay_ms, "erle_db": round(self._erle, 1),
                "erle_linear_db": round(p.erle_lin_db, 1), "leak": round(p.leak, 4),
                "far_active": p.far_active, "adapted": p.adapted,
                "latency_ms": round(self.latency_ms, 2)}

    def reset(self) -> None:
        with self._lock:
            with self._far_lock:
                self._far_rs.reset()
                self._ring.clear()
            self._stream.reset()
            self._path.reset()
            self._post.reset()
            self._reset_counters()


class NoiseSuppressor:
    """Stationary noise suppression (MCRA noise floor + decision-directed Wiener
    gain with a floor), streaming at the native rate, 10 ms latency."""

    def __init__(self, sample_rate: int, *, strength: float = 1.0):
        self.sample_rate = int(sample_rate)
        self.strength = float(strength)
        hop = max(8, int(round(self.sample_rate * _HOP_S)))
        self._stream = _HopStream(self.sample_rate, self.sample_rate, hop, hop)
        self._post = _Postfilter(self.sample_rate, hop)
        self._lock = threading.Lock()

    def process(self, pcm: np.ndarray) -> np.ndarray:
        x = _sanitize(pcm)
        with self._lock:
            y = self._stream.run(x, self._hop_fn)
        return y.astype(np.float32)

    def _hop_fn(self, blk: np.ndarray) -> np.ndarray:
        return self._post.process(blk, None, 0.0, res=False, ns=True, strength=self.strength)

    @property
    def latency_ms(self) -> float:
        return self._stream.latency * 1000.0 / self.sample_rate

    @property
    def latency_samples(self) -> float:
        return self._stream.latency

    def reset(self) -> None:
        with self._lock:
            self._stream.reset()
            self._post.reset()


class AutoGain:
    """Brings the voice to a normal loudness (about -23 dBFS while speaking), whatever the microphone.

    Laptop microphones differ by 40 dB. A quiet one is hard to hear, and worse with translation: the relay clones the
    voice with its loudness, so the translated voice was all but silent too (found 11 Dec, a -60 dBFS talker). The
    gain is learnt from speech only (well above the noise floor, and not while the far side is heard, which would
    turn up its echo), quickly for the first half second of it and slowly after that; peaks are bent, never clipped."""

    TARGET_DB, MIN_DB, MAX_DB = -23.0, -12.0, 36.0
    UP_DB_S, DOWN_DB_S, FIRST_DB_S = 6.0, 20.0, 80.0
    KNEE = 0.5                                            # samples above this are bent towards 1

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)
        self.reset()

    def reset(self) -> None:
        self.gain_db = 0.0
        self._power = 0.0                                 # mean power of the voice so far (before the gain)
        self._voiced_s = 0.0
        self._floor = [0.0, 0.0]                          # lowest level of this and of the previous stretch (dB)
        self._stretch_s = 0.0

    def process(self, pcm: np.ndarray, hold: bool = False) -> np.ndarray:
        """One chunk (any length), amplified. `hold`: do not learn from it."""
        x = np.asarray(pcm, np.float32)
        if x.size == 0:
            return x
        dur = x.size / self.sample_rate
        power = float(np.mean(x.astype(np.float64) ** 2))
        level = 10.0 * math.log10(power + 1e-12)
        self._floor[0] = min(self._floor[0], level)
        self._stretch_s += dur
        if self._stretch_s > 4.0:
            self._floor, self._stretch_s = [level, self._floor[0]], 0.0
        before = self.gain_db
        if not hold and level > max(min(self._floor) + 9.0, -75.0):
            self._voiced_s += dur
            a = max(dur / self._voiced_s, dur / 2.0)      # a plain mean at first, then the last ~2 s of speech
            self._power += min(1.0, a) * (power - self._power)
            want = self.TARGET_DB - 10.0 * math.log10(self._power + 1e-12)
            want = min(self.MAX_DB, max(self.MIN_DB, want))
            up, down = (self.FIRST_DB_S,) * 2 if self._voiced_s < 0.5 else (self.UP_DB_S, self.DOWN_DB_S)
            self.gain_db += min(up * dur, max(-down * dur, want - self.gain_db))
        if self.gain_db == 0.0 and before == 0.0:
            y = x
        else:
            y = x * np.linspace(10 ** (before / 20), 10 ** (self.gain_db / 20), x.size, dtype=np.float32)
        loud = np.abs(y) > self.KNEE
        if loud.any():
            k = self.KNEE
            y = np.where(loud, np.sign(y) * (k + (1 - k) * np.tanh((np.abs(y) - k) / (1 - k))), y).astype(np.float32)
        return y


class VoiceProcessor:
    """AEC then NS (then, if asked, automatic gain), the one object the client holds. Each stage can be off.

    ``aec`` and ``ns`` may be flipped from any thread at any time; they are
    read once per 10 ms hop. Both stages share one STFT, so the latency and
    the output stream stay continuous whatever the toggles.

    ``denoise`` picks the noise suppressor (denoise.py): "classic" (the
    stationary MCRA/Wiener stage of the shared STFT, the default here),
    "rnnoise" or "deepfilter" (a neural suppressor after the echo canceller,
    whose own NS stage then stays off). ``ns`` still switches noise
    suppression as a whole; a neural one is bypassed with its delay kept, so
    the stream stays continuous. A neural one that is not installed falls
    back to "classic"; ``denoise_notice`` then says why."""

    def __init__(self, mic_rate: int, far_rate: int = 24000, *, aec: bool = True,
                 ns: bool = True, ns_strength: float = 1.0, filter_ms: float = 150.0,
                 max_delay_ms: float = 400.0, agc: bool = False, denoise: str = "classic"):
        self.echo = EchoCanceller(mic_rate, far_rate, filter_ms=filter_ms,
                                  max_delay_ms=max_delay_ms)
        self.gain = AutoGain(mic_rate)
        self.agc = bool(agc)
        self.echo._ns_strength = float(ns_strength)
        self.aec = bool(aec)
        self.ns = bool(ns)
        self._denoiser = None
        self.denoise = "classic"
        self.denoise_notice: Optional[str] = None
        self._swap_lock = threading.Lock()
        self.set_denoise(denoise)

    def set_denoise(self, kind: str) -> Optional[str]:
        """Switch the noise suppressor (any thread). Returns a notice if it fell back to "classic"."""
        from .denoise import make_denoiser
        kind = (kind or "classic").lower()
        if kind == "off":                           # "off" is ns=False; the method stays as it was
            self.ns = False
            return None
        den, notice = make_denoiser(kind, self.mic_rate)
        with self._swap_lock:
            old, self._denoiser = self._denoiser, den
            self.denoise = kind if (den is not None or kind == "classic") else "classic"
            self.denoise_notice = notice
        if old is not None and hasattr(old, "close"):
            old.close()
        return notice

    @property
    def mic_rate(self) -> int:
        return self.echo.mic_rate

    def far(self, pcm: np.ndarray) -> None:
        self.echo.far(pcm)

    def process(self, mic: np.ndarray) -> np.ndarray:
        with self._swap_lock:
            den = self._denoiser
        ns = bool(self.ns)
        y = self.echo._run(mic, bool(self.aec), ns and den is None)
        if den is not None:
            den.bypass = not ns
            y = den.process(y)
        if not self.agc:
            return y
        return self.gain.process(y, hold=bool(self.aec and self.echo._path.far_active))

    @property
    def delay_ms(self) -> Optional[float]:
        return self.echo.delay_ms

    @property
    def erle_db(self) -> float:
        return self.echo.erle_db

    @property
    def latency_ms(self) -> float:
        den = self._denoiser
        return self.echo.latency_ms + (den.latency_ms if den is not None else 0.0)

    @property
    def latency_samples(self) -> float:
        den = self._denoiser
        return self.echo.latency_samples + (den.latency_samples if den is not None else 0.0)

    def stats(self) -> dict:
        s = self.echo.stats()
        s.update(aec=self.aec, ns=self.ns, agc=self.agc, gain_db=round(self.gain.gain_db, 1),
                 denoise=self.denoise, latency_ms=round(self.latency_ms, 2))
        return s

    def reset(self) -> None:
        self.gain.reset()
        self.echo.reset()
        den = self._denoiser
        if den is not None:
            den.reset()
