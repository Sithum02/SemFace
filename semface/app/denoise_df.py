# coding: utf-8
"""DeepFilterNet 3 (Schröter et al. 2023) as a streaming mic denoiser: --denoise deepfilter.

The deepfilternet package only enhances whole files (df.enhance.enhance). Its model is causal apart from a fixed
2-frame lookahead, so it can run frame by frame; this module does that with the package's own weights and layers:

* STFT, ERB features and their running normalisations come from libdf (the package's Rust core), one 10 ms hop at
  a time, with the normalisation states carried across hops (``erb_norm``/``unit_norm`` take a state).
* The network's only layers that look across time are the two input convolutions (3 frames), the DF pathway
  convolution (5 frames) and three GRUs. The convolutions get a ring buffer of exactly their receptive field, the
  GRUs carry their hidden state; every other layer works on the current frame alone.
* The 2-frame lookahead (the model was trained to see 20 ms ahead) becomes a 20 ms delay: the frame enhanced at
  each hop is the one from two hops ago, and the deep filter (order 5) uses frames t-2 .. t+2.

Latency: 10 ms (STFT) + 20 ms (lookahead) = 30 ms, plus ~2 ms of resampling between the mic rate and 48 kHz.
tests/test_app_denoise.py checks the streaming output against df.enhance on the same audio.

The weights (DeepFilterNet3, ~8 MB) are the package's own; init_df downloads them once into the user cache
(appdirs: %LOCALAPPDATA%/DeepFilterNet/DeepFilterNet/Cache/DeepFilterNet3). The app never downloads during a
call: if they are missing, this raises DenoiserUnavailable (fetch them with
``python -m semface.app.denoise_df --fetch``). It always runs on the CPU (the GPU draws the faces).
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .denoise import DenoiserUnavailable
from .dsp import _HopStream, _sanitize

__all__ = ["DeepFilterDenoiser", "model_dir", "fetch_model"]


def model_dir() -> str:
    from appdirs import user_cache_dir
    return os.path.join(user_cache_dir("DeepFilterNet"), "DeepFilterNet3")


def fetch_model() -> str:
    """Download DeepFilterNet3's weights into the user cache (once, before calls)."""
    from df.enhance import init_df
    init_df(log_level="ERROR")
    return model_dir()


class _DFStream:
    """The DeepFilterNet 3 network, one 48 kHz hop (480 samples) at a time."""

    def __init__(self):
        try:
            import torch
            from df.enhance import init_df
            from df.utils import get_norm_alpha
            from libdf import erb, erb_norm, unit_norm, unit_norm_init
        except Exception as exc:                       # ImportError, or a broken torch/torchaudio pairing
            raise DenoiserUnavailable(f"DeepFilterNet is not installed ({exc}); "
                                      "pip install deepfilternet==0.5.6") from exc
        if not os.path.exists(os.path.join(model_dir(), "checkpoints")):
            raise DenoiserUnavailable("DeepFilterNet3 weights are not downloaded; run "
                                      "python -m semface.app.denoise_df --fetch")
        self.torch = torch
        self._erb, self._erb_norm, self._unit_norm = erb, erb_norm, unit_norm
        model, state, _ = init_df(model_dir(), log_level="ERROR")
        self.model = model.to("cpu").eval()
        self.state = state
        self.alpha = get_norm_alpha(False)
        self.erb_fb = state.erb_widths()
        self.hop = state.hop_size()
        self.nb_df = self.model.nb_df
        self.order = self.model.df_order
        self.la = self.model.df_lookahead                 # = conv lookahead (2) for DeepFilterNet3
        convs = lambda mod: [c for c in mod.modules() if isinstance(c, torch.nn.Conv2d)]
        self.k_in = convs(self.model.enc.erb_conv0)[0].kernel_size[0]      # 3: the input convs' time span
        self.k_df = convs(self.model.df_dec.df_convp)[0].kernel_size[0]    # 5: the DF pathway conv's
        self._unit_norm_init = unit_norm_init
        self.reset()

    def reset(self) -> None:
        torch = self.torch
        self.state.reset()
        self.erb_state = np.linspace(-60.0, -90.0, len(self.erb_fb), dtype=np.float32)[None]   # libdf's init
        self.unit_state = np.asarray(self._unit_norm_init(self.nb_df), np.float32).reshape(1, -1)
        w = self.k_in                                      # input convs see 3 frames: t .. t+2 = the last 3
        self.f_erb = torch.zeros(1, 1, w, len(self.erb_fb))
        self.f_spec = torch.zeros(1, 2, w, self.nb_df)
        self.spec = torch.zeros(1, 1, self.order, self.state.fft_size() // 2 + 1, 2)   # frames t-2 .. t+2
        self.c0 = None                                    # DF pathway conv input: the last 5 c0 frames
        self.h_enc = self.h_erb = self.h_df = None
        self.frames = 0

    def step(self, x: np.ndarray) -> np.ndarray:
        """One hop of 48 kHz audio in -> one hop out (the frame from `la` hops ago, enhanced)."""
        torch = self.torch
        m = self.model
        spec = self.state.analysis(np.asarray(x, np.float32)[None])        # [1, 1, F] complex
        erb = self._erb(spec, self.erb_fb)                                 # [1, 1, E] dB
        erb = self._erb_norm(erb, self.alpha, self.erb_state)              # running mean, state updated
        uspec = self._unit_norm(spec[..., :self.nb_df], self.alpha, self.unit_state)
        with torch.inference_mode():
            self.f_erb = torch.cat([self.f_erb[:, :, 1:], torch.as_tensor(erb).reshape(1, 1, 1, -1)], 2)
            us = torch.view_as_real(torch.as_tensor(uspec).reshape(1, -1))             # [1, Fd, 2]
            self.f_spec = torch.cat([self.f_spec[:, :, 1:], us.permute(2, 0, 1)[None]], 2)
            s = torch.view_as_real(torch.as_tensor(spec).reshape(1, -1))               # [1, F, 2]
            self.spec = torch.cat([self.spec[:, :, 1:], s[None, None]], 2)
            self.frames += 1
            enc = m.enc
            e0 = enc.erb_conv0(self.f_erb)[:, :, -1:]
            e1 = enc.erb_conv1(e0)
            e2 = enc.erb_conv2(e1)
            e3 = enc.erb_conv3(e2)
            c0 = enc.df_conv0(self.f_spec)[:, :, -1:]
            c1 = enc.df_conv1(c0)
            cemb = enc.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
            emb = enc.combine(e3.permute(0, 2, 3, 1).flatten(2), cemb)
            emb, self.h_enc = enc.emb_gru(emb, self.h_enc)
            # ERB mask for frame t (= the middle of the spectrum window)
            dec = m.erb_dec
            b, _, t, f8 = e3.shape
            em, self.h_erb = dec.emb_gru(emb, self.h_erb)
            em = em.view(b, t, f8, -1).permute(0, 3, 1, 2)
            d3 = dec.convt3(dec.conv3p(e3) + em)
            d2 = dec.convt2(dec.conv2p(e2) + d3)
            d1 = dec.convt1(dec.conv1p(e1) + d2)
            mask = dec.conv0_out(dec.conv0p(e0) + d1)                          # [1, 1, 1, E]
            mid = self.order - 1 - self.la
            spec_t = self.spec[:, :, mid:mid + 1]
            spec_m = m.mask(spec_t, mask)
            # deep filter coefficients for frame t, over frames t-2 .. t+2
            self.c0 = c0 if self.c0 is None else torch.cat([self.c0, c0], 2)[:, :, -self.k_df:]
            dfd = m.df_dec
            c, self.h_df = dfd.df_gru(emb, self.h_df)
            if dfd.df_skip is not None:
                c = c + dfd.df_skip(emb)
            pad = self.k_df - self.c0.shape[2]
            c0w = self.c0 if pad <= 0 else torch.cat([torch.zeros_like(self.c0[:, :, :1]).expand(-1, -1, pad, -1),
                                                      self.c0], 2)
            c0p = dfd.df_convp(c0w)[:, :, -1:].permute(0, 2, 3, 1)            # [1, 1, Fd, O*2]
            coefs = dfd.df_out(c).view(1, 1, self.nb_df, dfd.df_out_ch) + c0p
            coefs = m.df_out_transform(coefs)                                  # [1, O, 1, Fd, 2]
            sw = self.spec[0, 0, :, :self.nb_df]                               # [O, Fd, 2]: frames t-2 .. t+2
            cr, ci = coefs[0, :, 0, :, 0], coefs[0, :, 0, :, 1]
            sr, si = sw[..., 0], sw[..., 1]
            out = spec_m.clone()
            out[0, 0, 0, :self.nb_df, 0] = (sr * cr - si * ci).sum(0)
            out[0, 0, 0, :self.nb_df, 1] = (sr * ci + si * cr).sum(0)
            enh = torch.view_as_complex(out[0, 0].contiguous()).numpy()        # [1, F]
        if self.frames <= self.la:                         # nothing enhanced yet: the lookahead is filling
            enh = np.zeros_like(enh)
        return self.state.synthesis(enh[None].astype(np.complex64))[0]       # [hop]


class DeepFilterDenoiser:
    """Streaming DeepFilterNet 3 at any io rate: process(chunk) -> same length, constant latency (~32 ms).
    ``bypass`` passes the signal through with the same delay (continuous output when switched off)."""

    RATE = 48000

    def __init__(self, io_rate: int):
        self.io_rate = int(io_rate)
        self._df = _DFStream()
        hop = self._df.hop
        delay = hop + self._df.la * hop                   # STFT (fft - hop = one hop) + the lookahead
        self._stream = _HopStream(self.io_rate, self.RATE, hop, delay)
        self._delay = np.zeros(delay)                     # bypass: the same delay
        self.bypass = False
        self._lock = threading.Lock()

    def process(self, pcm) -> np.ndarray:
        x = _sanitize(pcm)
        with self._lock:
            y = self._stream.run(x, self._hop)
        return y.astype(np.float32)

    def _hop(self, blk: np.ndarray) -> np.ndarray:
        line = np.concatenate([self._delay, blk])
        self._delay = line[blk.size:]
        if self.bypass:
            self._df.step(blk)                            # keep its state going, so switching back is clean
            return line[:blk.size]
        return np.clip(self._df.step(blk).astype(np.float64), -1.0, 1.0)

    @property
    def latency_ms(self) -> float:
        return self._stream.latency * 1000.0 / self.io_rate

    @property
    def latency_samples(self) -> float:
        return self._stream.latency

    def reset(self) -> None:
        with self._lock:
            self._df.reset()
            self._stream.reset()
            self._delay[:] = 0.0

    def close(self) -> None:
        pass


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print("DeepFilterNet3 weights in", fetch_model())
    else:
        print(__doc__)
