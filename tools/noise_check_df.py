"""Check the streaming DeepFilterNet against df.enhance, and time every denoiser on one CPU thread (15 Dec 2026).

    python tools/noise_check_df.py SPEECH.wav [NOISE.wav]

Runs where the evaluation runs (the server), never in a call. Prints JSON.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402


def load(path, sr):
    import librosa
    x, r = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    return librosa.resample(x, orig_sr=r, target_sr=sr) if r != sr else x


def run_stream(den, x, chunk):
    out, t = [], 0.0
    for i in range(0, x.size - chunk + 1, chunk):
        t0 = time.perf_counter()
        out.append(den.process(x[i:i + chunk]))
        t += time.perf_counter() - t0
    return np.concatenate(out), t


def main():
    import torch
    torch.set_num_threads(1)
    from semface.app.denoise import RNNoiseDenoiser
    from semface.app.denoise_df import DeepFilterDenoiser
    from semface.app.dsp import VoiceProcessor
    sr = 48000
    speech = load(sys.argv[1], sr)[: sr * 8]
    rng = np.random.default_rng(0)
    if len(sys.argv) > 2:
        noise = load(sys.argv[2], sr)
        noise = np.resize(noise, speech.size)
    else:
        noise = rng.standard_normal(speech.size).astype(np.float32)
    noise *= np.sqrt(np.mean(speech ** 2) / np.mean(noise ** 2)) / 10 ** (5 / 20)          # 5 dB SNR
    x = (speech + noise).astype(np.float32)
    res = {"seconds": x.size / sr}

    # offline reference
    from df.enhance import enhance, init_df
    model, state, _ = init_df(log_level="ERROR")
    off = enhance(model.to("cpu"), state, torch.from_numpy(x[None])).numpy()[0]
    den = DeepFilterDenoiser(sr)
    y, t = run_stream(den, x, int(sr * 0.02))
    L = int(round(den.latency_samples))
    a, b = y[L:], off[: y.size - L]
    err = 10 * np.log10(np.sum(b ** 2) / max(np.sum((a - b) ** 2), 1e-20))
    res["deepfilter"] = {"latency_ms": round(den.latency_ms, 2), "rtf_1thread": round(t / res["seconds"], 4),
                         "ms_per_20ms_chunk": round(1000 * t / (y.size / (sr * 0.02)), 3),
                         "match_offline_db": round(float(err), 2)}
    for name, mk in (("rnnoise", lambda r: RNNoiseDenoiser(r)),
                     ("classic", lambda r: VoiceProcessor(r, aec=False, ns=True, denoise="classic")),
                     ("dsp_rnnoise", lambda r: VoiceProcessor(r, aec=True, ns=True, denoise="rnnoise")),
                     ("dsp_deepfilter", lambda r: VoiceProcessor(r, aec=True, ns=True, denoise="deepfilter"))):
        for r in (48000, 44100):
            xr = load_resample(x, sr, r)
            d = mk(r)
            _, t = run_stream(d, xr, int(r * 0.02))
            res[f"{name}@{r}"] = {"latency_ms": round(d.latency_ms, 2), "rtf_1thread": round(t / res["seconds"], 4),
                                  "ms_per_20ms_chunk": round(1000 * t / (xr.size / (r * 0.02)), 3)}
    print(json.dumps(res, indent=1))


def load_resample(x, sr, r):
    if r == sr:
        return x
    import librosa
    return librosa.resample(x, orig_sr=sr, target_sr=r).astype(np.float32)


if __name__ == "__main__":
    main()
