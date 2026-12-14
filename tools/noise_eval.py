"""Mic noise suppression on public speech in public rain and street noise: none / classic / RNNoise / DeepFilterNet.

Runs on the server (never the user's laptop). Speech: FLEURS test (en, es, fr). Noise: ESC-50 "rain" (CC BY-NC),
DEMAND STRAFFIC (street traffic) and SPSQUARE (public square) (CC BY-SA 3.0). Mixed at 0/5/10/15 dB SNR at 48 kHz
(the mic's rate), processed by the app's own mic chain (dsp.VoiceProcessor, echo canceller off, one 20 ms chunk at
a time), aligned by its reported latency and scored at 16 kHz against the clean speech: PESQ-WB and ESTOI.
Also the CPU time per second of audio (one thread).

    python tools/noise_eval.py prep  --data ~/semface_data/noise_eval
    python tools/noise_eval.py run   --data ~/semface_data/noise_eval --jobs 16
    python tools/noise_eval.py table --data ~/semface_data/noise_eval
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RATE, SCORE_RATE, CHUNK = 48000, 16000, 960          # mic rate, scoring rate, 20 ms chunks
METHODS = ("none", "classic", "rnnoise", "deepfilter")
SNRS = (0, 5, 10, 15)
LANGS = ("en", "es", "fr")
ESC50 = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
DEMAND = "https://zenodo.org/records/1227121/files/{}_16k.zip"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = np.gcd(src, dst)
    return resample_poly(x, dst // g, src // g).astype(np.float32)


def prep(data: Path, per_lang: int) -> None:
    import soundfile as sf
    from semface.speech.evaluation.fleurs import load_fleurs
    (data / "speech").mkdir(parents=True, exist_ok=True)
    (data / "noise").mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        other = "en" if lang != "en" else "es"
        for it in load_fleurs(lang, other, limit=per_lang, seed=1, data_dir=data / "fleurs"):
            x, sr = sf.read(it.audio_path, dtype="float32")
            sf.write(data / "speech" / f"{lang}_{it.id}.wav", _resample(x, sr, RATE), RATE)
    meta = list(csv.DictReader(io.StringIO(_get(f"{ESC50}/meta/esc50.csv").decode())))
    rain = [m["filename"] for m in meta if m["category"] == "rain"]
    parts = []
    for name in rain:
        x, sr = sf.read(io.BytesIO(_get(f"{ESC50}/audio/{name}")), dtype="float32")
        parts.append(_resample(x if x.ndim == 1 else x.mean(1), sr, RATE))
    sf.write(data / "noise" / "rain.wav", np.concatenate(parts), RATE)
    for env, name in (("STRAFFIC", "street"), ("SPSQUARE", "square")):
        z = zipfile.ZipFile(io.BytesIO(_get(DEMAND.format(env))))
        ch = sorted(n for n in z.namelist() if n.endswith(".wav"))[0]        # one channel of the array
        x, sr = sf.read(io.BytesIO(z.read(ch)), dtype="float32")
        sf.write(data / "noise" / f"{name}.wav", _resample(x, sr, RATE), RATE)
    print("speech:", len(list((data / "speech").glob("*.wav"))), "noise:", [p.name for p in (data / "noise").glob("*.wav")])


def _mix(clean: np.ndarray, noise: np.ndarray, snr: float, rng: random.Random) -> np.ndarray:
    start = rng.randrange(0, max(1, len(noise) - len(clean)))
    n = np.resize(noise[start:start + len(clean)], len(clean)).astype(np.float64)
    ps, pn = np.mean(clean.astype(np.float64) ** 2), np.mean(n ** 2) + 1e-12
    y = clean + n * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    return (y / max(1.0, np.abs(y).max() / 0.99)).astype(np.float32)


def _process(method: str, x: np.ndarray) -> tuple[np.ndarray, float]:
    """The app's mic chain, chunk by chunk; output aligned to the input; CPU seconds."""
    if method == "none":
        return x, 0.0
    from semface.app.dsp import VoiceProcessor
    vp = VoiceProcessor(RATE, 24000, aec=False, ns=True, denoise=method)
    assert vp.denoise == method, vp.denoise_notice
    pad = np.concatenate([x, np.zeros(RATE // 5, np.float32)])
    t0 = time.process_time()
    out = np.concatenate([vp.process(pad[i:i + CHUNK]) for i in range(0, len(pad) - CHUNK + 1, CHUNK)])
    cpu = time.process_time() - t0
    lag = int(round(vp.latency_samples))
    return out[lag:lag + len(x)], cpu


def _job(args) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    import soundfile as sf
    from pesq import pesq
    from pystoi import stoi
    speech_path, noise_dir, seed, methods = args
    clean, _ = sf.read(speech_path, dtype="float32")
    rng = random.Random(seed)
    rows = []
    clean16 = _resample(clean, RATE, SCORE_RATE)
    for noise_path in sorted(Path(noise_dir).glob("*.wav")):
        noise, _ = sf.read(noise_path, dtype="float32")
        for snr in SNRS:
            noisy = _mix(clean, noise, snr, rng)
            for m in methods:
                y, cpu = _process(m, noisy)
                y16 = _resample(y, RATE, SCORE_RATE)[:len(clean16)]
                rows.append(dict(clip=Path(speech_path).stem, noise=noise_path.stem, snr=snr, method=m,
                                 pesq=float(pesq(SCORE_RATE, clean16, y16, "wb")),
                                 estoi=float(stoi(clean16, y16, SCORE_RATE, extended=True)),
                                 rtf=cpu / (len(clean) / RATE)))
    return rows


def run(data: Path, jobs: int, rows_name: str = "rows.jsonl") -> None:
    from multiprocessing import get_context
    clips = sorted((data / "speech").glob("*.wav"))
    tasks = [(str(c), str(data / "noise"), i, METHODS) for i, c in enumerate(clips)]
    out = data / rows_name
    done = {json.loads(l)["clip"] for l in open(out)} if out.exists() else set()
    tasks = [t for t in tasks if Path(t[0]).stem not in done]
    with get_context("spawn").Pool(jobs) as pool, open(out, "a") as f:
        for rows in pool.imap_unordered(_job, tasks):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print("clip done", rows[0]["clip"], flush=True)


def table(data: Path, rows_name: str = "rows.jsonl") -> None:
    rows = [json.loads(l) for l in open(data / rows_name)]
    res = {}
    lines = ["| noise | SNR dB | " + " | ".join(f"{m} PESQ / ESTOI" for m in METHODS) + " |",
             "|---|---|" + "---|" * len(METHODS)]
    for noise in sorted({r["noise"] for r in rows}) + ["all"]:
        for snr in SNRS:
            cells = []
            for m in METHODS:
                sel = [r for r in rows if r["method"] == m and r["snr"] == snr and noise in ("all", r["noise"])]
                p, e = np.mean([r["pesq"] for r in sel]), np.mean([r["estoi"] for r in sel])
                res[f"{noise}/{snr}/{m}"] = dict(pesq=round(float(p), 3), estoi=round(float(e), 3), n=len(sel))
                cells.append(f"{p:.2f} / {e:.3f}")
            lines.append(f"| {noise} | {snr} | " + " | ".join(cells) + " |")
    rtf = {m: round(float(np.mean([r["rtf"] for r in rows if r["method"] == m])), 4) for m in METHODS}
    lines.append("")
    lines.append("CPU per second of audio (one server thread): " + ", ".join(f"{m} {v:.3f}" for m, v in rtf.items()))
    (data / "table.md").write_text("\n".join(lines) + "\n")
    (data / "summary.json").write_text(json.dumps(dict(results=res, rtf=rtf, clips=len({r['clip'] for r in rows})),
                                                  indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "table"])
    ap.add_argument("--data", type=Path, default=Path.home() / "semface_data" / "noise_eval")
    ap.add_argument("--per-lang", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--methods", default=",".join(METHODS), help="comma list")
    ap.add_argument("--rows", default="rows.jsonl", help="results file inside --data")
    a = ap.parse_args()
    globals()["METHODS"] = tuple(a.methods.split(","))
    {"prep": lambda: prep(a.data, a.per_lang), "run": lambda: run(a.data, a.jobs, a.rows), "table": lambda: table(a.data, a.rows)}[a.cmd]()
