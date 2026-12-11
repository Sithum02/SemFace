"""What the relay's recogniser writes for speech it should not translate, and whether Whisper's own guess of the language
catches it (ServerConfig.asr_min_language). Made after the first two-laptop call (11 Dec 2026), where "Thank you." and
"Gracias." came out of speech in neither language.

    python -m train.audio.call_clips build     # ~1,900 clips of 1-4 s: noise, en/es/fr speech and short phrases, Tamil, Hindi
    python -m train.audio.call_clips sinhala   # adds Sinhala (OpenSLR 52), the other language of that call
    python -m train.audio.call_clips score     # Whisper on each, as the relay runs it; prints the table (score sinhala: those only)

Server only (FLEURS in /mnt/pasindu_drive/semface_audio; `build` downloads Tamil and Hindi and speaks the phrases with
the relay's voice model). Results: paper/results/07_speech.md 7.17.
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SR = 16_000
FLEURS = Path("/mnt/pasindu_drive/semface_audio/fleurs")
OUT = Path("/mnt/pasindu_drive/semface_audio/callset")
LANGS = ("en", "es", "fr")
rng = np.random.default_rng(0)


def at_db(x: np.ndarray, level: float) -> np.ndarray:
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 10 ** (level / 20)).astype(np.float32)


def pink(n: int) -> np.ndarray:
    f = np.fft.rfft(rng.standard_normal(n))
    k = np.arange(len(f))
    k[0] = 1
    return np.fft.irfft(f / np.sqrt(k), n)


def speech_start(w: np.ndarray) -> int | None:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(w, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0))
    return max(0, ts[0]["start"] - SR // 10) if ts else None


def fleurs(lang: str, skip: int, count: int):
    import soundfile as sf

    seen: set[int] = set()
    for line in open(FLEURS / f"{lang}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in seen or not Path(r["path"]).exists():
            continue
        seen.add(r["id"])
        if len(seen) > skip:
            yield sf.read(r["path"], dtype="float32")[0], r["text"]
        if len(seen) == skip + count:
            return


def build() -> None:
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    from semface.server.audio import Resampler
    from semface.server.backends import QwenBackend
    from semface.speech.audio import VoiceReference
    from semface.speech.phrases import _TABLE

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def put(x, lang, kind, said=""):
        p = OUT / f"{kind}_{len(rows):04d}.wav"
        sf.write(p, np.clip(x, -1, 1), SR, subtype="PCM_16")
        rows.append({"path": str(p), "lang": lang, "kind": kind, "said": said})

    n = 3 * SR
    for i in range(150):  # hiss, with clicks, breath or hum
        x = at_db(pink(n) if i % 2 else rng.standard_normal(n), rng.uniform(-55, -30))
        if i % 3 == 0:
            for at in rng.integers(0, n - 2000, 6):
                m = int(rng.integers(200, 2000))
                x[at:at + m] += at_db(rng.standard_normal(m) * np.exp(-np.arange(m) / 200), rng.uniform(-30, -15))
        elif i % 3 == 1:
            at = int(rng.integers(0, n // 2))
            x[at:at + SR] += at_db(pink(SR) * np.hanning(SR), rng.uniform(-35, -22))
        if i % 4 == 3:
            x += at_db(np.sin(2 * np.pi * rng.choice([50, 100, 180, 240]) * np.arange(n) / SR), rng.uniform(-40, -25))
        put(x, LANGS[(i // 3) % 3], "noise")

    def pieces(w):
        a = speech_start(w)
        for d in (1, 2, 4) if a is not None else ():
            yield d, np.concatenate([w[a:a + d * SR], np.zeros(SR // 2, np.float32)])

    for lang in LANGS:
        for w, text in fleurs(lang, 0, 80):
            for d, x in pieces(w):
                put(x, lang, f"true{d}", text)
    for conf, kind in (("ta_in", "tamil"), ("hi_in", "hindi")):
        path = hf_hub_download("google/fleurs", f"data/{conf}/audio/dev.tar.gz", repo_type="dataset")
        k = 0
        with tarfile.open(path, "r:gz") as tf:
            for m in tf:
                if not m.isfile() or k == 60:
                    continue
                w = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")[0]
                a = speech_start(w)
                if a is None:
                    continue
                for d, x in pieces(w):
                    put(x, LANGS[k % 3], f"{kind}{d}")
                x = w[a:a + 3 * SR]
                put(at_db(x, -48) + at_db(pink(len(x)), -55), LANGS[k % 3], f"{kind}quiet")  # far from the microphone
                k += 1
    tts = QwenBackend(device="cuda:0")
    for col, lang in enumerate(LANGS):
        phrases = [row.split(" | ")[col].split(" / ")[0] for row in _TABLE.strip().splitlines()]
        for v, (w, text) in enumerate(fleurs(lang, 90, 2)):
            a = speech_start(w) or 0
            voice = tts.make_voice(VoiceReference(w[a:a + 8 * SR], SR, text))
            for phrase in phrases[:: v + 1]:
                x = Resampler(tts.sample_rate, SR)(np.concatenate(list(tts.stream(phrase, lang, voice))))
                x = np.concatenate([np.zeros(SR // 3, np.float32), x, np.zeros(SR // 2, np.float32)])
                put(x + at_db(pink(len(x)), -60), lang, "phrase", phrase)
    (OUT / "manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(len(rows), "clips in", OUT)


def sinhala() -> None:
    """Adds Sinhala, the language spoken most in that call besides English, from OpenSLR 52 (crowd-sourced phone and
    laptop recordings, CC BY-SA 4.0): one 0.9 GB part is downloaded, 60 speakers' utterances cut, the part deleted."""
    import subprocess
    import zipfile

    import soundfile as sf

    url = "https://www.openslr.org/resources/52/asr_sinhala_0.zip"
    part = OUT.parent / "asr_sinhala_0.zip"
    if not part.exists():
        subprocess.run(["curl", "-sSL", "-o", str(part), url], check=True)
    rows = [json.loads(line) for line in open(OUT / "manifest.jsonl", encoding="utf-8")]
    rows = [r for r in rows if not r["kind"].startswith("sinhala")]

    def put(x, lang, kind):
        p = OUT / f"{kind}_{len(rows):04d}.wav"
        sf.write(p, np.clip(x, -1, 1), SR, subtype="PCM_16")
        rows.append({"path": str(p), "lang": lang, "kind": kind, "said": ""})

    k = 0
    with zipfile.ZipFile(part) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".flac"))
        for name in names[:: max(1, len(names) // 400)]:
            if k == 60:
                break
            w, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
            if w.ndim > 1:
                w = w.mean(1)
            if sr != SR:
                from semface.server.audio import Resampler
                w = Resampler(sr, SR)(w)
            a = speech_start(w)
            if a is None or len(w) - a < 2 * SR:
                continue
            for d in (1, 2, 4):
                put(np.concatenate([w[a:a + d * SR], np.zeros(SR // 2, np.float32)]), LANGS[k % 3], f"sinhala{d}")
            x = w[a:a + 3 * SR]
            put(at_db(x, -48) + at_db(pink(len(x)), -55), LANGS[k % 3], "sinhalaquiet")
            k += 1
    (OUT / "manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    part.unlink()
    print(k, "Sinhala utterances,", len(rows), "clips in", OUT)


def score(only: str = "") -> None:
    import soundfile as sf

    from semface.server.backends import WhisperBackend
    from semface.server.config import ServerConfig
    from semface.server.speaker import TRANSLATED

    cfg = ServerConfig()
    asr = WhisperBackend(cfg.asr_model, "cuda:0", cfg.asr_compute_type, cfg.asr_beam).asr
    table = defaultdict(lambda: [0, 0, 0])  # clips, with words, with words after the language check
    tops = defaultdict(lambda: defaultdict(int))  # Whisper's guess of the language, per kind
    for line in open(OUT / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if only and not r["kind"].startswith(only):
            continue
        x = sf.read(r["path"], dtype="float32")[0]
        said = any(w.text.strip(" .") for w in asr.transcribe_words(x, r["lang"]))
        p = asr.language_probabilities(x)
        ok = p.get(r["lang"], 0.0) >= cfg.asr_min_language or max(p, key=p.get) in TRANSLATED
        t = table[r["kind"]]
        t[0] += 1
        t[1] += said
        t[2] += said and ok
        tops[r["kind"]][max(p, key=p.get)] += 1
    print(f"{'':12s} clips  words  words after the check")
    for kind, t in table.items():
        print(f"{kind:12s} {t[0]:5d}  {t[1]:5d}  {t[2]:5d}   guessed: " +
              ", ".join(f"{k} {v}" for k, v in sorted(tops[kind].items(), key=lambda kv: -kv[1])[:4]))


if __name__ == "__main__":
    {"build": build, "sinhala": sinhala, "score": score}[sys.argv[1]](*sys.argv[2:])
