"""Does a lower Opus voice bitrate hurt the relay? ASR WER and speaker similarity on FLEURS through Opus.

The uplink voice goes to the relay as Opus (24 kHz mono, VOIP, 20 ms frames), where Whisper transcribes it and the
TTS clones the speaker from it. So the bitrate matters for ASR accuracy and the cloned voice, not just for how the
voice sounds. For N FLEURS test clips per language: original 16 kHz -> 24 kHz -> Opus at each bitrate -> decoded.

    # step 1, .venv (faster-whisper): code, decode, transcribe with the relay's ASR settings
    python -m train.audio.opus_bitrate run --out outputs/audio/opus_bitrate --n 20
    # step 2, .venv-audio (jiwer, speechbrain): WER and ECAPA similarity to the original
    python -m train.audio.opus_bitrate score --out outputs/audio/opus_bitrate
    # step 3, .venv: clone each speaker from the Opus-coded reference with the relay's own TTS backend
    # (semface.server.backends.QwenBackend: x-vector, fp16 talker on Turing) and speak another sentence
    python -m train.audio.opus_bitrate clone --out outputs/audio/opus_bitrate --n 20
    # step 4, .venv-audio: ECAPA of each clone against the speaker's original (uncoded) clip
    python -m train.audio.opus_bitrate score_clone --out outputs/audio/opus_bitrate

Writes <out>/hyps.json, <out>/summary.json, <out>/clone/timing.json and <out>/summary_clone.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FLEURS = Path("/mnt/pasindu_drive/semface_audio/fleurs")
LANGS = ("en", "es", "fr")
KBPS = (12, 16, 20, 24)


def resample(w: np.ndarray, sr: int, to: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = gcd(sr, to)
    return resample_poly(w, to // g, sr // g).astype(np.float32)


def clips(lang: str, n: int) -> list[dict]:
    seen, out = set(), []
    for line in open(FLEURS / f"{lang}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in seen:                      # one recording per sentence
            continue
        seen.add(r["id"])
        out.append(r)
        if len(out) == n:
            break
    return out


def opus_round_trip(w24: np.ndarray, kbps: float) -> tuple[np.ndarray, float]:
    from semface.server.opus import FRAME_SAMPLES, OpusDecoder, OpusEncoder
    enc, dec = OpusEncoder(kbps), OpusDecoder()
    pad = (-len(w24)) % FRAME_SAMPLES
    x = np.concatenate([w24, np.zeros(pad, np.float32)])
    out, nbytes = [], 0
    for i in range(0, len(x), FRAME_SAMPLES):
        pkt = enc.encode(x[i:i + FRAME_SAMPLES])
        nbytes += len(pkt)
        out.append(dec.decode(pkt))
    y = np.concatenate(out)[:len(w24)]
    return y, 8 * nbytes / (len(x) / 24000) / 1000


def run(args) -> None:
    import soundfile as sf
    from faster_whisper import WhisperModel

    from semface.speech.config import ASRConfig
    cfg = ASRConfig()
    w = WhisperModel(cfg.model, device="cuda", compute_type=cfg.compute_type)
    out = Path(args.out)
    hyps: dict = {"asr": {"model": cfg.model, "compute_type": cfg.compute_type, "beam": cfg.beam_size,
                          "vad": cfg.vad_filter}, "clips": {}}
    for lang in LANGS:
        for c in clips(lang, args.n):
            w16, sr = sf.read(str(FLEURS / lang / c["file"]), dtype="float32")
            w24 = resample(w16, sr, 24000)
            row = {"ref": c["text"], "seconds": round(len(w16) / sr, 2), "hyp": {}, "kbps_measured": {}}
            for name in ("orig", *map(str, KBPS)):
                if name == "orig":
                    y16 = w16
                else:
                    y24, real = opus_round_trip(w24, float(name))
                    row["kbps_measured"][name] = round(real, 2)
                    y16 = resample(y24, 24000, 16000)
                d = out / name / lang
                d.mkdir(parents=True, exist_ok=True)
                sf.write(d / c["file"], y16, 16000)
                segs, _ = w.transcribe(y16, language=lang, beam_size=cfg.beam_size, vad_filter=cfg.vad_filter)
                row["hyp"][name] = " ".join(s.text.strip() for s in segs).strip()
            hyps["clips"][f"{lang}/{c['file']}"] = row
        print(f"{lang}: {args.n} clips done", flush=True)
    (out / "hyps.json").write_text(json.dumps(hyps, ensure_ascii=False, indent=1), encoding="utf-8")


def clone(args) -> None:
    import time

    import soundfile as sf
    import torch

    from semface.server.backends import QwenBackend
    from semface.speech.audio import VoiceReference
    tts = QwenBackend(device="cuda:0", model=args.tts_model)
    out = Path(args.out) / "clone"
    other = {"en": "es", "es": "fr", "fr": "en"}       # speak the next language, as the relay would
    names = ["orig", *(f"{k:g}" for k in args.kbps)]
    rtf, first = [], []
    for lang in LANGS:
        target = other[lang]
        texts = [c["text"] for c in clips(target, args.n + 40)][-args.n:]   # not the reference sentences
        for c, text in zip(clips(lang, args.n), texts):
            w16, sr = sf.read(str(FLEURS / lang / c["file"]), dtype="float32")
            w24 = resample(w16, sr, 24000)[:10 * 24000]  # the relay's reference_max_s
            for name in names:
                if (out / name / lang / c["file"]).exists():   # resumable: extra bitrates on top of a finished run
                    continue
                ref = w24 if name == "orig" else opus_round_trip(w24, float(name))[0]
                voice = tts.make_voice(VoiceReference(ref, 24000, c["text"]))
                t0 = time.perf_counter()
                pieces = []
                for piece in tts.stream(text, target, voice):
                    if not pieces:
                        first.append(time.perf_counter() - t0)
                    pieces.append(piece)
                y = np.concatenate(pieces)
                rtf.append((time.perf_counter() - t0) / (len(y) / 24000))
                d = out / name / lang
                d.mkdir(parents=True, exist_ok=True)
                sf.write(d / c["file"], y, 24000)
        print(f"{lang}->{target}: {args.n} clips x {len(names)} references, RTF p50 "
              f"{np.median(rtf) if rtf else float('nan'):.3f}", flush=True)
    if not rtf:
        return
    timing = {"model": args.tts_model, "gpu": torch.cuda.get_device_name(0),
              "float16_talker": tts.cloner.float16_talker, "dtype": str(tts.cloner.dtype), "fast": tts.cloner.fast,
              "rtf": {"mean": round(float(np.mean(rtf)), 3), "p50": round(float(np.median(rtf)), 3),
                      "p95": round(float(np.percentile(rtf, 95)), 3)},
              "first_audio_s": {"p50": round(float(np.median(first)), 3), "p95": round(float(np.percentile(first, 95)), 3)}}
    if not (out / "timing.json").exists():          # the first, complete run keeps its timing
        (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing), flush=True)


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def score(args) -> None:
    import jiwer
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier
    out = Path(args.out)
    hyps = json.loads((out / "hyps.json").read_text(encoding="utf-8"))
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                           run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})

    def emb(path: Path) -> torch.Tensor:
        w, sr = torchaudio.load(str(path))
        if sr != 16000:
            w = torchaudio.functional.resample(w, sr, 16000)
        return torch.nn.functional.normalize(ecapa.encode_batch(w.mean(0, keepdim=True)).squeeze(), dim=-1)

    names = ["orig", *map(str, KBPS)]
    table: dict = {}
    for lang in LANGS:
        rows = {k: v for k, v in hyps["clips"].items() if k.startswith(lang + "/")}
        refs = [norm(v["ref"]) for v in rows.values()]
        for name in names:
            wer = jiwer.wer(refs, [norm(v["hyp"][name]) for v in rows.values()])
            sims, kb = [], []
            for key, v in rows.items():
                f = key.split("/", 1)[1]
                if name != "orig":
                    sims.append(float(emb(out / "orig" / lang / f) @ emb(out / name / lang / f)))
                    kb.append(v["kbps_measured"][name])
            table.setdefault(name, {})[lang] = {"wer": round(100 * wer, 2), "n": len(rows),
                                                **({"ecapa_vs_orig": round(float(np.mean(sims)), 4),
                                                    "kbps_measured": round(float(np.mean(kb)), 2)} if sims else {})}
    for name in names:
        t = table[name]
        t["mean_wer"] = round(float(np.mean([t[l]["wer"] for l in LANGS])), 2)
        if name != "orig":
            t["mean_ecapa"] = round(float(np.mean([t[l]["ecapa_vs_orig"] for l in LANGS])), 4)
        print(name, json.dumps(t), flush=True)
    (out / "summary.json").write_text(json.dumps({"asr": hyps["asr"], "table": table}, indent=2))


def score_clone(args) -> None:
    """ECAPA cosine of every clone against its speaker's original clip; paired against the uncoded reference."""
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier
    out = Path(args.out)
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                           run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})

    def emb(path: Path) -> torch.Tensor:
        w, sr = torchaudio.load(str(path))
        if sr != 16000:
            w = torchaudio.functional.resample(w, sr, 16000)
        return torch.nn.functional.normalize(ecapa.encode_batch(w.mean(0, keepdim=True)).squeeze(), dim=-1)

    names = ["orig", *sorted((p.name for p in (out / "clone").iterdir() if p.is_dir() and p.name != "orig"), key=float)]
    sims: dict = {n: {} for n in names}
    for lang in LANGS:
        for f in sorted(p.name for p in (out / "clone" / "orig" / lang).glob("*.wav")):
            e = emb(out / "orig" / lang / f)
            for n in names:
                sims[n].setdefault(lang, []).append(float(e @ emb(out / "clone" / n / lang / f)))
    table: dict = {}
    for n in names:
        row = {lang: round(float(np.mean(v)), 4) for lang, v in sims[n].items()}
        allv = np.concatenate([sims[n][lang] for lang in LANGS])
        base = np.concatenate([sims["orig"][lang] for lang in LANGS])
        d = allv - base
        row.update(mean=round(float(allv.mean()), 4), n=int(len(allv)), diff_vs_orig=round(float(d.mean()), 4),
                   diff_ci95=round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4) if n != "orig" else 0.0)
        table[n] = row
        print(n, json.dumps(row), flush=True)
    timing = out / "clone" / "timing.json"
    if not timing.exists() or "rtf" not in timing.read_text():
        timing = Path("/nonexistent")
    (out / "summary_clone.json").write_text(json.dumps(
        {"timing": json.loads(timing.read_text()) if timing.exists() else None, "ecapa_clone_vs_original": table},
        indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("run", "score", "clone", "score_clone"))
    ap.add_argument("--out", default="outputs/audio/opus_bitrate")
    ap.add_argument("--n", type=int, default=20, help="clips per language")
    ap.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base", help="clone step")
    ap.add_argument("--kbps", type=float, nargs="*", default=list(KBPS), help="clone step: Opus rates of the reference")
    args = ap.parse_args()
    {"run": run, "score": score, "clone": clone, "score_clone": score_clone}[args.step](args)


if __name__ == "__main__":
    main()
