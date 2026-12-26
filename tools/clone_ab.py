"""Voice enrolment test: is a read-aloud recording made in the lobby worth it, and in which cloning mode?

Today the relay clones a voice from the speaker's first 3-15 s of live speech, in x-vector mode (a voice
summary only), because a live transcript is not exact enough for in-context (ICL) cloning. A lobby
recording of shown text gives an exact transcript, so ICL becomes possible. This compares, on clean read
speech of unseen people (LibriSpeech test-clean, English) speaking English, Spanish and French sentences
(FLEURS), through the relay's own TTS path (Qwen3-TTS-1.7B, fast path, fp16 talker):

    xvec10  x-vector from one ~10 s clip          (what the relay can do today, with a clean clip)
    icl10   ICL from the same clip + its exact transcript
    xvec30  x-vector from ~30 s (three clips)
    icl30   ICL from ~30 s + exact transcript
    icl30_ref115 / icl30_ref130   icl30 with the reference itself played 1.15 / 1.3x faster (pitch kept): ICL
            copies the reference's pace, so this may give natively faster speech (the translated voice is ~1.45x
            the source clause, which makes the relay speed nearly every clause up and long speech drift)

The delay question (25 Dec): how fast may the translated voice be played? `stretch` writes copies of
xvec30 / icl30 sped up 1.2-1.5x with the relay's own streaming time-stretcher (server/audio.py), as
conditions `<cond>_x<rate>`, scored like the others. (The 25 Dec run used the phase vocoder, the relay's
stretcher then: UTMOS ~1.3 at every rate; the relay uses WSOLA since 26 Dec, see tools/stretch_check.py.)

Scores: speaker similarity (ECAPA, the metric we report; WavLM-SV too) against a *held-out* clip of the
same person (not the enrolment clip, so copying its recording conditions earns nothing), round-trip
WER/CER (Whisper large-v3), UTMOS, first-audio time, RTF, and runaway outputs (longer than 2.5x the
expected speech). Real same-speaker and different-speaker similarities give the ceiling and the floor.

    python tools/clone_ab.py prep       # LibriSpeech test-clean (346 MB) + FLEURS texts -> <data>/plan.json
    python tools/clone_ab.py generate   # .venv (qwen_tts): wavs + timing
    python tools/clone_ab.py asr        # .venv (faster-whisper)
    python tools/clone_ab.py score      # .venv-audio (speechbrain, jiwer): summary.json
    python tools/clone_ab.py stretch --rates 1.2 1.3 1.4 1.5 --from-conds xvec30 icl30   # then asr, score
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBRI_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
LANG_NAMES = {"en": "English", "es": "Spanish", "fr": "French"}
# name -> (enrolment, ICL, reference played this much faster)
CONDS = {"xvec10": ("enr10", False, 1.0), "icl10": ("enr10", True, 1.0), "xvec30": ("enr30", False, 1.0),
         "icl30": ("enr30", True, 1.0), "icl30_ref115": ("enr30", True, 1.15), "icl30_ref130": ("enr30", True, 1.3)}
DEFAULT_CONDS = ["xvec10", "icl10", "xvec30", "icl30"]
TTS_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
GAP_S = 0.25


def _sentence(text: str) -> str:
    t = text.strip().lower()
    return (t[:1].upper() + t[1:] + ".") if t else t


def prep(args) -> None:
    import numpy as np
    import soundfile as sf
    from semface.speech.audio import VoiceReference, condition_reference
    from train.audio.tts_bench import fleurs_rows

    data = Path(args.data)
    libri = data / "LibriSpeech" / "test-clean"
    if not libri.is_dir():
        data.mkdir(parents=True, exist_ok=True)
        tgz = data / "test-clean.tar.gz"
        if not tgz.is_file():
            print("downloading LibriSpeech test-clean ...", flush=True)
            urllib.request.urlretrieve(LIBRI_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(data)
    sexes = {}
    for line in (data / "LibriSpeech" / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            sexes[parts[0]] = parts[1]
    speakers = {"M": [], "F": []}
    for spk in sorted(sexes, key=int):
        speakers[sexes[spk]].append(spk)
    chosen = [s for pair in zip(speakers["M"], speakers["F"]) for s in pair][:args.speakers]

    enrol_dir = data / "enrol"
    enrol_dir.mkdir(exist_ok=True)
    plan = {"speakers": [], "targets": {}}
    for spk in chosen:
        clips = []
        for trans in sorted((libri / spk).glob("*/*.trans.txt")):
            for line in trans.read_text(encoding="utf-8").splitlines():
                uid, text = line.split(" ", 1)
                path = trans.parent / f"{uid}.flac"
                clips.append({"path": str(path), "text": _sentence(text), "seconds": sf.info(str(path)).duration,
                              "chapter": trans.parent.name})
        held = next((c for c in reversed(clips) if 6 <= c["seconds"] <= 15), None)
        rest = [c for c in clips if c is not held]
        one = next((c for c in rest if 8 <= c["seconds"] <= 12), None)
        if held is None or one is None:
            print(f"{spk}: no suitable clips, skipped", flush=True)
            continue
        three, total = [], 0.0
        for c in rest:
            if c["seconds"] > 14:
                continue
            three.append(c)
            total += c["seconds"]
            if total >= 25:
                break
        entry = {"speaker": spk, "sex": sexes[spk], "heldout": held["path"]}
        for key, parts in (("enr10", [one]), ("enr30", three)):
            wavs, sr = [], 16000
            for c in parts:
                w, sr = sf.read(c["path"], dtype="float32")
                wavs += [w, np.zeros(int(GAP_S * sr), np.float32)]
            ref = condition_reference(VoiceReference(np.concatenate(wavs[:-1]), sr, " ".join(c["text"] for c in parts)))
            out = enrol_dir / f"{spk}_{key}.wav"
            sf.write(out, ref.wav, ref.sample_rate)
            entry[key] = {"wav": str(out), "text": ref.text, "seconds": round(ref.duration, 2)}
        plan["speakers"].append(entry)
        print(f"{spk} {sexes[spk]}: enr10 {entry['enr10']['seconds']} s, enr30 {entry['enr30']['seconds']} s", flush=True)
    for lang in LANG_NAMES:
        rows = [r for r in fleurs_rows(lang) if 40 <= len(r["text"]) <= 160]
        seen, texts = set(), []
        for r in rows[::max(1, len(rows) // (4 * args.sentences))]:
            if r["id"] not in seen:
                seen.add(r["id"])
                texts.append(r["text"])
        plan["targets"][lang] = texts[:args.sentences]
    (data / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"plan: {len(plan['speakers'])} speakers x {args.sentences} sentences x {len(LANG_NAMES)} languages", flush=True)


def generate(args) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from semface.speech.fast_tts import FastQwenTTS, speech_seconds, use_float16_talker

    plan = json.loads((Path(args.data) / "plan.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    model = Qwen3TTSModel.from_pretrained(TTS_REPO, device_map="cuda:0", dtype=dtype)
    if dtype == torch.float32:
        use_float16_talker(model)
    fast = FastQwenTTS(model)
    for cond in args.conds:
        key, icl, ref_speed = CONDS[cond]
        d = out / cond
        if (d / "rows.json").is_file():
            print(f"{cond}: done before, skipped", flush=True)
            continue
        rows, warm = [], True
        for spk in plan["speakers"]:
            ref_wav, sr = sf.read(spk[key]["wav"], dtype="float32")
            if ref_speed != 1.0:
                from semface.server.audio import _stretch
                ref_wav = _stretch(ref_wav, ref_speed)
            t0 = time.time()
            prompt = model.create_voice_clone_prompt(ref_audio=(ref_wav, sr), ref_text=spk[key]["text"] if icl else None,
                                                     x_vector_only_mode=not icl)
            prompt_s = time.time() - t0
            for lang, texts in plan["targets"].items():
                (d / lang).mkdir(parents=True, exist_ok=True)
                for k, text in enumerate(texts):
                    torch.cuda.synchronize()
                    t0, first, pieces = time.time(), None, []
                    for piece in fast.stream(text, LANG_NAMES[lang], prompt):
                        if first is None:
                            torch.cuda.synchronize()
                            first = time.time() - t0
                        pieces.append(piece)
                    torch.cuda.synchronize()
                    gen_s = time.time() - t0
                    wav = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
                    name = f"{lang}/{spk['speaker']}_{k:02d}.wav"
                    sf.write(d / name, wav, fast.sample_rate)
                    secs = len(wav) / fast.sample_rate
                    rows.append({"wav": name, "speaker": spk["speaker"], "lang": lang, "text": text,
                                 "heldout": spk["heldout"], "enrol": spk[key]["wav"], "seconds": round(secs, 2),
                                 "gen_s": round(gen_s, 3), "first_s": round(first or gen_s, 3), "prompt_s": round(prompt_s, 3),
                                 "runaway": secs > 2.5 * max(1.0, speech_seconds(text)), "warmup": warm})
                    warm = False
            print(f"{cond} {spk['speaker']}: {len(rows)} done", flush=True)
        (d / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def stretch(args) -> None:
    """Copies of finished conditions, played `rate` times faster through the relay's streaming stretcher."""
    import numpy as np
    import soundfile as sf
    from semface.server.audio import StreamStretcher
    out = Path(args.out)
    for cond in args.from_conds:
        rows = json.loads((out / cond / "rows.json").read_text(encoding="utf-8"))
        for rate in args.rates:
            d = out / f"{cond}_x{rate:g}"
            if (d / "rows.json").is_file():
                continue
            new = []
            for r in rows:
                wav, sr = sf.read(out / cond / r["wav"], dtype="float32")
                st = StreamStretcher(rate)
                piece = int(0.64 * sr)                      # about one TTS stream chunk, as the relay gets them
                parts = [st.push(wav[i:i + piece]) for i in range(0, len(wav), piece)] + [st.flush()]
                y = np.concatenate([p for p in parts if p is not None and len(p)]) if len(wav) else wav
                (d / r["lang"]).mkdir(parents=True, exist_ok=True)
                sf.write(d / r["wav"], y, sr)
                new.append({**r, "seconds": round(len(y) / sr, 2), "stretched_from": cond, "rate": rate})
            (d / "rows.json").write_text(json.dumps(new, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{d.name}: {len(new)} stretched", flush=True)


def asr(args) -> None:
    from faster_whisper import WhisperModel
    w = WhisperModel("Systran/faster-whisper-large-v3", device="cuda", compute_type="float16")
    for d in sorted(p for p in Path(args.out).iterdir() if (p / "rows.json").is_file()):
        dst = d / "asr.json"
        if dst.is_file():
            continue
        rows = json.loads((d / "rows.json").read_text(encoding="utf-8"))
        hyps = []
        for r in rows:
            segs, _ = w.transcribe(str(d / r["wav"]), language=r["lang"], beam_size=5, vad_filter=False)
            hyps.append(" ".join(s.text.strip() for s in segs))
        dst.write_text(json.dumps(hyps, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{d.name}: transcribed", flush=True)


def score(args) -> None:
    import jiwer
    import numpy as np
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import AutoFeatureExtractor, WavLMForXVector
    from train.audio.tts_bench import normalize

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                           savedir=str(Path(args.out) / "_ecapa"))
    cache: dict = {}

    def load16(path):
        w, sr = torchaudio.load(str(path))
        return torchaudio.functional.resample(w.mean(0), sr, 16000)

    @torch.no_grad()
    def embs(path):
        if path not in cache:
            w = load16(path)
            e = torch.nn.functional.normalize(ecapa.encode_batch(w[None].to(dev)).flatten(), dim=0)
            x = fe(w.numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
            v = torch.nn.functional.normalize(sv(**x).embeddings, dim=-1)[0]
            cache[path] = (e, v)
        return cache[path]

    def mean(xs):
        return round(float(np.mean(xs)), 4) if xs else None

    plan = json.loads((Path(args.data) / "plan.json").read_text(encoding="utf-8"))
    held = [s["heldout"] for s in plan["speakers"]]
    same = [float(embs(s["heldout"])[0] @ embs(s["enr30"]["wav"])[0]) for s in plan["speakers"]]
    diff = [float(embs(a)[0] @ embs(b)[0]) for i, a in enumerate(held) for b in held[i + 1:]]
    table = {"_real": {"ecapa_same_speaker": mean(same), "ecapa_other_speaker": mean(diff)}}
    for d in sorted(p for p in Path(args.out).iterdir() if (p / "asr.json").is_file()):
        rows = json.loads((d / "rows.json").read_text(encoding="utf-8"))
        hyps = json.loads((d / "asr.json").read_text(encoding="utf-8"))
        by_lang: dict = {}
        for r, h in zip(rows, hyps):
            g = by_lang.setdefault(r["lang"], {"ref": [], "hyp": [], "ecapa": [], "ecapa_enrol": [], "wavlm": [], "mos": [],
                                               "first": [], "rtf": [], "runaway": 0, "n": 0})
            out_e, out_v = embs(str(d / r["wav"]))
            held_e, held_v = embs(r["heldout"])
            g["ref"].append(normalize(r["text"]))
            g["hyp"].append(normalize(h))
            g["ecapa"].append(float(out_e @ held_e))
            g["ecapa_enrol"].append(float(out_e @ embs(r["enrol"])[0]))
            g["wavlm"].append(float(out_v @ held_v))
            with torch.no_grad():
                g["mos"].append(float(mos(load16(d / r["wav"])[None].to(dev), 16000)))
            if not r["warmup"]:
                g["first"].append(r["first_s"])
                g["rtf"].append(r["gen_s"] / max(r["seconds"], 1e-3))
            g["runaway"] += int(r["runaway"])
            g["n"] += 1
        table[d.name] = {lang: {"wer": round(100 * jiwer.wer(g["ref"], g["hyp"]), 2),
                                "cer": round(100 * jiwer.cer(g["ref"], g["hyp"]), 2),
                                "ecapa_heldout": mean(g["ecapa"]), "ecapa_enrol": mean(g["ecapa_enrol"]),
                                "wavlm_heldout": mean(g["wavlm"]), "utmos": mean(g["mos"]),
                                "first_audio_s": mean(g["first"]), "rtf": mean(g["rtf"]),
                                "runaway": g["runaway"], "n": g["n"]} for lang, g in by_lang.items()}
        print(d.name, json.dumps(table[d.name]), flush=True)
    print("real:", json.dumps(table["_real"]), flush=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(table, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prep", "generate", "asr", "score", "stretch"))
    ap.add_argument("--data", default="/mnt/pasindu_drive/semface_audio/clone_ab")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "audio" / "clone_ab"))
    ap.add_argument("--speakers", type=int, default=16, help="prep: unseen people, half men, half women")
    ap.add_argument("--sentences", type=int, default=6, help="prep: target sentences per language")
    ap.add_argument("--conds", nargs="+", default=DEFAULT_CONDS, choices=list(CONDS))
    ap.add_argument("--rates", nargs="+", type=float, default=[1.2, 1.3, 1.4, 1.5], help="stretch: speed-ups")
    ap.add_argument("--from-conds", nargs="+", default=["xvec30", "icl30"], help="stretch: conditions to speed up")
    args = ap.parse_args(argv)
    {"prep": prep, "generate": generate, "asr": asr, "score": score, "stretch": stretch}[args.step](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
