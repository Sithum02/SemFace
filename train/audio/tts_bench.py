"""Which voice-cloning TTS backbone to fine-tune: each candidate speaks the same FLEURS test sentences in
English, Spanish and French, cloning a FLEURS speaker from another clip, on one T4 (Turing, like the server).

Steps:
    generate --model qwen3-0.6b      (Kaggle or the server) wavs + timing into <out>/<model>/
    asr                              (a venv with faster-whisper) Whisper large-v3 transcripts of every wav
    score                            (.venv-audio) intelligibility (WER/CER of the transcripts), speaker
                                     similarity (WavLM-SV cosine, reference vs output) and UTMOS (naturalness)

Run as a Kaggle script with no arguments, it installs the backend named in KAGGLE_MODEL and runs `generate`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
import time
import unicodedata
from pathlib import Path, PurePosixPath

LANGS = {"en": ("en_us", "English"), "es": ("es_419", "Spanish"), "fr": ("fr_fr", "French")}
N_PER_LANG = 30
MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",     # the relay's current TTS
    "qwen3-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    # the same two through semface/speech/fast_tts.py (CUDA graph, streamed): what the relay would run.
    # Run from the repo root. The voice prompt is built before the timer, as the relay builds it once per speaker.
    "qwen3-0.6b-fast": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwen3-1.7b-fast": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    # ... with the talker in float16 and the code predictor in float32 (fast_tts.use_float16_talker)
    "qwen3-0.6b-fast16": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwen3-1.7b-fast16": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "chatterbox-mtl": "ResembleAI/chatterbox",
    "xtts-v2": "tts_models/multilingual/multi-dataset/xtts_v2",
}
INSTALL = {
    "qwen3-0.6b": ["qwen-tts==0.1.1", "transformers==4.57.3"],
    "qwen3-1.7b": ["qwen-tts==0.1.1", "transformers==4.57.3"],
    "chatterbox-mtl": ["chatterbox-tts"],
    "xtts-v2": ["coqui-tts"],
}
KAGGLE_MODEL = ""  # set in the pushed copy


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def fleurs_rows(lang: str) -> list[dict]:
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/{LANGS[lang][0]}/test.tsv", repo_type="dataset")
    rows = []
    with open(tsv, encoding="utf-8", newline="") as f:
        for c in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(c) >= 7:
                rows.append({"id": int(c[0]), "file": c[1], "text": c[2].strip(), "seconds": int(c[5]) / 16000, "gender": c[6]})
    return sorted(rows, key=lambda r: (r["id"], r["file"]))


def select_pairs(lang: str) -> list[dict]:
    """N targets (text of one sentence) each cloned from a 4-12 s clip of a *different* sentence,
    genders alternating. Deterministic, so every model gets the same pairs."""
    rows = fleurs_rows(lang)
    refs = [r for r in rows if 4 <= r["seconds"] <= 12]
    by_g = {g: [r for r in refs if r["gender"] == g] for g in ("MALE", "FEMALE")}
    texts = [r for r in rows if 20 <= len(r["text"]) <= 220]
    step = max(1, len(texts) // N_PER_LANG)
    pairs = []
    for k, t in enumerate(texts[::step][:N_PER_LANG]):
        pool = by_g["MALE" if k % 2 else "FEMALE"] or refs
        ref = next(r for r in pool[(k * 7) % len(pool):] + pool if r["id"] != t["id"])
        pairs.append({"k": k, "text": t["text"], "ref_file": ref["file"], "ref_text": ref["text"], "ref_gender": ref["gender"]})
    return pairs


def extract(lang: str, files: set[str], out_dir: Path) -> None:
    from huggingface_hub import hf_hub_download
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {f for f in files if not (out_dir / f).is_file()}
    if not want:
        return
    with tarfile.open(hf_hub_download("google/fleurs", f"data/{LANGS[lang][0]}/audio/test.tar.gz", repo_type="dataset"), "r:gz") as tar:
        for m in tar:
            n = PurePosixPath(m.name).name
            if m.isfile() and n in want:
                (out_dir / n).write_bytes(tar.extractfile(m).read())


class Speaker:
    def __init__(self, name: str):
        import torch
        self.name, self.repo = name, MODELS[name]
        if name.startswith("qwen3"):
            from qwen_tts import Qwen3TTSModel
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32  # fp16 never stops
            self.model = Qwen3TTSModel.from_pretrained(self.repo, device_map="cuda:0", dtype=dtype)
            if name.endswith(("-fast", "-fast16")):
                from semface.speech.fast_tts import FastQwenTTS, use_float16_talker
                if name.endswith("-fast16"):
                    use_float16_talker(self.model)
                self.fast = FastQwenTTS(self.model)
        elif name == "chatterbox-mtl":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        else:
            os.environ["COQUI_TOS_AGREED"] = "1"
            from TTS.api import TTS
            self.model = TTS(self.repo).to("cuda")

    fast = None
    first_s = None      # time to the first streamed piece (fast path only)
    _prompt = None

    def prepare(self, ref_path: str, ref_text: str) -> None:
        """Untimed per-speaker setup: the fast path's voice prompt (the relay builds it once per speaker)."""
        if self.fast is not None:
            import soundfile as sf
            wav, sr = sf.read(ref_path, dtype="float32")
            self._prompt = self.model.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=ref_text, x_vector_only_mode=False)

    def __call__(self, text: str, lang: str, ref_path: str, ref_text: str):
        import numpy as np
        if self.fast is not None:
            import torch
            t0, pieces = time.time(), []
            for piece in self.fast.stream(text, LANGS[lang][1], self._prompt):
                if not pieces:
                    torch.cuda.synchronize()
                    self.first_s = time.time() - t0
                pieces.append(piece)
            return (np.concatenate(pieces) if pieces else np.zeros(0, np.float32)), self.fast.sample_rate
        if self.name.startswith("qwen3"):
            import soundfile as sf
            wav, sr = sf.read(ref_path, dtype="float32")
            prompt = self.model.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=ref_text, x_vector_only_mode=False)
            out, sr = self.model.generate_voice_clone(text=[text], language=LANGS[lang][1], voice_clone_prompt=prompt,
                                                      max_new_tokens=min(1500, 40 + 2 * len(text)))
            return np.asarray(out[0], dtype=np.float32), sr
        if self.name == "chatterbox-mtl":
            w = self.model.generate(text, language_id=lang, audio_prompt_path=ref_path)
            return w.squeeze(0).cpu().numpy().astype(np.float32), self.model.sr
        w = self.model.tts(text=text, speaker_wav=ref_path, language=lang)
        return np.asarray(w, dtype=np.float32), self.model.synthesizer.output_sample_rate


def generate(args) -> None:
    import soundfile as sf
    import torch
    out = Path(args.out) / args.model
    fleurs = Path(args.fleurs)
    torch.cuda.reset_peak_memory_stats()
    spk = Speaker(args.model)
    timing, all_pairs = {}, {}
    for lang in LANGS:
        pairs = select_pairs(lang)[:args.limit or None]
        extract(lang, {p["ref_file"] for p in pairs}, fleurs / lang)
        (out / lang).mkdir(parents=True, exist_ok=True)
        gen_s = audio_s = 0.0
        firsts = []
        for p in pairs:
            spk.prepare(str(fleurs / lang / p["ref_file"]), p["ref_text"])
            torch.cuda.synchronize()
            t0 = time.time()
            wav, sr = spk(p["text"], lang, str(fleurs / lang / p["ref_file"]), p["ref_text"])
            torch.cuda.synchronize()
            dt = time.time() - t0
            if p["k"] > 0:   # the first call warms up
                gen_s, audio_s = gen_s + dt, audio_s + len(wav) / sr
                if spk.first_s is not None:
                    firsts.append(spk.first_s)
            sf.write(out / lang / f"{p['k']:03d}.wav", wav, sr)
            p.update(seconds=round(len(wav) / sr, 2), gen_s=round(dt, 2))
        timing[lang] = {"n": len(pairs), "rtf": round(gen_s / max(audio_s, 1e-6), 3), "mean_gen_s": round(gen_s / max(1, len(pairs) - 1), 2)}
        if firsts:
            timing[lang]["first_audio_s"] = round(sum(firsts) / len(firsts), 3)
        all_pairs[lang] = pairs
        print(f"{args.model} {lang}: {timing[lang]}", flush=True)
    timing["gpu"] = torch.cuda.get_device_name(0)
    timing["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (out / "pairs.json").write_text(json.dumps(all_pairs, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "timing.json").write_text(json.dumps(timing, indent=1))


def asr(args) -> None:
    """Whisper large-v3 transcripts of every generated wav (needs faster-whisper)."""
    from faster_whisper import WhisperModel
    cpu = args.device == "cpu"
    w = WhisperModel("Systran/faster-whisper-large-v3", device=args.device, compute_type="int8" if cpu else "float16",
                     cpu_threads=args.threads if cpu else 0)
    for d in sorted(p for p in Path(args.out).iterdir() if (p / "pairs.json").is_file()):
        dst = d / "asr.json"
        if dst.is_file():
            continue
        pairs, res = json.loads((d / "pairs.json").read_text(encoding="utf-8")), {}
        for lang, ps in pairs.items():
            res[lang] = []
            for p in ps:
                segs, _ = w.transcribe(str(d / lang / f"{p['k']:03d}.wav"), language=lang, beam_size=5, vad_filter=False)
                res[lang].append(" ".join(s.text.strip() for s in segs))
        dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{d.name}: transcribed", flush=True)


def score(args) -> None:
    """WER/CER of the transcripts, speaker similarity to the reference clip (WavLM-SV; ECAPA-TDNN too when
    speechbrain is installed: WavLM-SV saturates at 0.94-0.98 on these clips), UTMOS."""
    import jiwer
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    dev = args.device
    if dev == "cpu":
        torch.set_num_threads(args.threads)
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                               savedir=str(Path(args.out) / "_ecapa"))
    except Exception as e:  # noqa: BLE001
        print("no ECAPA:", type(e).__name__, e, flush=True)
        ecapa = None

    def load16(path):
        w, sr = torchaudio.load(str(path))
        return torchaudio.functional.resample(w.mean(0), sr, 16000)

    @torch.no_grad()
    def ecapa_emb(w):
        return torch.nn.functional.normalize(ecapa.encode_batch(w[None].to(dev)).flatten(), dim=0)

    @torch.no_grad()
    def emb(w):
        x = fe(w.numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
        return torch.nn.functional.normalize(sv(**x).embeddings, dim=-1)[0]

    table = {}
    for d in sorted(p for p in Path(args.out).iterdir() if (p / "asr.json").is_file()):
        pairs = json.loads((d / "pairs.json").read_text(encoding="utf-8"))
        hyps = json.loads((d / "asr.json").read_text(encoding="utf-8"))
        timing = json.loads((d / "timing.json").read_text())
        for lang, ps in pairs.items():
            refs_t = [normalize(p["text"]) for p in ps]
            hyp_t = [normalize(h) for h in hyps[lang]]
            sims, esims, moses = [], [], []
            for p in ps:
                g = load16(d / lang / f"{p['k']:03d}.wav")
                r = load16(Path(args.fleurs) / lang / p["ref_file"])
                sims.append(float(emb(g) @ emb(r)))
                if ecapa is not None:
                    esims.append(float(ecapa_emb(g) @ ecapa_emb(r)))
                with torch.no_grad():
                    moses.append(float(mos(g[None].to(dev), 16000)))
            table.setdefault(d.name, {})[lang] = {
                "wer": round(100 * jiwer.wer(refs_t, hyp_t), 2), "cer": round(100 * jiwer.cer(refs_t, hyp_t), 2),
                "spk_sim": round(sum(sims) / len(sims), 4), "utmos": round(sum(moses) / len(moses), 3), **timing.get(lang, {})}
            if esims:
                table[d.name][lang]["ecapa_sim"] = round(sum(esims) / len(esims), 4)
        print(d.name, json.dumps(table[d.name]), flush=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(table, indent=2))


def kaggle_main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *INSTALL[KAGGLE_MODEL]], check=False)
    if KAGGLE_MODEL == "chatterbox-mtl":
        # chatterbox pins an older torch; Kaggle's newer torchvision then breaks `import transformers`
        # ("operator torchvision::nms does not exist"). Chatterbox does not use torchvision.
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchvision"], check=False)
    sys.argv = [sys.argv[0], "generate", "--model", KAGGLE_MODEL, "--out", "/kaggle/working/tts_bench",
                "--fleurs", "/kaggle/working/fleurs"]
    main()


def main() -> None:
    global N_PER_LANG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("generate", "asr", "score"))
    ap.add_argument("--model", nargs="+", choices=sorted(MODELS), help="generate: one or more, in turn")
    ap.add_argument("--out", default="outputs/audio/tts_bench")
    ap.add_argument("--fleurs", default="/mnt/pasindu_drive/semface_audio/fleurs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=N_PER_LANG, help="generate: sentences per language (30 = the first runs)")
    ap.add_argument("--device", default="cuda", help="asr/score: cuda or cpu (int8 Whisper) when the GPUs are full")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for --device cpu")
    args = ap.parse_args()
    N_PER_LANG = args.n
    if args.step == "generate":
        for m in args.model:
            generate(argparse.Namespace(**{**vars(args), "model": m}))
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        return
    {"asr": asr, "score": score}[args.step](args)


if __name__ == "__main__":
    if KAGGLE_MODEL and Path("/kaggle").exists() and len(sys.argv) == 1:
        kaggle_main()
    else:
        main()
