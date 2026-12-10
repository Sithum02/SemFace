"""End-to-end speech translation on FLEURS with the relay's stack: source speech in, translated speech out.

FLEURS speakers read the same FLoRes sentences in every language, so a recording in language s comes with a
human reference in language t (rows with the same id). For each of the 6 directions among en/es/fr, N ids
that both languages have:

    ASR  faster-whisper Whisper large-v3-turbo (the relay's default), beam 1 as live
    MT   NLLB (a HF id or a fine-tuned run's directory), the ASR text split into sentences, fp16, beam 4
    TTS  Qwen3-TTS-1.7B through semface/speech/fast_tts.py (CUDA graph, streamed) with the talker in fp16,
         the voice cloned from the source clip itself in x-vector mode (the relay's live default)

Steps (the server splits them over two venvs, as tts_bench does; a Kaggle job runs all three):
    generate   wavs + texts + per-stage timing             (.venv: faster-whisper, qwen-tts, transformers)
    asr        Whisper large-v3 transcripts of the outputs  (.venv)
    score      ASR-BLEU / ASR-chrF++ (normalised transcripts vs the target reference), text BLEU / chrF++ of
               the MT output, source WER, speaker similarity source vs output (ECAPA-TDNN if speechbrain is
               installed, WavLM-SV), UTMOS, timing          (.venv-audio: sacrebleu, jiwer, torchaudio)

    python -m train.audio.s2st_eval generate --out outputs/audio/s2st --tag base --n 100
    python -m train.audio.s2st_eval generate --out outputs/audio/s2st --tag oracle --oracle-asr   # MT from the transcript
    python -m train.audio.s2st_eval asr --out outputs/audio/s2st
    python -m train.audio.s2st_eval score --out outputs/audio/s2st

Latency here is per sentence, offline: ASR of the whole clip + MT + the TTS's first audio. The live relay's
clause delay (streaming ASR, the constant-delay scheduler) is measured separately in the live simulator.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LANGS = {"en": ("en_us", "English", "eng_Latn"), "es": ("es_419", "Spanish", "spa_Latn"),
         "fr": ("fr_fr", "French", "fra_Latn")}
PAIRS = [(s, t) for s in LANGS for t in LANGS if s != t]
TTS_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
KAGGLE = ""   # set in a pushed copy: the arguments of `generate`, then asr and score run too
INSTALL = ["faster-whisper", "qwen-tts==0.1.1", "transformers==4.57.3", "sacrebleu", "jiwer", "speechbrain"]


def normalize(text: str) -> str:
    """Lower case, no punctuation or symbols, single spaces (as in tts_bench)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def fleurs_rows(lang: str) -> dict[int, list[dict]]:
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/{LANGS[lang][0]}/test.tsv", repo_type="dataset")
    by_id: dict[int, list[dict]] = {}
    with open(tsv, encoding="utf-8", newline="") as f:
        for c in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(c) >= 7:
                by_id.setdefault(int(c[0]), []).append(
                    {"file": c[1], "text": c[2].strip(), "seconds": int(c[5]) / 16000, "gender": c[6]})
    for rows in by_id.values():
        rows.sort(key=lambda r: r["file"])
    return by_id


def select(s: str, t: str, n: int) -> list[dict]:
    """n sentences both languages have, spread evenly over the ids; the source clip is 2-20 s. Deterministic."""
    src, tgt = fleurs_rows(s), fleurs_rows(t)
    ids = sorted(i for i in src if i in tgt and 20 <= len(tgt[i][0]["text"]) <= 300
                 and any(2 <= r["seconds"] <= 20 for r in src[i]))
    step = max(1, len(ids) // max(n, 1))
    items = []
    for k, i in enumerate(ids[::step][:n]):
        r = next(r for r in src[i] if 2 <= r["seconds"] <= 20)
        items.append({"k": k, "id": i, "src_file": r["file"], "src_text": r["text"], "src_seconds": round(r["seconds"], 2),
                      "gender": r["gender"], "ref": tgt[i][0]["text"]})
    return items


def extract(lang: str, files: set[str], out_dir: Path) -> None:
    from huggingface_hub import hf_hub_download
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {f for f in files if not (out_dir / f).is_file()}
    if not want:
        return
    tgz = hf_hub_download("google/fleurs", f"data/{LANGS[lang][0]}/audio/test.tar.gz", repo_type="dataset")
    with tarfile.open(tgz, "r:gz") as tar:
        for m in tar:
            name = PurePosixPath(m.name).name
            if m.isfile() and name in want:
                (out_dir / name).write_bytes(tar.extractfile(m).read())


class Stack:
    """The three models, loaded once. Timings are wall clock with a CUDA sync around each stage."""

    def __init__(self, args):
        import torch
        from faster_whisper import WhisperModel
        from qwen_tts import Qwen3TTSModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from semface.speech.fast_tts import FastQwenTTS, use_float16_talker
        self.torch, self.args = torch, args
        self.asr = None if args.oracle_asr else WhisperModel(args.asr_model, device="cuda", compute_type="float16")
        self.tok = AutoTokenizer.from_pretrained(args.mt)
        self.mt = AutoModelForSeq2SeqLM.from_pretrained(args.mt, dtype=torch.float16).to("cuda").eval()
        turing = torch.cuda.get_device_capability()[0] < 8
        self.tts = Qwen3TTSModel.from_pretrained(args.tts, device_map="cuda:0",
                                                 dtype=torch.float32 if turing else torch.bfloat16)
        if turing and not args.tts_fp32:
            use_float16_talker(self.tts)     # fp16 talker, fp32 code predictor (the 9 Dec fix)
        self.fast = FastQwenTTS(self.tts)

    def sync(self):
        self.torch.cuda.synchronize()

    def transcribe(self, wav, lang: str) -> str:
        segs, _ = self.asr.transcribe(wav, language=lang, beam_size=self.args.asr_beam, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()

    def translate(self, text: str, s: str, t: str) -> str:
        from semface.speech.segments import split_sentences
        sents = split_sentences(text) or [text]
        self.tok.src_lang = LANGS[s][2]
        bos = self.tok.convert_tokens_to_ids(LANGS[t][2])
        x = self.tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with self.torch.inference_mode():
            y = self.mt.generate(**x, forced_bos_token_id=bos, num_beams=self.args.mt_beam, max_new_tokens=256)
        return " ".join(o.strip() for o in self.tok.batch_decode(y, skip_special_tokens=True))

    def voice(self, wav, sr):
        return self.tts.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=None, x_vector_only_mode=True)

    def speak(self, text: str, t: str, voice):
        import numpy as np
        t0, first, pieces = time.time(), None, []
        for piece in self.fast.stream(text, LANGS[t][1], voice):
            if first is None:
                self.sync()
                first = time.time() - t0
            pieces.append(piece)
        return (np.concatenate(pieces) if pieces else np.zeros(0, np.float32)), first


def generate(args) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    out = Path(args.out) / args.tag
    fleurs = Path(args.fleurs)
    torch.cuda.reset_peak_memory_stats()
    st = Stack(args)
    warm = True
    summary = {"asr": None if args.oracle_asr else args.asr_model, "asr_beam": args.asr_beam, "mt": args.mt,
               "mt_beam": args.mt_beam, "tts": args.tts, "tts_fp16_talker": not args.tts_fp32, "voice": "x-vector, source clip"}
    for s, t in PAIRS:
        d = out / f"{s}-{t}"
        if (d / "items.json").is_file():
            print(f"{s}-{t}: done before", flush=True)
            continue
        items = select(s, t, args.n)
        extract(s, {it["src_file"] for it in items}, fleurs / s)
        d.mkdir(parents=True, exist_ok=True)
        for it in items:
            wav, sr = sf.read(str(fleurs / s / it["src_file"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(1)
            voice = st.voice(wav, sr)                       # per speaker, before the timer (the relay keeps it)
            st.sync()
            t0 = time.time()
            hyp = it["src_text"] if args.oracle_asr else st.transcribe(wav if sr == 16000 else str(fleurs / s / it["src_file"]), s)
            st.sync()
            t1 = time.time()
            mt = st.translate(hyp, s, t)
            st.sync()
            t2 = time.time()
            out_wav, first = st.speak(mt, t, voice)
            st.sync()
            t3 = time.time()
            if warm:          # the very first item captures CUDA graphs: do it again, untimed the first time
                warm = False
                st.sync()
                t0 = time.time(); hyp = it["src_text"] if args.oracle_asr else st.transcribe(wav if sr == 16000 else str(fleurs / s / it["src_file"]), s)
                st.sync(); t1 = time.time(); mt = st.translate(hyp, s, t)
                st.sync(); t2 = time.time(); out_wav, first = st.speak(mt, t, voice)
                st.sync(); t3 = time.time()
            sf.write(d / f"{it['k']:03d}.wav", out_wav, st.fast.sample_rate)
            out_s = len(out_wav) / st.fast.sample_rate
            it.update(asr=hyp, mt=mt, asr_s=round(t1 - t0, 3), mt_s=round(t2 - t1, 3), tts_first_s=round(first or 0, 3),
                      tts_s=round(t3 - t2, 3), out_seconds=round(out_s, 2),
                      latency_s=round((t1 - t0) + (t2 - t1) + (first or 0), 3))
        (d / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        lat = sorted(it["latency_s"] for it in items)
        print(f"{s}-{t}: {len(items)} items, latency p50 {lat[len(lat) // 2]:.2f} s, "
              f"TTS RTF {sum(i['tts_s'] for i in items) / max(1e-6, sum(i['out_seconds'] for i in items)):.3f}", flush=True)
    summary.update(gpu=torch.cuda.get_device_name(0), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    (out / "config.json").write_text(json.dumps(summary, indent=1))
    _ = np


def wav16(path) -> "np.ndarray":
    """Mono float32 at 16 kHz (Whisper's rate) from a wav file, with whatever resampler is installed."""
    import numpy as np
    import soundfile as sf
    w, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr == 16000:
        return w
    try:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        return resample_poly(w, 16000 // g, sr // g).astype(np.float32)
    except ImportError:
        import torch
        import torchaudio
        return torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy()


def asr(args) -> None:
    """Whisper large-v3 transcripts of the translated speech (as tts_bench asr)."""
    from faster_whisper import WhisperModel
    cpu = args.device == "cpu"
    w = WhisperModel("Systran/faster-whisper-large-v3", device=args.device, compute_type="int8" if cpu else "float16",
                     cpu_threads=args.threads if cpu else 0)
    for d in sorted(Path(args.out).glob("*/*-*")):
        if not (d / "items.json").is_file() or (d / "asr_out.json").is_file():
            continue
        t = d.name.split("-")[1]
        items = json.loads((d / "items.json").read_text(encoding="utf-8"))
        res = []
        for it in items:
            # an array, not a path: faster-whisper's own decoder needs a PyAV version Kaggle lacks
            # ("open() got an unexpected keyword argument 'metadata_errors'", 10 Dec)
            segs, _ = w.transcribe(wav16(d / f"{it['k']:03d}.wav"), language=t, beam_size=5, vad_filter=False)
            res.append(" ".join(s.text.strip() for s in segs).strip())
        (d / "asr_out.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{d.parent.name}/{d.name}: transcribed", flush=True)


def score(args) -> None:
    import jiwer
    import sacrebleu
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, WavLMForXVector
    dev = args.device
    if dev == "cpu":
        torch.set_num_threads(args.threads)
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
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
    def wavlm(w):
        x = fe(w.numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
        return torch.nn.functional.normalize(sv(**x).embeddings, dim=-1)[0]

    @torch.no_grad()
    def ecapa_emb(w):
        return torch.nn.functional.normalize(ecapa.encode_batch(w[None].to(dev)).flatten(), dim=0)

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None

    table = {}
    for d in sorted(Path(args.out).glob("*/*-*")):
        if not (d / "asr_out.json").is_file():
            continue
        s, t = d.name.split("-")
        items = json.loads((d / "items.json").read_text(encoding="utf-8"))
        outs = json.loads((d / "asr_out.json").read_text(encoding="utf-8"))
        refs = [it["ref"] for it in items]
        r = {"n": len(items)}
        r["asr_bleu"] = round(sacrebleu.corpus_bleu([normalize(o) for o in outs], [[normalize(x) for x in refs]]).score, 2)
        r["asr_chrf"] = round(sacrebleu.corpus_chrf([normalize(o) for o in outs], [[normalize(x) for x in refs]],
                                                    word_order=2).score, 2)
        r["mt_bleu"] = round(sacrebleu.corpus_bleu([it["mt"] for it in items], [refs]).score, 2)
        r["mt_chrf"] = round(sacrebleu.corpus_chrf([it["mt"] for it in items], [refs], word_order=2).score, 2)
        r["src_wer"] = round(100 * jiwer.wer([normalize(it["src_text"]) for it in items],
                                             [normalize(it["asr"]) or "-" for it in items]), 2)
        r["roundtrip_wer"] = round(100 * jiwer.wer([normalize(it["mt"]) or "-" for it in items],
                                                   [normalize(o) or "-" for o in outs]), 2)
        sims, esims, moses = [], [], []
        for it in items:
            g = load16(d / f"{it['k']:03d}.wav")
            src = load16(Path(args.fleurs) / s / it["src_file"])
            sims.append(float(wavlm(g) @ wavlm(src)))
            if ecapa is not None:
                esims.append(float(ecapa_emb(g) @ ecapa_emb(src)))
            with torch.no_grad():
                moses.append(float(mos(g[None].to(dev), 16000)))
        r["wavlm_sim"] = round(sum(sims) / len(sims), 4)
        if esims:
            r["ecapa_sim"] = round(sum(esims) / len(esims), 4)
        r["utmos"] = round(sum(moses) / len(moses), 3)
        for k in ("asr_s", "mt_s", "tts_first_s", "latency_s"):
            v = [it[k] for it in items]
            r[k] = {"mean": round(sum(v) / len(v), 3), "p50": pct(v, 0.5), "p95": pct(v, 0.95)}
        r["tts_rtf"] = round(sum(it["tts_s"] for it in items) / max(1e-6, sum(it["out_seconds"] for it in items)), 3)
        table.setdefault(d.parent.name, {})[d.name] = r
        print(d.parent.name, d.name, json.dumps(r), flush=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(table, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("generate", "asr", "score"))
    ap.add_argument("--out", default="outputs/audio/s2st")
    ap.add_argument("--tag", default="base", help="generate: a name for this stack (a subfolder of --out)")
    ap.add_argument("--fleurs", default="/mnt/pasindu_drive/semface_audio/fleurs")
    ap.add_argument("--n", type=int, default=100, help="sentences per direction")
    ap.add_argument("--asr-model", default="large-v3-turbo")
    ap.add_argument("--asr-beam", type=int, default=1)
    ap.add_argument("--oracle-asr", action="store_true", help="translate the FLEURS transcript instead of the ASR output")
    ap.add_argument("--mt", default="facebook/nllb-200-distilled-1.3B", help="HF id or a fine-tuned model directory")
    ap.add_argument("--mt-beam", type=int, default=4)
    ap.add_argument("--tts", default=TTS_REPO)
    ap.add_argument("--tts-fp32", action="store_true", help="keep the whole TTS in fp32 (the slow baseline)")
    ap.add_argument("--device", default="cuda", help="asr/score: cuda or cpu")
    ap.add_argument("--threads", type=int, default=8)
    return ap


def kaggle_main() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *INSTALL], check=False)
    base = ["--out", "/kaggle/working/s2st", "--fleurs", "/kaggle/working/fleurs"]
    for step in ("generate", "asr", "score"):
        argv = [step, *base, *(KAGGLE.split() if step == "generate" else [])]
        print("=== s2st_eval", " ".join(argv), flush=True)
        run(build_parser().parse_args(argv))


def run(args) -> None:
    {"generate": generate, "asr": asr, "score": score}[args.step](args)


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    if KAGGLE and len(sys.argv) == 1:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        kaggle_main()
    else:
        main()
