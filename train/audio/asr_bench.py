"""Which speech-recognition backbone to fine-tune: candidates on the FLEURS test sets in English, Spanish
and French (read sentences; ~650-900 clips per language), scored by WER/CER after the same normalization
on both sides (lowercase, no punctuation; numbers are not spelled out, so "100" vs "cien" counts).

Three steps, so each backend runs in the venv that has it (faster-whisper in the relay venv, NeMo in
.venv-nemo) and scoring happens once:

    python -m train.audio.asr_bench prepare                      # FLEURS test audio out of the HF cache
    python -m train.audio.asr_bench run --model whisper-turbo    # hypotheses + timing per language
    python -m train.audio.asr_bench run --model parakeet-v3
    python -m train.audio.asr_bench score                        # WER/CER table (needs jiwer)

Timing: "rtfx" is seconds of audio per second of compute over the whole set (batched), and "ms_per_clip"
is the mean time for one clip at a time (the first `--single` clips), closer to live use.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tarfile
import time
import unicodedata
from pathlib import Path, PurePosixPath

LOCALES = {"en": "en_us", "es": "es_419", "fr": "fr_fr"}
DATA = Path(os.environ.get("SEMFACE_AUDIO", "/mnt/pasindu_drive/semface_audio")) / "fleurs"
OUT = Path("outputs/audio/asr_bench")
MODELS = {
    "whisper-turbo": ("whisper", "mobiuslabsgmbh/faster-whisper-large-v3-turbo"),  # the relay's current ASR
    "whisper-large-v3": ("whisper", "Systran/faster-whisper-large-v3"),
    "parakeet-v3": ("nemo", "nvidia/parakeet-tdt-0.6b-v3"),
    "canary-1b-v2": ("nemo", "nvidia/canary-1b-v2"),
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def manifest(lang: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{lang}_test.jsonl").read_text(encoding="utf-8").splitlines()]


def prepare(args) -> None:
    from huggingface_hub import hf_hub_download
    for lang, loc in LOCALES.items():
        tsv = hf_hub_download("google/fleurs", f"data/{loc}/test.tsv", repo_type="dataset")
        rows, seen = [], set()
        with open(tsv, encoding="utf-8", newline="") as f:
            for cols in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(cols) >= 7 and cols[1] not in seen:   # FLEURS repeats a sentence per speaker: keep every clip once
                    seen.add(cols[1])
                    rows.append({"id": int(cols[0]), "file": cols[1], "text": cols[2].strip(), "seconds": int(cols[5]) / 16000})
        out_dir = DATA / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        want = {r["file"] for r in rows if not (out_dir / r["file"]).is_file()}
        if want:
            with tarfile.open(hf_hub_download("google/fleurs", f"data/{loc}/audio/test.tar.gz", repo_type="dataset"), "r:gz") as tar:
                for m in tar:
                    name = PurePosixPath(m.name).name
                    if m.isfile() and name in want:
                        (out_dir / name).write_bytes(tar.extractfile(m).read())
        rows = [dict(r, path=str(out_dir / r["file"])) for r in rows if (out_dir / r["file"]).is_file()]
        (DATA / f"{lang}_test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"{lang}: {len(rows)} clips, {sum(r['seconds'] for r in rows) / 3600:.2f} h", flush=True)


class Recognizer:
    def __init__(self, name: str):
        self.kind, self.repo = MODELS[name]
        if self.kind == "whisper":
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.repo, device="cuda", compute_type="float16")
        else:
            import nemo.collections.asr as nemo_asr
            self.model = nemo_asr.models.ASRModel.from_pretrained(self.repo).cuda().eval()

    def __call__(self, paths: list[str], lang: str, batch: int) -> list[str]:
        if self.kind == "whisper":
            out = []
            for p in paths:
                segs, _ = self.model.transcribe(p, language=lang, beam_size=5, vad_filter=False,
                                                condition_on_previous_text=False)
                out.append(" ".join(s.text.strip() for s in segs))
            return out
        kw = {"source_lang": lang, "target_lang": lang} if "canary" in self.repo else {}
        hyps = self.model.transcribe(paths, batch_size=batch, verbose=False, **kw)
        if isinstance(hyps, tuple):   # some NeMo models return (best, all)
            hyps = hyps[0]
        return [h.text if hasattr(h, "text") else str(h) for h in hyps]


def run(args) -> None:
    import torch
    rec = Recognizer(args.model)
    out_dir = OUT / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = {}
    for lang in args.langs:
        items = manifest(lang)[:args.limit or None]
        paths = [it["path"] for it in items]
        audio_s = sum(it["seconds"] for it in items)
        torch.cuda.synchronize()
        t0 = time.time()
        hyps = rec(paths, lang, args.batch)
        torch.cuda.synchronize()
        wall = time.time() - t0
        (out_dir / f"{lang}.txt").write_text("\n".join(h.replace("\n", " ").strip() for h in hyps) + "\n", encoding="utf-8")
        t1 = time.time()
        for p in paths[:args.single]:
            rec([p], lang, 1)
        torch.cuda.synchronize()
        ms = (time.time() - t1) / max(1, min(args.single, len(paths))) * 1000
        timing[lang] = {"clips": len(items), "audio_h": round(audio_s / 3600, 3), "rtfx": round(audio_s / wall, 1),
                        "ms_per_clip": round(ms, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        print(f"{args.model} {lang}: {timing[lang]}", flush=True)
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))


def score(args) -> None:
    import jiwer
    table = {}
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        timing = json.loads((d / "timing.json").read_text()) if (d / "timing.json").is_file() else {}
        for lang in LOCALES:
            f = d / f"{lang}.txt"
            if not f.is_file():
                continue
            hyps = f.read_text(encoding="utf-8").splitlines()
            refs = [it["text"] for it in manifest(lang)][:len(hyps)]
            pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps) if normalize(r)]
            r, h = [p[0] for p in pairs], [p[1] for p in pairs]
            table.setdefault(d.name, {})[lang] = {"wer": round(100 * jiwer.wer(r, h), 2), "cer": round(100 * jiwer.cer(r, h), 2),
                                                 **timing.get(lang, {})}
    for m, langs in table.items():
        print(m, "  ".join(f"{l}: WER {v['wer']} CER {v['cer']} rtfx {v.get('rtfx')} {v.get('ms_per_clip')} ms"
                           for l, v in langs.items()))
    (OUT / "summary.json").write_text(json.dumps(table, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("prepare", "run", "score"))
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--langs", nargs="+", default=list(LOCALES))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--single", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
