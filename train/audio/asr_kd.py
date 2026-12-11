"""Whisper large-v3-turbo (the relay's ASR) distilled from Whisper large-v3 on MLS audiobooks (es, fr, en).

MLS transcripts are lowercase, without punctuation and sometimes wrong (OCR-like: "seioras"), while the relay needs cased,
punctuated text (the MT splits sentences on it). So, as Distil-Whisper does, Whisper large-v3 transcribes MLS greedily, with
timestamp tokens, and a hypothesis is kept for training only when its WER against the MLS transcript is low after both are
normalised (case, accents and punctuation stripped). The labels keep the teacher's token ids, timestamps included, so the
student can be trained to keep predicting timestamps, which faster-whisper's segments and the relay's streaming ASR use.

    # 1. labels. Kaggle (T4, all visible GPUs), one job per language; MLS shards come from the Hugging Face Hub
    python -m train.audio.asr_kd label --lang spanish --shards 0 1 2 3 --out /kaggle/working/asr_kd --hours 9
    # 2. train turbo's decoder on the kept labels (encoder frozen), validating on FLEURS dev
    python -m train.audio.asr_kd train --labels /tmp/data/labels/*.jsonl.gz --out /kaggle/working/asr_kd_train
    # 3. FLEURS test WER of the student against turbo off the shelf (greedy, with and without timestamps)
    python -m train.audio.asr_kd test --out /kaggle/working/asr_kd_train

Labels: <out>/<lang>.jsonl.gz, one line per clip: lang, shard, row, id (speaker_chapter_segment, so consecutive segments
can serve as prompts), dur, ref (MLS), hyp (teacher, plain text), ids (teacher token ids after the prefix, with
timestamp tokens), wer (normalised, against ref); and <out>/<lang>.stats.json.

Training keeps what the relay relies on (semface/speech/asr.py: transcribe_words): faster-whisper decodes with timestamp
tokens (word times come from cross-attention), and the streaming ASR passes the recently committed text as a prompt. So
75 % of the targets keep the teacher's timestamp tokens (the rest use <|notimestamps|>), 30 % carry the previous segment
of the same speaker and chapter as a <|startofprev|> prompt, the loss covers only the transcript and <|endoftext|>, and
the learning rate is small. Only the decoder changes, so only the decoder is saved (decoder.safetensors, ~0.35 GB fp16);
`assemble` puts it back into turbo for CTranslate2 conversion.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
import random
import tarfile
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path, PurePosixPath

import numpy as np

SOURCES = {  # lang name -> (Hub dataset, shard file pattern, number of train shards, Whisper language code)
    "spanish": ("facebook/multilingual_librispeech", "spanish/train-{i:05d}-of-00030.parquet", 30, "es"),
    "french": ("facebook/multilingual_librispeech", "french/train-{i:05d}-of-00034.parquet", 34, "fr"),
    "english": ("parler-tts/mls_eng", "data/train-{i:05d}-of-01416.parquet", 1416, "en"),
}


LOCALES = {"en": "en_us", "es": "es_419", "fr": "fr_fr"}
STUDENT = "openai/whisper-large-v3-turbo"


def norm(text: str) -> list[str]:
    """Lowercase, no accents, no punctuation: MLS transcripts drop accents now and then, so both sides lose them."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s]|_", " ", t)
    return t.split()


def wer(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def shard_path(lang: str, i: int) -> str:
    from huggingface_hub import hf_hub_download
    repo, pattern, _, _ = SOURCES[lang]
    return hf_hub_download(repo, pattern.format(i=i), repo_type="dataset")


def label(args) -> None:
    """Download the shards, then one label_part process per visible GPU, then merge."""
    import torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in args.shards:
        t0 = time.time()
        paths.append(shard_path(args.lang, i))
        print(f"shard {i}: {Path(paths[-1]).stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)
    n = max(1, torch.cuda.device_count())
    print(f"{n} GPU(s): {[torch.cuda.get_device_name(g) for g in range(n)]}", flush=True)
    procs = []
    for g in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        cmd = [sys.executable, os.path.abspath(__file__), "label_part", "--lang", args.lang, "--out", args.out,
               "--part", str(g), "--parts", str(n), "--batch", str(args.batch), "--teacher", args.teacher,
               "--hours", str(args.hours), "--paths", *paths]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    print("parts exit", codes, flush=True)
    merge(out, args.lang, n, args.max_wer)


def merge(out: Path, lang: str, parts: int, max_wer: float) -> None:
    rows = []
    for g in range(parts):
        f = out / f"{lang}.part{g}.jsonl"
        if f.exists():
            rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: (r["shard"], r["row"]))
    with gzip.open(out / f"{lang}.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = [r for r in rows if r["wer"] <= max_wer and r["hyp"]]
    stats = {"lang": lang, "clips": len(rows), "hours": round(sum(r["dur"] for r in rows) / 3600, 2),
             f"kept_wer_le_{max_wer}": len(kept), "kept_hours": round(sum(r["dur"] for r in kept) / 3600, 2),
             "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 4) if rows else None,
             "median_wer": round(float(np.median([r["wer"] for r in rows])), 4) if rows else None}
    (out / f"{lang}.stats.json").write_text(json.dumps(stats, indent=2))
    for g in range(parts):
        (out / f"{lang}.part{g}.jsonl").unlink(missing_ok=True)
    print(json.dumps(stats), flush=True)


def label_part(args) -> None:
    """Every `parts`-th clip of each shard, starting at `part`, on the one GPU this process sees."""
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    lang_code = SOURCES[args.lang][3]
    proc = WhisperProcessor.from_pretrained(args.teacher)
    model = WhisperForConditionalGeneration.from_pretrained(args.teacher, torch_dtype=torch.float16,
                                                            attn_implementation="sdpa").to("cuda").eval()
    tok = proc.tokenizer
    prefix = {i for i, name in enumerate(tok.convert_ids_to_tokens(range(len(tok))))
              if name and re.fullmatch(r"<\|(startoftranscript|transcribe|translate|notimestamps|startofprev|[a-z]{2,3}|haw|yue)\|>",
                                       name)}
    deadline = time.time() + args.hours * 3600
    out = Path(args.out) / f"{args.lang}.part{args.part}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    audio_s = 0.0
    t_start = time.time()
    with open(out, "a", encoding="utf-8") as fh:
        for path in args.paths:
            shard = int(re.search(r"-(\d+)-of-", path).group(1))
            table = pq.read_table(path)
            names = set(table.column_names)
            transcripts = table.column("transcript").to_pylist()
            durs = table.column("audio_duration").to_pylist()
            ids = (table.column("id").to_pylist() if "id" in names else
                   [f"{s}_{b}_{i}" for i, (s, b) in enumerate(zip(table.column("speaker_id").to_pylist(),
                                                                  table.column("book_id").to_pylist()))])
            audio = table.column("audio")
            rows = sorted(range(args.part, table.num_rows, args.parts), key=lambda r: durs[r])   # similar lengths batch well
            for b in range(0, len(rows), args.batch):
                if time.time() > deadline:
                    print(f"part {args.part}: time budget reached", flush=True)
                    return
                batch = [r for r in rows[b:b + args.batch] if durs[r] <= 30.0]
                if not batch:
                    continue
                wavs = []
                for r in batch:
                    w, sr = sf.read(io.BytesIO(audio[r].as_py()["bytes"]), dtype="float32")
                    if w.ndim > 1:
                        w = w.mean(1)
                    if sr != 16000:
                        from scipy.signal import resample_poly
                        from math import gcd
                        g = gcd(sr, 16000)
                        w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
                    wavs.append(w)
                feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt").input_features
                with torch.inference_mode():
                    seq = model.generate(feats.to("cuda", torch.float16), language=lang_code, task="transcribe",
                                         return_timestamps=True, num_beams=1, do_sample=False, max_new_tokens=220)
                seq = seq.sequences if hasattr(seq, "sequences") else seq
                for r, s in zip(batch, seq.tolist()):
                    s = [t for t in s if t != tok.pad_token_id]
                    # Depending on the transformers version the prefix (<|startoftranscript|><|lang|><|transcribe|>)
                    # is returned or not: drop whatever of it is there, keep the timestamp tokens.
                    k = 0
                    while k < len(s) and s[k] in prefix:
                        k += 1
                    body = s[k:]
                    hyp = tok.decode(body, skip_special_tokens=True).strip()
                    fh.write(json.dumps({"lang": lang_code, "shard": shard, "row": r, "id": ids[r],
                                         "dur": round(durs[r], 2), "ref": transcripts[r], "hyp": hyp, "ids": body,
                                         "wer": round(wer(norm(transcripts[r]), norm(hyp)), 4)}, ensure_ascii=False) + "\n")
                fh.flush()
                done += len(batch)
                audio_s += sum(durs[r] for r in batch)
                if (b // args.batch) % 50 == 0:
                    el = time.time() - t_start
                    print(f"part {args.part} shard {shard}: {done} clips, {audio_s / 3600:.2f} h audio, "
                          f"{audio_s / max(el, 1e-6):.0f}x real time", flush=True)
            del table, audio


# ── FLEURS (validation and test) ───────────────────────────────────────────────

def fleurs_normalize(text: str) -> str:
    """As train/audio/asr_bench.py (the 7.1 table): NFKC, lowercase, punctuation and symbols to spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def fleurs(split: str, lang: str, n: int | None = None) -> list[tuple[np.ndarray, str]]:
    """FLEURS clips, one per sentence (as asr_bench), with their raw (cased, punctuated) transcription."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    loc = LOCALES[lang]
    rows, seen = [], set()
    with open(hf_hub_download("google/fleurs", f"data/{loc}/{split}.tsv", repo_type="dataset"), encoding="utf-8",
              newline="") as f:
        for cols in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(cols) >= 7 and cols[1] not in seen:
                seen.add(cols[1])
                rows.append((cols[1], cols[2].strip()))
    rows = rows[:n] if n else rows
    want, audio = {f for f, _ in rows}, {}
    with tarfile.open(hf_hub_download("google/fleurs", f"data/{loc}/audio/{split}.tar.gz", repo_type="dataset"),
                      "r:gz") as tar:
        for m in tar:
            name = PurePosixPath(m.name).name
            if m.isfile() and name in want:
                w, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                assert sr == 16000, sr
                audio[name] = w if w.ndim == 1 else w.mean(1)
    return [(audio[f], text) for f, text in rows if f in audio]


def transcribe(model, proc, wavs: list[np.ndarray], lang: str, timestamps: bool, batch: int = 16) -> list[str]:
    import torch
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    out: list[str] = [""] * len(wavs)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        feats = proc.feature_extractor([wavs[i] for i in idx], sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            seq = model.generate(feats.to(model.device, torch.float16), language=lang, task="transcribe",
                                 return_timestamps=timestamps, num_beams=1, do_sample=False, max_new_tokens=220)
        seq = seq.sequences if hasattr(seq, "sequences") else seq
        for i, text in zip(idx, proc.batch_decode(seq, skip_special_tokens=True)):
            out[i] = text.strip()
    return out


def fleurs_wer(model, proc, sets: dict, timestamps: bool = False) -> dict:
    import jiwer
    res = {}
    for lang, clips in sets.items():
        hyps = transcribe(model, proc, [w for w, _ in clips], lang, timestamps)
        pairs = [(fleurs_normalize(r), fleurs_normalize(h)) for (_, r), h in zip(clips, hyps) if fleurs_normalize(r)]
        res[lang] = round(100 * jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]), 2)
    res["mean"] = round(float(np.mean([res[lang] for lang in sets])), 2)
    return res


# ── training ──────────────────────────────────────────────────────────────────

class KDData:
    """Kept clips: their MLS audio (Opus bytes in one buffer, so data-loader workers share it) and token targets."""

    def __init__(self, label_files: list[str], max_wer: float, seed: int = 0):
        import pyarrow.parquet as pq
        rows = []
        for f in label_files:  # .jsonl.gz as written, or .jsonl (a Kaggle dataset unpacks uploaded .gz files)
            with (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8") as fh:
                rows += [r for r in map(json.loads, fh) if r["wer"] <= max_wer and r["hyp"] and r["ids"]]
        code2name = {v[3]: k for k, v in SOURCES.items()}
        groups: dict = {}
        for r in rows:
            groups.setdefault((r["lang"], r["shard"]), []).append(r)
        buf, self.rows = bytearray(), []
        for (lang, shard), rs in sorted(groups.items()):
            col = pq.read_table(shard_path(code2name[lang], shard), columns=["audio"]).column("audio")
            for r in rs:
                b = col[r["row"]].as_py()["bytes"]
                r["off"], r["len"] = len(buf), len(b)
                buf += b
                self.rows.append(r)
            del col
            print(f"audio of {lang} shard {shard}: {len(rs)} clips, buffer {len(buf) / 1e9:.2f} GB", flush=True)
        self.buf = np.frombuffer(buf, np.uint8)
        # the previous segment of the same speaker and chapter (MLS ids are speaker_chapter_segment), for prompts
        by_group: dict = {}
        for i, r in enumerate(self.rows):
            by_group.setdefault((r["lang"], r["id"].rsplit("_", 1)[0]), []).append(i)
        self.prev = [-1] * len(self.rows)
        for idx in by_group.values():
            idx.sort(key=lambda i: self.rows[i]["id"])
            for a, b in zip(idx, idx[1:]):
                self.prev[b] = a
        self.hours = sum(r["dur"] for r in self.rows) / 3600
        print(f"{len(self.rows)} clips, {self.hours:.1f} h, {sum(p >= 0 for p in self.prev)} with a previous segment",
              flush=True)

    def audio(self, i: int) -> np.ndarray:
        import soundfile as sf
        r = self.rows[i]
        w, sr = sf.read(io.BytesIO(self.buf[r["off"]:r["off"] + r["len"]].tobytes()), dtype="float32")
        return w if w.ndim == 1 else w.mean(1)


def build_target(tok, row: dict, prev_row: dict | None, timestamps: bool, max_len: int = 448) -> tuple[list, list]:
    """Decoder input and labels (next tokens; -100 where nothing is learnt): [prompt] prefix body <|endoftext|>."""
    ts_begin = tok.convert_tokens_to_ids("<|0.00|>")
    ids = list(row["ids"]) if timestamps else [t for t in row["ids"] if t < ts_begin]
    prefix = [tok.convert_tokens_to_ids(x) for x in
              ("<|startoftranscript|>", f"<|{row['lang']}|>", "<|transcribe|>")]
    if not timestamps:
        prefix.append(tok.convert_tokens_to_ids("<|notimestamps|>"))
    body = (ids + [tok.convert_tokens_to_ids("<|endoftext|>")])[:max_len - len(prefix)]
    prompt = []
    room = min(223, max_len - len(prefix) - len(body) - 1)
    if prev_row is not None and room > 0:   # as faster-whisper builds initial_prompt: <|startofprev|> + " " + text
        p = tok.encode(" " + prev_row["hyp"].strip(), add_special_tokens=False)
        prompt = [tok.convert_tokens_to_ids("<|startofprev|>")] + p[-room:]
    seq = prompt + prefix + body
    n_free = len(seq) - len(body)          # leading tokens that are given, not learnt (prompt and prefix)
    labels = [-100] * (n_free - 1) + seq[n_free:]
    return seq[:-1], labels


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    files = sorted({f for pat in args.labels for f in (map(str, Path("/").glob(pat.lstrip("/"))) if "*" in pat else [pat])})
    print("labels:", files, flush=True)
    data = KDData(files, args.max_wer, args.seed)
    proc = WhisperProcessor.from_pretrained(args.student)
    tok = proc.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(args.student, torch_dtype=torch.float32,
                                                            attn_implementation="sdpa").to("cuda")
    model.model.encoder.half().requires_grad_(False).eval()
    params = [p for p in model.model.decoder.parameters() if p.requires_grad]
    print(f"trainable (decoder) {sum(p.numel() for p in params) / 1e6:.1f} M params", flush=True)

    dev = {lang: fleurs("dev", lang, args.dev_n) for lang in LOCALES}
    def validate(step: int) -> dict:
        # autocast, not .half(): a round trip through fp16 would truncate the fp32 weights being trained
        with torch.autocast("cuda", dtype=torch.float16):
            w = fleurs_wer(model, proc, dev, timestamps=False)
            wt = fleurs_wer(model, proc, dev, timestamps=True)
        r = {"step": step, "dev_wer": w, "dev_wer_ts": wt}
        print(json.dumps(r), flush=True)
        return r

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(data.rows)

        def __getitem__(self, i):
            rng = random.Random(args.seed * 1_000_003 + i * 7919 + DS.epoch)
            ts = rng.random() < args.p_timestamps
            prev = data.rows[data.prev[i]] if data.prev[i] >= 0 and rng.random() < args.p_prompt else None
            feats = proc.feature_extractor(data.audio(i), sampling_rate=16000, return_tensors="np").input_features[0]
            dec_in, labels = build_target(tok, data.rows[i], prev, ts)
            return feats, dec_in, labels
    DS.epoch = 0

    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    def collate(items):
        n = max(len(d) for _, d, _ in items)
        feats = torch.from_numpy(np.stack([f for f, _, _ in items]))
        dec = torch.tensor([d + [pad] * (n - len(d)) for _, d, _ in items])
        lab = torch.tensor([l + [-100] * (n - len(l)) for _, _, l in items])
        return feats, dec, lab

    steps_per_epoch = len(data.rows) // args.batch
    total = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / max(total, 1)))
    scaler = torch.amp.GradScaler("cuda")
    history = [validate(0)]
    best = history[0]["dev_wer"]["mean"] + history[0]["dev_wer_ts"]["mean"]
    save_decoder(model, out / "best")
    step, t0, run_loss = 0, time.time(), []
    deadline = time.time() + args.hours * 3600
    model.model.decoder.train()
    for epoch in range(math.ceil(args.epochs)):
        DS.epoch = epoch
        loader = torch.utils.data.DataLoader(DS(), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                             collate_fn=collate, drop_last=True, persistent_workers=False)
        for feats, dec, lab in loader:
            if step >= total or time.time() > deadline:
                break
            feats, dec, lab = feats.to("cuda", torch.float16), dec.to("cuda"), lab.to("cuda")
            with torch.no_grad():
                enc = model.model.encoder(feats).last_hidden_state
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(encoder_outputs=(enc,), decoder_input_ids=dec).logits
            loss = F.cross_entropy(logits.float().flatten(0, 1), lab.flatten(), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss.append(loss.item())
            if step % 50 == 0:
                print(f"step {step}/{total} loss {np.mean(run_loss):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{(time.time() - t0) / step:.2f} s/step", flush=True)
                run_loss = []
            if step % args.eval_every == 0 or step == total:
                r = validate(step)
                history.append(r)
                score = r["dev_wer"]["mean"] + r["dev_wer_ts"]["mean"]
                if score < best:
                    best = score
                    save_decoder(model, out / "best")
                    print(f"new best {score:.2f} at step {step}", flush=True)
        if step >= total or time.time() > deadline:
            break
    if history[-1]["step"] != step:
        history.append(validate(step))
    save_decoder(model, out / "last")
    (out / "train.json").write_text(json.dumps({"args": vars(args), "clips": len(data.rows), "hours": data.hours,
                                                "steps": step, "history": history}, indent=2))


def save_decoder(model, folder: Path) -> None:
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().half().cpu().contiguous() for k, v in model.model.decoder.state_dict().items()}
    save_file(sd, str(folder / "decoder.safetensors"))


def load_student(student: str, decoder: Path | None, device: str = "cuda"):
    import torch
    from safetensors.torch import load_file
    from transformers import WhisperForConditionalGeneration
    model = WhisperForConditionalGeneration.from_pretrained(student, torch_dtype=torch.float16,
                                                            attn_implementation="sdpa")
    if decoder is not None:
        model.model.decoder.load_state_dict(load_file(str(decoder)), strict=True)
    return model.to(device).eval()


def test(args) -> None:
    """FLEURS test (every sentence once, as asr_bench): turbo off the shelf vs the student, greedy, ± timestamps."""
    from transformers import WhisperProcessor
    out = Path(args.out)
    proc = WhisperProcessor.from_pretrained(args.student)
    sets = {lang: fleurs("test", lang, args.test_n) for lang in LOCALES}
    print({lang: len(v) for lang, v in sets.items()}, flush=True)
    res = {}
    for name, dec in (("turbo", None), ("student_best", out / "best" / "decoder.safetensors"),
                      ("student_last", out / "last" / "decoder.safetensors")):
        if dec is not None and not dec.exists():
            continue
        model = load_student(args.student, dec)
        res[name] = {"wer": fleurs_wer(model, proc, sets), "wer_ts": fleurs_wer(model, proc, sets, timestamps=True)}
        print(name, json.dumps(res[name]), flush=True)
        del model
    (out / "test.json").write_text(json.dumps(res, indent=2))


def assemble(args) -> None:
    """turbo + the trained decoder as a full HF folder (fp16), ready for ct2-transformers-converter."""
    from transformers import WhisperProcessor
    model = load_student(args.student, Path(args.decoder), device="cpu")
    model.save_pretrained(args.out)
    WhisperProcessor.from_pretrained(args.student).save_pretrained(args.out)
    # faster-whisper reads the mel settings (128 bins for v3) from preprocessor_config.json, which newer
    # transformers versions no longer write: copy the student's own
    import shutil
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download(args.student, "preprocessor_config.json"), Path(args.out) / "preprocessor_config.json")
    print("saved", args.out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("label", "label_part", "merge", "train", "test", "assemble"))
    ap.add_argument("--lang", choices=sorted(SOURCES))
    ap.add_argument("--shards", type=int, nargs="*", default=[0])
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default="outputs/audio/asr_kd")
    ap.add_argument("--teacher", default="openai/whisper-large-v3")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--hours", type=float, default=9.0, help="stop labelling after this long (Kaggle: 12 h sessions)")
    ap.add_argument("--max-wer", type=float, default=0.1, help="labels: kept-clip statistics; train: the filter")
    # train / test / assemble
    ap.add_argument("--labels", nargs="*", default=[], help="label files (globs allowed)")
    ap.add_argument("--student", default=STUDENT)
    ap.add_argument("--decoder", help="assemble: a trained decoder.safetensors")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--p-timestamps", type=float, default=0.75)
    ap.add_argument("--p-prompt", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--dev-n", type=int, default=150, help="FLEURS dev sentences per language for validation")
    ap.add_argument("--test-n", type=int, default=None, help="FLEURS test sentences per language (default all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.step in ("label", "label_part", "merge") and not args.lang:
        ap.error("--lang is needed for " + args.step)
    if args.step == "merge":
        merge(Path(args.out), args.lang, args.parts, args.max_wer)
    else:
        {"label": label, "label_part": label_part, "train": train, "test": test, "assemble": assemble}[args.step](args)


if __name__ == "__main__":
    main()
