"""Streaming ASR accuracy: the relay's LocalAgreement transcriber (semface/speech/live/streaming_asr.py) replayed
offline on FLEURS sentences joined with pauses, against the same Whisper reading each whole sentence.

The live relay's English transcript of the 40-sentence test (relay_seg_sweep2) had 28 % WER where Whisper on each
whole sentence has 5 %. This replays the transcriber exactly as the relay drives it (16 kHz, 20 ms pushes, the
relay's step and pause), records every reading, and for each reference word that never got committed says why:
  never_heard   no reading contained it (Whisper skipped it, its segment was filtered, or its audio was trimmed)
  heard_dropped a reading heard it but it was never committed (dropped as already committed, or left unconfirmed)

    python -m train.audio.asr_stream_eval --n 40 --skip 12 --out outputs/audio/asr_stream [--vad off] [...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FLEURS = Path("/mnt/pasindu_drive/semface_audio/fleurs")
SR = 16_000


def norm_words(t: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", t.lower()).split()


def wer(ref: list[str], hyp: list[str]) -> tuple[float, int, int, int]:
    """(WER, substitutions, deletions, insertions) by edit distance."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, dl, ins = n, m, 0, 0, 0
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            dl, i = dl + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return float(d[n, m]) / max(1, n), s, dl, ins


def download_fleurs(lang: str, n_ids: int) -> None:
    """FLEURS test recordings of the first `n_ids` sentences from the Hub, as <FLEURS>/<lang>_test.jsonl (Kaggle)."""
    import csv
    import tarfile

    from huggingface_hub import hf_hub_download
    conf = {"en": "en_us", "es": "es_419", "fr": "fr_fr"}[lang]
    rows, seen = [], set()
    with open(hf_hub_download("google/fleurs", f"data/{conf}/test.tsv", repo_type="dataset"), encoding="utf-8", newline="") as f:
        for c in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(c) >= 7 and c[0] not in seen and len(seen) < n_ids:
                seen.add(c[0])
                rows.append({"id": int(c[0]), "file": c[1], "text": c[2].strip(), "path": str(FLEURS / lang / c[1])})
    (FLEURS / lang).mkdir(parents=True, exist_ok=True)
    want = {r["file"] for r in rows}
    with tarfile.open(hf_hub_download("google/fleurs", f"data/{conf}/audio/test.tar.gz", repo_type="dataset"), "r:gz") as tar:
        for m in tar:
            name = m.name.rsplit("/", 1)[-1]
            if m.isfile() and name in want:
                (FLEURS / lang / name).write_bytes(tar.extractfile(m).read())
    (FLEURS / f"{lang}_test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def build_input(n: int, skip: int, gap_s: float, lang: str = "en"):
    import soundfile as sf
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    seen, parts, refs, spans, ids, t = set(), [], [], [], [], 0.0
    k = 0
    for line in open(FLEURS / f"{lang}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        k += 1
        if k <= skip:
            continue
        w, sr = sf.read(r["path"], dtype="float32")
        assert sr == SR
        parts += [w, np.zeros(int(gap_s * SR), np.float32)]
        refs.append(r["text"])
        ids.append(r["id"])
        # Speech span inside the recording, by Silero VAD: many FLEURS recordings have a noise floor within 35 dB of
        # their peak, so an energy threshold counts their leading and trailing noise as speech.
        ts = get_speech_timestamps(w, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0))
        spans.append((t + ts[0]["start"] / SR, t + ts[-1]["end"] / SR) if ts else (t, t + len(w) / SR))
        t += len(w) / SR + gap_s
        if len(refs) == n:
            break
    return np.concatenate(parts), refs, spans, ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--skip", type=int, default=12, help="sentences skipped first (12: relay_seg_sweep2's input)")
    ap.add_argument("--gap", type=float, default=2.5)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--step", type=float, default=None, help="default: ServerConfig.asr_step_s")
    ap.add_argument("--pause", type=float, default=None, help="default: ServerConfig.pause_s")
    ap.add_argument("--vad", choices=("config", "on", "off"), default="config")
    ap.add_argument("--quiet-db", type=float, default=30.0, help="pause needs quiet audio (<= 0: off, the old rule)")
    ap.add_argument("--prompt-in-buffer", action="store_true", help="the old prompt (committed text still in the buffer)")
    ap.add_argument("--no-anchor", action="store_true", help="find committed words by time alone (the old rule)")
    ap.add_argument("--edge", type=float, default=0.15, help="hold back a last word this close to the buffer's end")
    ap.add_argument("--agree", type=int, default=2, help="readings in a row that must agree on a word")
    ap.add_argument("--trim-min", type=float, default=0.0, help="keep a finished sentence's audio until the buffer is this long (s)")
    ap.add_argument("--prompt-chars", type=int, default=0)
    ap.add_argument("--idle-keep", type=float, default=2.0, help="audio kept while nothing is heard (s)")
    ap.add_argument("--ns", action="store_true", help="the app's noise suppression on the input, as a caller's mic has")
    ap.add_argument("--silero", action="store_true", help="a pause needs Silero silence instead of low energy")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model", default=None, help="Whisper model (default: ServerConfig.asr_model)")
    ap.add_argument("--beam", type=int, default=None, help="default: ServerConfig.asr_beam")
    ap.add_argument("--compute", default=None, help="CTranslate2 compute type (default: ServerConfig's)")
    ap.add_argument("--noise-db", type=float, default=None, help="add white noise this far below the speech (dB); sentences are made equally loud")
    ap.add_argument("--offline", action="store_true", help="also Whisper on each whole sentence")
    ap.add_argument("--out", default="outputs/audio/asr_stream")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--fleurs", default=None, help="FLEURS folder; downloaded from the Hub if it has no <lang>_test.jsonl")
    args = ap.parse_args()
    if args.fleurs:
        global FLEURS
        FLEURS = Path(args.fleurs)
        if not (FLEURS / f"{args.lang}_test.jsonl").exists():
            download_fleurs(args.lang, args.skip + args.n)

    from semface.server.backends import WhisperBackend
    from semface.server.config import ServerConfig
    from semface.speech.live.segmenter import ClauseSegmenter
    from semface.speech.live.streaming_asr import LocalAgreementTranscriber, silero_silence
    cfg = ServerConfig()
    step = args.step if args.step is not None else cfg.asr_step_s
    pause = args.pause if args.pause is not None else cfg.pause_s
    backend = WhisperBackend(args.model or cfg.asr_model, args.device, args.compute or cfg.asr_compute_type,
                             args.beam or cfg.asr_beam)
    if args.vad != "config":
        backend.asr.config.vad_filter = args.vad == "on"
    audio, refs, spans, ids = build_input(args.n, args.skip, args.gap, args.lang)
    if args.noise_db is not None:
        # FLEURS recordings differ by 50 dB in level, so every sentence is first brought to the same loudness (the
        # gain changes in the middle of the pauses); without that, one noise level drowns the quiet half of them.
        level = 10 ** (-26 / 20)
        gain = np.ones(len(audio), np.float32)
        edges = [0, *(int((b + a2) / 2 * SR) for (_, b), (a2, _) in zip(spans, spans[1:])), len(audio)]
        for (a, b), i, j in zip(spans, edges, edges[1:]):
            gain[i:j] = level / max(1e-6, float(np.sqrt(np.mean(audio[int(a * SR):int(b * SR)] ** 2))))
        audio = np.clip(audio * gain, -1, 1)
        noise = np.random.default_rng(0).normal(0, level * 10 ** (-args.noise_db / 20), len(audio))
        audio = (audio + noise).astype(np.float32)
    if args.ns:
        from semface.app.dsp import NoiseSuppressor
        ns = NoiseSuppressor(SR)
        audio = np.concatenate([ns.process(audio[i:i + 320]) for i in range(0, len(audio), 320)])
    rec = backend.recognizer(args.lang)

    readings = []

    def logged(a, t0, prompt):
        words = rec(a, t0, prompt)
        readings.append({"t0": round(t0, 3), "t1": round(t0 + len(a) / SR, 3),
                         "words": [(w.text, round(w.start, 3), round(w.end, 3)) for w in words]})
        return words

    tr = LocalAgreementTranscriber(logged, SR, step_s=step, pause_s=pause,
                                   quiet_db=args.quiet_db if args.quiet_db > 0 else None,
                                   prompt_in_buffer=args.prompt_in_buffer, anchor_text=not args.no_anchor,
                                   edge_s=args.edge, silence=silero_silence if args.silero else None,
                                   agree=args.agree, trim_min_s=args.trim_min, prompt_chars=args.prompt_chars,
                                   idle_keep_s=args.idle_keep)
    seg = ClauseSegmenter(pause, cfg.max_unit_s, cfg.min_unit_s, cfg.hard_max_unit_s, args.lang)  # as the relay
    committed, ends, clauses, commit_lag, events, t_start = [], [], [], [], [], time.time()
    for i in range(0, len(audio), 320):
        u = tr.push(audio[i:i + 320])
        committed += [(w.text, w.start, w.end) for w in u.words]
        if u.words or u.utterance_end:
            commit_lag += [tr.stream_time - w.end for w in u.words]
            events.append((round(tr.stream_time, 3), [(w.text, w.start, w.end, w.sentence_end) for w in u.words],
                           u.utterance_end))
            clauses += seg.push(u.words, tr.stream_time, u.utterance_end)
        if u.utterance_end:
            ends.append((i + 320) / SR)
            if readings:
                readings[-1]["utterance_end"] = True
    u = tr.flush()
    committed += [(w.text, w.start, w.end) for w in u.words]
    clauses += seg.push(u.words, tr.stream_time, True) + seg.flush(tr.stream_time)
    elapsed = time.time() - t_start

    ref_words = [w for r in refs for w in norm_words(r)]
    hyp_words = [w for c in committed for w in norm_words(c[0])]
    e, s, d, ins = wer(ref_words, hyp_words)
    # Utterance ends inside a sentence's speech cut a clause there (a real 0.7 s pause also counts). The first one
    # after its speech (Silero span) gives the release lag.
    mid = sum(any(a < t < b for a, b in spans) for t in ends)
    lags = [min((t - b for t in ends if t >= b and t < b + args.gap + 1.0), default=np.nan) for _, b in spans]
    res = {"tag": args.tag, "lang": args.lang, "model": args.model or cfg.asr_model, "beam": args.beam or cfg.asr_beam,
           "noise_db": args.noise_db, "ns": args.ns, "idle_keep_s": args.idle_keep, "step": step, "pause": pause, "vad_filter": backend.asr.config.vad_filter,
           "quiet_db": tr.quiet_db, "prompt_in_buffer": tr.prompt_in_buffer,
           "sentences": len(refs), "readings": len(readings), "sim_s": round(elapsed, 1),
           "stream": {"wer": round(100 * e, 2), "sub": s, "del": d, "ins": ins, "words": len(hyp_words),
                      "ref_words": len(ref_words)},
           "utterance_ends": len(ends), "ends_in_speech": mid,
           "release_lag_s": {"p50": round(float(np.nanmedian(lags)), 2), "p90": round(float(np.nanpercentile(lags, 90)), 2),
                             "missed": int(np.isnan(lags).sum())},
           "anchor_text": tr.anchor_text, "edge_s": tr.edge_s, "silero": args.silero, "agree": args.agree,
           "trim_min_s": args.trim_min, "prompt_chars": args.prompt_chars, "clauses": len(clauses),
           "commit_lag_s": {"p50": round(float(np.median(commit_lag)), 2), "p90": round(float(np.percentile(commit_lag, 90)), 2)},
           "clause_lag_s": {"p50": round(float(np.median([c.released_at - c.src_end for c in clauses])), 2),
                            "p90": round(float(np.percentile([c.released_at - c.src_end for c in clauses], 90)), 2)}}

    # Which lost words were ever heard? Per sentence: reference vs committed words in its time span.
    heard_any = []
    for r in readings:
        heard_any += [(norm_words(w[0]), w[1]) for w in r["words"]]
    lost = {"never_heard": 0, "heard_dropped": 0}
    examples = []
    for ref, (a, b) in zip(refs, spans):
        rw = norm_words(ref)
        cw = [w for c in committed if a - 0.5 <= c[1] <= b + 0.5 for w in norm_words(c[0])]
        hw = set(w for ws, t in heard_any if a - 0.5 <= t <= b + 0.5 for w in ws)
        sm = SequenceMatcher(a=rw, b=cw, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("delete", "replace"):
                for w in rw[i1:i2]:
                    lost["heard_dropped" if w in hw else "never_heard"] += 1
                if op == "delete" and len(examples) < 25:
                    examples.append({"sentence_span": [round(a, 2), round(b, 2)], "lost": " ".join(rw[i1:i2]),
                                     "context": " ".join(rw[max(0, i1 - 4):i2 + 4])})
    res["lost_words"] = lost

    if args.offline:
        off = []
        for a, b in spans:
            clip = audio[max(0, int((a - 0.2) * SR)):int((b + 0.2) * SR)]
            off += [w for s_ in backend.transcribe(clip, args.lang) for w in norm_words(s_.text)]
        e2, s2, d2, i2 = wer(ref_words, off)
        res["offline"] = {"wer": round(100 * e2, 2), "sub": s2, "del": d2, "ins": i2, "words": len(off)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps({**res, "examples": examples}, indent=1))
    (out / f"{args.tag}_readings.json").write_text(json.dumps({"readings": readings, "committed": committed,
                                                               "spans": spans, "refs": refs, "ids": ids, "events": events,
                                                               "clauses": [(c.text, c.src_start, c.src_end, c.released_at)
                                                                           for c in clauses]}))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
