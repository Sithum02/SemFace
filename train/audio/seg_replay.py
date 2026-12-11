"""Where to cut live speech into clauses: the relay's segmenter replayed, with other settings, on the words the
streaming ASR really committed (`events` in asr_stream_eval's `<tag>_readings.json`). No GPU.

Short clauses are heard sooner, but the translator gets worse pieces. For every setting this prints the clause
lengths, the release lag and a simple model of the heard delay, and writes `<out>/<lang>_<setting>.json` for
`mt_clauses gen` (the translation quality of the same clauses).

    python -m train.audio.seg_replay READINGS.json --lang en --out outputs/audio/seg --set cur=3,1.2,6 long=5,1.5,8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.speech.live.segmenter import ClauseSegmenter  # noqa: E402
from semface.speech.live.units import Word  # noqa: E402

# How long the translated speech lasts, per second of source speech (relay runs of 11 Dec; es<->fr guessed).
STRETCH = {"en": 1.4, "es": 1.0, "fr": 1.15}
MT_S, FIRST_AUDIO_S, MARGIN_S, MAX_SPEEDUP = 0.15, 0.5, 0.3, 1.3


def segment(events: list, pause: float, max_u: float, min_u: float, hard: float, lang: str) -> list:
    seg, out, now = ClauseSegmenter(pause, max_u, min_u, hard, lang), [], 0.0
    for now, words, end in events:
        out += seg.push([Word(t, a, b, s) for t, a, b, s in words], now, end)
    return out + seg.flush(now)


def heard_delays(units: list, stretch: float, d: float) -> np.ndarray:
    """Start of each translated clause after its source start: the relay's scheduler, simply."""
    free, out = 0.0, []
    for u in units:
        due = u.src_start + d
        start = max(due, u.released_at + MT_S + FIRST_AUDIO_S + MARGIN_S, free + 0.15)
        speed = MAX_SPEEDUP if start > due + 0.25 else 1.0
        free = start + stretch * (u.src_end - u.src_start) / speed
        out.append((start - u.src_start, start - u.src_end))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("readings")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", default="outputs/audio/seg")
    ap.add_argument("--pause", type=float, default=0.5)
    ap.add_argument("--delay", type=float, default=4.0, help="the relay's D (s)")
    ap.add_argument("--set", nargs="+", required=True, help="NAME=max_unit,min_unit,hard_max")
    args = ap.parse_args()
    d = json.loads(Path(args.readings).read_text(encoding="utf-8"))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for spec in args.set:
        name, _, v = spec.partition("=")
        max_u, min_u, hard = (float(x) for x in v.split(","))
        units = segment(d["events"], args.pause, max_u, min_u, hard, args.lang)
        length = np.array([u.src_end - u.src_start for u in units])
        lag = np.array([u.released_at - u.src_end for u in units])
        h = heard_delays(units, STRETCH[args.lang], args.delay)
        reasons = {k: sum(u.reason == k for u in units) for k in ("sentence", "pause", "clause", "max")}
        print(f"{args.lang} {name:8s} {len(units)} clauses, {len(units) / len(d['refs']):.2f} a sentence, length p50 "
              f"{np.median(length):.2f} p90 {np.percentile(length, 90):.2f}; release p50 {np.median(lag):.2f}; heard delay "
              f"p50 {np.median(h[:, 0]):.2f} p95 {np.percentile(h[:, 0], 95):.2f}, after the clause's end p50 "
              f"{np.median(h[:, 1]):.2f}; {reasons}")
        (Path(args.out) / f"{args.lang}_{name}.json").write_text(json.dumps(
            {"clauses": [(u.text, u.src_start, u.src_end, u.released_at) for u in units],
             "spans": d["spans"], "ids": d["ids"], "refs": d["refs"]}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
