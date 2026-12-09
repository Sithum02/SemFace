"""Teacher translations for sequence-level knowledge distillation (Kim & Rush, 2016).

A large model (NLLB-3.3B by default, the best on FLORES in mt_bench) translates the source side of the
training pairs; a small model that must run live (Opus-MT, NLLB-600M) is then fine-tuned on these
outputs as well as on the human references. The teacher's translations are more consistent than
subtitle references (which are often loose or partial), and imitating one strong model is easier for a
small model than matching the spread of human translations.

Only training lines are used: the first `--skip` lines of each pair file (the 2000 test + 500 dev pairs
of mt_finetune) are never read. Directions are worked on in turns of `--chunk` sentences, appended to
<out>/kd_<s>-<t>.tsv (source \t teacher \t reference) as they finish, and the run stops itself after
`--hours`, so a time limit (Kaggle: 12 h) never loses finished work; a rerun continues where it stopped.

    python -m train.audio.mt_distill --data /mnt/pasindu_drive/semface_audio/mt/filtered \
        --out outputs/audio/mt_kd --directions en-es es-en --n 200000 --hours 8.5
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from train.audio.mt_bench import MODELS, Backbone


def sources(data: Path, s: str, t: str, skip: int, n: int) -> list[tuple[str, str]]:
    """(source, reference) for direction s->t from the training part of the pair file."""
    pair, rev = (f"{s}-{t}", False) if (data / f"{s}-{t}.tsv").is_file() else (f"{t}-{s}", True)
    out = []
    with open(data / f"{pair}.tsv", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            a, _, b = line.rstrip("\n").partition("\t")
            if a and b:
                out.append((b, a) if rev else (a, b))
            if len(out) >= n:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="pair files (mt_filter.py output)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--directions", nargs="+", required=True)
    ap.add_argument("--teacher", default="nllb-3.3b", choices=sorted(MODELS))
    ap.add_argument("--n", type=int, default=200_000, help="sentences per direction")
    ap.add_argument("--skip", type=int, default=2500, help="leading test + dev lines never used")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--hours", type=float, default=8.5, help="stop after this long (finished chunks are kept)")
    args = ap.parse_args()
    t_end = time.time() + args.hours * 3600
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kind, repo = MODELS[args.teacher]
    bb = Backbone(kind, repo, "cuda", torch.float16, args.beams)
    todo = {}
    for d in args.directions:
        s, t = d.split("-")
        rows = sources(Path(args.data), s, t, args.skip, args.n)
        f = out / f"kd_{s}-{t}.tsv"
        done = sum(1 for _ in open(f, encoding="utf-8")) if f.is_file() else 0
        todo[(s, t)] = (rows, done)
        print(f"{s}->{t}: {len(rows):,} sources, {done:,} done before", flush=True)
    t0, made = time.time(), 0
    while time.time() < t_end and any(done < len(rows) for rows, done in todo.values()):
        for (s, t), (rows, done) in list(todo.items()):
            if done >= len(rows) or time.time() >= t_end:
                continue
            part = rows[done:done + args.chunk]
            batch = args.batch
            while True:   # long sentences x beams can overflow a 16 GB card: retry with smaller batches
                try:
                    hyps = bb.translate([a for a, _ in part], s, t, batch)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    print(f"  out of memory: batch {batch} for this chunk", flush=True)
            with open(out / f"kd_{s}-{t}.tsv", "a", encoding="utf-8") as f:
                for (a, b), h in zip(part, hyps):
                    f.write(f"{a}\t{h.replace(chr(9), ' ').replace(chr(10), ' ')}\t{b}\n")
            todo[(s, t)] = (rows, done + len(part))
            made += len(part)
            print(f"{s}->{t}: {done + len(part):,}/{len(rows):,}  ({made / (time.time() - t0):.1f} sent/s)", flush=True)
    print("[mtdistill] " + ("done" if all(d >= len(r) for r, d in todo.values()) else "time budget reached"), flush=True)


if __name__ == "__main__":
    main()
