"""Training pairs for translating live speech: pieces of sentences, as the relay's segmenter really cuts them.

The relay translates a clause as soon as it is heard, so the translator gets pieces ("which was built in 1850",
"and then we went"). Trained on whole sentences, it treats each as a sentence of its own: it capitalises it, ends it
with a full stop, and guesses what is missing. On 215 FLEURS sentences per language that costs 3 BLEU against
translating the same live text sentence by sentence (paper/results/07_speech.md 7.13).

Here long training sentences are read out at speaking speed through the relay's own segmenter, with pauses. The
teacher translates them piece by piece with the sentence so far as context, its own earlier output forced as the
prefix, so each piece continues the translation. The student then learns piece -> piece without the context, which
the relay cannot know (guessing sentence boundaries live made the context method worse). A third of the unfinished
pieces get the full stop that Whisper likes to write when its audio breaks off; the target stays without it.

    python -m train.audio.mt_clause_kd --model weights/mt/nllb13_kd --out outputs/audio/mt_kd_clause --n 12000 --device cuda:0
Writes <out>/kd_<s>-<t>.tsv (piece \\t translation \\t translation), the format mt_finetune.py --kd reads.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.speech.live.segmenter import ClauseSegmenter  # noqa: E402
from semface.speech.live.units import Word  # noqa: E402

CODE = {"en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn"}


def spoken_pieces(sentence: str, lang: str, rng: random.Random, pause: float = 0.5, max_u: float = 3.0,
                  min_u: float = 1.2, hard: float = 6.0) -> list[str]:
    """The sentence cut as the relay would cut it when somebody says it: ~2.6 words a second, a pause after most
    commas' neighbours and now and then in the middle."""
    seg, t, out = ClauseSegmenter(pause, max_u, min_u, hard, lang), 0.0, []
    words = sentence.split()
    speed = rng.uniform(0.85, 1.2)
    for i, w in enumerate(words):
        d = (0.14 + 0.05 * len(w)) * speed
        out += seg.push([Word(w, t, t + d)], t + d)
        t += d + 0.04
        p = 0.35 if w.endswith((",", ";", ":")) else 0.05
        if i + 1 < len(words) and i >= 1 and rng.random() < p:
            out += seg.push([], t, True)
            t += rng.uniform(0.5, 0.9)
    out += seg.flush(t)
    return [u.text for u in out]


def sources(data: Path, s: str, t: str, skip: int, n: int, rng: random.Random) -> list[str]:
    """`n` single sentences of 10-40 words in language s from the training part of a pair file."""
    a = data / f"{s}-{t}.tsv"
    col = 0 if a.is_file() else 1
    f = a if a.is_file() else data / f"{t}-{s}.tsv"
    out, seen = [], set()
    for i, line in enumerate(open(f, encoding="utf-8")):
        if i < skip:
            continue
        x = line.rstrip("\n").split("\t")[col].strip()
        k = len(x.split())
        if 10 <= k <= 40 and x[:1].isupper() and x[-1:] in ".?!" and not any(c in x[:-1] for c in ".?!\"«»()[]") and x not in seen:
            seen.add(x)
            out.append(x)
    rng.shuffle(out)
    return out[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("/mnt/pasindu_drive/semface_audio/mt/filtered"))
    ap.add_argument("--model", required=True, help="the teacher: an NLLB folder or Hub name")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12000, help="sentences per direction")
    ap.add_argument("--skip", type=int, default=2500, help="leading test + dev lines never used")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hours", type=float, default=6.0)
    args = ap.parse_args()
    from semface.server.backends import NllbBackend
    tr = NllbBackend("nllb-ct2", args.device, 4, args.model, "float16").translator
    tk = tr.tokenizer
    args.out.mkdir(parents=True, exist_ok=True)
    t_end, t0, total = time.time() + args.hours * 3600, time.time(), 0

    def text(tokens: list[str]) -> str:
        return tk.convert_tokens_to_string(tokens).strip()

    for s in CODE:
        for t in CODE:
            if s == t:
                continue
            rng = random.Random(f"{s}-{t}")
            f = args.out / f"kd_{s}-{t}.tsv"
            done = sum(1 for _ in open(args.out / f"{s}-{t}.done")) if (args.out / f"{s}-{t}.done").is_file() else 0
            sents = sources(args.data, s, t, args.skip, args.n, rng)
            print(f"{s}->{t}: {len(sents)} sentences, {done} done before", flush=True)
            for b in range(done, len(sents), args.batch):
                if time.time() > t_end:
                    print("out of time", flush=True)
                    return
                group = [spoken_pieces(x, s, rng) for x in sents[b:b + args.batch]]
                said: list[list[str]] = [[] for _ in group]
                rows = []
                tk.src_lang = CODE[s]
                for k in range(max(map(len, group))):
                    live = [j for j, g in enumerate(group) if k < len(g)]
                    src = [tk.convert_ids_to_tokens(i) for i in
                           tk([" ".join(group[j][: k + 1]) for j in live], truncation=True).input_ids]
                    hyp = tr.model.translate_batch(src, target_prefix=[[CODE[t]] + said[j] for j in live], beam_size=4,
                                                   max_batch_size=4096, batch_type="tokens", max_decoding_length=200)
                    for j, h in zip(live, hyp):
                        full = [x for x in h.hypotheses[0][1:] if x != "</s>"]
                        new, last = full[len(said[j]):], k + 1 == len(group[j])
                        if not last:
                            while new and new[-1] in (".", "▁."):
                                new = new[:-1]
                        said[j] = said[j] + new
                        piece, out = group[j][k], text(new)
                        a, c = len(piece.split()), len(out.split())
                        if not out or not 0.4 <= c / max(1, a) <= 2.5 or c > 40:
                            continue
                        if not last and not piece.endswith((",", ".", ";", ":", "?", "!")) and rng.random() < 0.33:
                            piece += "."
                        rows.append(f"{piece}\t{out}\t{out}")
                with open(f, "a", encoding="utf-8") as w:
                    w.writelines(r + "\n" for r in rows)
                with open(args.out / f"{s}-{t}.done", "a") as w:
                    w.writelines("1\n" for _ in group)
                total += len(rows)
                if (b // args.batch) % 20 == 0:
                    print(f"  {b + len(group)}/{len(sents)}  {total} pieces, {total / (time.time() - t0):.0f}/s", flush=True)
    print(f"done: {total} pieces in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
