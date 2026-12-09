"""Training text for the translation fine-tune: OPUS parallel corpora for en-es, en-fr and es-fr, cleaned,
deduplicated and mixed to favour spoken language (a video call is conversation, not news or UN reports).

Per pair, at most this many cleaned pairs per corpus (spoken first):
    OpenSubtitles 4M (film/TV dialogue), TED2020 / NeuLab-TedTalks / QED (talks, lectures), Tatoeba
    (short everyday sentences), Europarl 1M (parliament speeches), GlobalVoices / News-Commentary,
    UNPC 0.3M and WikiMatrix 0.3M (formal or mined, a little for coverage).

Cleaning: HTML tags and subtitle dialogue dashes removed; 1-120 words a side; character-length ratio
<= 2.2; at least half of each side's characters letters; pairs whose two sides share most words dropped
(untranslated copies); exact duplicates dropped (64-bit hashes, numpy). Output: one TSV per pair,
shuffled, `src<TAB>tgt` with the pair's first language as src; both directions are trained from it.

    python -m train.audio.mt_data --txt /mnt/pasindu_drive/semface_audio/mt/txt --out /mnt/pasindu_drive/semface_audio/mt/clean
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path

import numpy as np

PAIRS = ["en-es", "en-fr", "es-fr"]
CAPS = {"OpenSubtitles": 4_000_000, "TED2020": None, "NeuLab-TedTalks": None, "QED": None, "Tatoeba": None,
        "Europarl": 1_000_000, "GlobalVoices": None, "News-Commentary": None, "UNPC": 300_000, "WikiMatrix": 300_000}
TAG = re.compile(r"<[^>]{1,40}>|\{\\[^}]*\}")
DASH = re.compile(r"^\s*[-–—]\s*")
WORD = re.compile(r"\w+", re.UNICODE)


def clean(s: str) -> str:
    s = TAG.sub("", s)
    s = DASH.sub("", s)
    s = re.sub(r"\s+-\s+(?=[A-ZÁÉÍÓÚÑÀÂÇÈÊËÎÏÔÛÙÜŸ¿¡])", " ", s)   # "- Yes. - No." dialogue turns
    return " ".join(s.split())


def keep(a: str, b: str) -> bool:
    if not a or not b:
        return False
    wa, wb = a.split(), b.split()
    if not (1 <= len(wa) <= 120 and 1 <= len(wb) <= 120):
        return False
    la, lb = len(a), len(b)
    if max(la, lb) > 2.2 * min(la, lb) + 10:
        return False
    if sum(c.isalpha() for c in a) < 0.5 * la or sum(c.isalpha() for c in b) < 0.5 * lb:
        return False
    sa, sb = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    if len(sa) >= 3 and len(sa & sb) > 0.6 * min(len(sa), len(sb)):
        return False      # mostly the same words: an untranslated copy
    return True


def corpus_files(txt: Path, corpus: str, pair: str) -> tuple[Path, Path] | None:
    d = txt / f"{corpus}.{pair}"
    s, t = pair.split("-")
    a, b = d / f"{corpus}.{pair}.{s}", d / f"{corpus}.{pair}.{t}"
    return (a, b) if a.is_file() and b.is_file() else None


def read_pairs(files: tuple[Path, Path], cap: int | None, rng: random.Random):
    """Stream the pair, keeping each line with probability p so a capped corpus is sampled evenly."""
    a, b = files
    n = sum(1 for _ in open(a, encoding="utf-8", errors="replace"))
    p = 1.0 if cap is None else min(1.0, 1.6 * cap / max(1, n))   # oversample: cleaning drops some
    with open(a, encoding="utf-8", errors="replace") as fa, open(b, encoding="utf-8", errors="replace") as fb:
        for la, lb in zip(fa, fb):
            if p < 1.0 and rng.random() > p:
                continue
            yield clean(la), clean(lb)


def h64(a: str, b: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{a.lower()}\t{b.lower()}".encode(), digest_size=8).digest(), "little")


def build(txt: Path, out: Path, pair: str, seed: int) -> dict:
    rng = random.Random(seed)
    rows, stats = [], {}
    for corpus, cap in CAPS.items():
        files = corpus_files(txt, corpus, pair)
        if files is None:
            continue
        kept = [(x, y) for x, y in read_pairs(files, cap, rng) if keep(x, y)]
        if cap is not None and len(kept) > cap:
            kept = rng.sample(kept, cap)
        stats[corpus] = len(kept)
        rows.extend(kept)
        print(f"{pair} {corpus}: {len(kept):,}", flush=True)
    hashes = np.fromiter((h64(x, y) for x, y in rows), dtype=np.uint64, count=len(rows))
    _, first = np.unique(hashes, return_index=True)
    rows = [rows[i] for i in np.sort(first)]
    rng.shuffle(rows)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{pair}.tsv", "w", encoding="utf-8") as f:
        for x, y in rows:
            f.write(f"{x}\t{y}\n")
    stats["total_after_dedup"] = len(rows)
    print(f"{pair}: {len(rows):,} pairs after dedup", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--txt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", nargs="+", default=PAIRS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import json
    stats = {p: build(Path(args.txt), Path(args.out), p, args.seed) for p in args.pairs}
    (Path(args.out) / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
