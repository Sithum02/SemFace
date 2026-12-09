"""Second cleaning pass for the MT pairs: drop misaligned pairs with LaBSE.

mt_data.py keeps pairs by length, ratio and dedup, but subtitle corpora still hold many pairs whose two
sides do not say the same thing (a line paired with half of its translation, or with the next line).
Training on those teaches a model to leave content out. Here both sides are embedded with LaBSE
(a sentence encoder trained for bitext mining) and pairs below a cosine threshold are dropped.
Caption tags ("[Man On Radio]", "♪") are removed first.

The kept pairs stay in their original (shuffled) order, so mt_finetune's convention still holds: the
first --holdout lines of each output file are the test set, and they never overlap the training lines.

    python -m train.audio.mt_filter --data /mnt/pasindu_drive/semface_audio/mt/clean \
        --out /mnt/pasindu_drive/semface_audio/mt/filtered --n 1200000
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

TAGS = re.compile(r"\[[^\]]*\]|♪+|#")
SPACES = re.compile(r"\s+")


def tidy(s: str) -> str:
    return SPACES.sub(" ", TAGS.sub(" ", s)).strip(" -–")


def read_pairs(path: Path, n: int) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            a, _, b = line.rstrip("\n").partition("\t")
            out.append((tidy(a), tidy(b)))
            if len(out) >= n:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="/mnt/pasindu_drive/semface_audio/mt/clean")
    ap.add_argument("--out", default="/mnt/pasindu_drive/semface_audio/mt/filtered")
    ap.add_argument("--pairs", nargs="+", default=["en-es", "en-fr", "es-fr"])
    ap.add_argument("--n", type=int, default=1_200_000, help="lines read per pair (training uses far fewer)")
    ap.add_argument("--min-sim", type=float, default=0.75)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--model", default="sentence-transformers/LaBSE")
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(args.model, device="cuda")
    enc.half()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for pair in args.pairs:
        t0 = time.time()
        pairs = read_pairs(Path(args.data) / f"{pair}.tsv", args.n)
        sims = np.zeros(len(pairs), np.float32)
        for s in range(0, len(pairs), args.chunk):
            part = pairs[s:s + args.chunk]
            with torch.no_grad():
                ea = enc.encode([a for a, _ in part], batch_size=args.batch, convert_to_tensor=True, normalize_embeddings=True)
                eb = enc.encode([b for _, b in part], batch_size=args.batch, convert_to_tensor=True, normalize_embeddings=True)
            sims[s:s + len(part)] = (ea.float() * eb.float()).sum(-1).cpu().numpy()
            print(f"{pair}: {s + len(part):,}/{len(pairs):,} ({time.time() - t0:.0f} s)", flush=True)
        empty = np.array([not a or not b for a, b in pairs])
        keep = (sims >= args.min_sim) & ~empty
        with open(out_dir / f"{pair}.tsv", "w", encoding="utf-8") as f:
            for (a, b), k in zip(pairs, keep):
                if k:
                    f.write(f"{a}\t{b}\n")
        np.save(out_dir / f"{pair}_sims.npy", sims)
        rng = random.Random(0)
        near = [i for i in np.flatnonzero((sims < args.min_sim) & (sims >= args.min_sim - 0.15) & ~empty)]
        stats[pair] = {
            "read": len(pairs), "kept": int(keep.sum()), "kept_pct": round(100 * float(keep.mean()), 1),
            "kept_pct_at": {f"{t:.2f}": round(100 * float(((sims >= t) & ~empty).mean()), 1) for t in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)},
            "sim_mean": round(float(sims.mean()), 4), "minutes": round((time.time() - t0) / 60, 1),
            "dropped_examples": [{"sim": round(float(sims[i]), 3), "src": pairs[i][0][:160], "tgt": pairs[i][1][:160]}
                                 for i in rng.sample(near, min(12, len(near)))],
        }
        print(pair, json.dumps({k: v for k, v in stats[pair].items() if k != "dropped_examples"}), flush=True)
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print("[mtfilter] done", flush=True)


if __name__ == "__main__":
    main()
