"""MT models on what the relay really feeds them: the clauses its streaming ASR releases (asr_stream_eval's
`<tag>_readings.json`), translated one by one through the relay's CTranslate2 path and joined per FLEURS sentence,
next to the reference text of each whole sentence (the oracle: no ASR errors, no clause splits).

    python -m train.audio.mt_clauses gen READINGS.json --lang en --out OUT.json --device cuda:1 --models NAME=PATH ...
    python -m train.audio.mt_clauses score OUT.json ...        (needs sacrebleu: .venv-audio on the server)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FLEURS = Path("/mnt/pasindu_drive/semface_audio/fleurs")


def assign(clauses: list, spans: list) -> list[list[str]]:
    """The clauses of each sentence: a clause belongs to the speech span nearest its middle."""
    out: list[list[str]] = [[] for _ in spans]
    for text, start, end, *_ in clauses:
        mid = (start + end) / 2
        dist = [max(a - mid, mid - b, 0.0) for a, b in spans]
        out[dist.index(min(dist))].append(text)
    return out


def gen(args) -> None:
    from semface.server.backends import NllbBackend
    d = json.loads(Path(args.readings).read_text(encoding="utf-8"))
    groups = assign(d["clauses"], d["spans"])
    res = {"lang": args.lang, "readings": args.readings, "ids": d["ids"], "asr": [" ".join(g) for g in groups],
           "refs": {}, "mt": {}}
    targets = [t for t in ("en", "es", "fr") if t != args.lang]
    for t in targets:
        text: dict[int, str] = {}
        for line in open(args.fleurs / f"{t}_test.jsonl", encoding="utf-8"):
            r = json.loads(line)
            text.setdefault(r["id"], r["text"])
        res["refs"][t] = [text.get(i) for i in d["ids"]]
    for spec in args.models:
        name, _, model = spec.partition("=")
        mt = NllbBackend("nllb-ct2", args.device, args.beam, model, "float16")
        mt.warm_up()
        res["mt"][name] = {}
        for t in targets:
            t0, n, live = time.time(), 0, []
            for g in groups:
                live.append(" ".join(mt.translate([c], args.lang, t)[0] for c in g))
                n += len(g)
            ms = 1000 * (time.time() - t0) / max(1, n)
            whole = [mt.translate([s], args.lang, t)[0] for s in d["refs"]]
            res["mt"][name][t] = {"ms_per_clause": round(ms, 1), "live": live, "oracle": whole}
            print(f"{args.lang}->{t} {name}: {n} clauses, {ms:.0f} ms each", flush=True)
        del mt
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


def score(args) -> None:
    import sacrebleu
    total: dict[str, list] = {}
    for f in args.files:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        for name, by in r["mt"].items():
            for t, m in by.items():
                ok = [i for i, x in enumerate(r["refs"][t]) if x]
                ref = [[r["refs"][t][i] for i in ok]]
                row = []
                for k in ("live", "oracle"):
                    hyp = [m[k][i] for i in ok]
                    row += [sacrebleu.corpus_bleu(hyp, ref).score, sacrebleu.corpus_chrf(hyp, ref, word_order=2).score]
                total.setdefault(name, []).append(row)
                print(f"{r['lang']}->{t} {name:10s} {len(ok)} sentences  live BLEU {row[0]:.2f} chrF++ {row[1]:.2f}   "
                      f"oracle BLEU {row[2]:.2f} chrF++ {row[3]:.2f}   {m['ms_per_clause']:.0f} ms")
    for name, rows in total.items():
        mean = [sum(c) / len(rows) for c in zip(*rows)]
        print(f"MEAN {name:10s} {len(rows)} directions  live BLEU {mean[0]:.2f} chrF++ {mean[1]:.2f}   "
              f"oracle BLEU {mean[2]:.2f} chrF++ {mean[3]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("readings")
    g.add_argument("--lang", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--beam", type=int, default=4)
    g.add_argument("--fleurs", type=Path, default=FLEURS)
    g.add_argument("--models", nargs="+", required=True, help="NAME=Hub name or folder")
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    args = ap.parse_args()
    gen(args) if args.cmd == "gen" else score(args)


if __name__ == "__main__":
    main()
