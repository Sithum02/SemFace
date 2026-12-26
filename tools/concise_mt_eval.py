"""Delay lever: shorter translations from the translator's own n-best list, at what quality?

The translated voice runs ~1.45x the source clause (en->es), so the relay speeds nearly every clause up and long
speech drifts. One cheap source of shorter speech: among the beam's n best hypotheses, speak the shortest one whose
model score (length-normalised log-probability) is within `delta` of the best. No training, the same model.

For each delta this reports chrF++ / BLEU against the references and the length of what would be spoken (characters
and vowel groups, a syllable proxy), relative to the best hypothesis. Source and references: FLEURS test sentences
present in all three languages (by id).

    python tools/concise_mt_eval.py --fleurs /mnt/pasindu_drive/semface_audio/fleurs --device cpu --out outputs/concise_mt.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DELTAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
VOWELS = re.compile(r"[aeiouyáéíóúàèìòùâêîôûäëïöüœæ]+", re.I)


def syllables(text: str) -> int:
    return len(VOWELS.findall(text))


def load(fleurs: Path) -> dict:
    out = {}
    for lang in ("en", "es", "fr"):
        for line in open(fleurs / f"{lang}_test.jsonl", encoding="utf-8"):
            r = json.loads(line)
            out.setdefault(r["id"], {}).setdefault(lang, r["text"].strip())
    return {k: v for k, v in sorted(out.items()) if len(v) == 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleurs", default="/mnt/pasindu_drive/semface_audio/fleurs")
    ap.add_argument("--pairs", nargs="+", default=["en-es", "en-fr", "es-en"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "concise_mt.json"))
    args = ap.parse_args(argv)
    import sacrebleu
    from semface.server.config import default_mt_model
    from semface.speech.config import MTConfig
    from semface.speech.languages import get_language
    from semface.speech.mt import NLLBCT2Translator
    dev, _, idx = args.device.partition(":")
    mt = NLLBCT2Translator(MTConfig(backend="nllb-ct2", model=default_mt_model(), num_beams=args.n, ct2_device=dev,
                                    ct2_device_index=int(idx or 0),
                                    ct2_compute_type="float16" if dev == "cuda" else "int8", ct2_cpu_threads=16))
    tok = mt.tokenizer
    data = load(Path(args.fleurs))
    res = {"sentences": len(data)}
    for pair in args.pairs:
        src, tgt = pair.split("-")
        texts = [v[src] for v in data.values()]
        refs = [v[tgt] for v in data.values()]
        tok.src_lang = get_language(src).nllb
        toks = [tok.convert_ids_to_tokens(x) for x in tok(texts, truncation=True).input_ids]
        out = mt.model.translate_batch(toks, target_prefix=[[get_language(tgt).nllb]] * len(toks), beam_size=args.n,
                                       num_hypotheses=args.n, return_scores=True, max_batch_size=16,
                                       max_decoding_length=256)
        nbest = [[(tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True).strip(), s)
                  for h, s in zip(r.hypotheses, r.scores)] for r in out]
        best = [nb[0][0] for nb in nbest]
        rows = {}
        for d in DELTAS:
            pick = []
            for nb in nbest:
                top = nb[0][1]
                ok = [h for h, s in nb if s >= top - d and h]
                pick.append(min(ok, key=lambda h: (syllables(h), len(h))) if ok else nb[0][0])
            rows[str(d)] = {
                "chrf++": round(sacrebleu.corpus_chrf(pick, [refs], word_order=2).score, 2),
                "bleu": round(sacrebleu.corpus_bleu(pick, [refs]).score, 2),
                "chars_vs_best": round(sum(map(len, pick)) / sum(map(len, best)), 4),
                "syll_vs_best": round(sum(map(syllables, pick)) / max(1, sum(map(syllables, best))), 4),
                "changed": round(sum(p != b for p, b in zip(pick, best)) / len(best), 3)}
            print(pair, d, json.dumps(rows[str(d)]), flush=True)
        rows["ref_syll_vs_best"] = round(sum(map(syllables, refs)) / sum(map(syllables, best)), 4)
        res[pair] = rows
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
