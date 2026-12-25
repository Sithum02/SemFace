"""Delay step: can short clauses be translated as well as long ones, if each one sees its sentence so far?

The relay translates each released clause on its own. Shorter clauses (pause 0.5 s, max 2 s) are ready ~0.7 s
sooner than today's (0.7 s, 3 s), but a fragment translated alone loses its context and the chrF drops. Context
MT: the clause is translated together with the earlier clauses of the same sentence (the source), with the
translation already spoken forced as the start of the output (CTranslate2's target_prefix), and only the new
continuation is spoken. The context resets after a clause that ended a sentence (. ? !) or a
silence over 1.5 s. No training: the same model and beam.

For relay runs that recorded their clauses (units.jsonl), this compares on the whole talk (document chrF++ and
BLEU against the reference translation): the translations the relay recorded, each clause again on its own
with today's model, and with context. Also the characters spoken (TTS time follows them).

    python tools/context_mt_eval.py --runs outputs/relay_seg_sweep2/*/server/units.jsonl \
        --ref outputs/relay_seg_sweep2/ref_es.txt --source en --target es --out outputs/context_mt/summary.json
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

SENTENCE_END = re.compile(r"[.!?…][\"'»”)\]]*$")


def load_units(path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return sorted((r for r in rows if r.get("source")), key=lambda r: r["unit"])


class ContextMT:
    def __init__(self, model: str, device: str = "cuda:0", beam: int = 4):
        from semface.speech.config import MTConfig
        from semface.speech.mt import NLLBCT2Translator
        dev, _, idx = device.partition(":")
        self.mt = NLLBCT2Translator(MTConfig(backend="nllb-ct2", model=model, num_beams=beam, ct2_device=dev,
                                             ct2_device_index=int(idx or 0), ct2_compute_type="float16"))
        self.beam = beam

    def alone(self, text: str, source: str, target: str) -> str:
        return self.mt._translate([text], source, target)[0]

    def continue_(self, context_src: str, context_tgt: str, text: str, source: str, target: str) -> str:
        """Translation of `text`, given the earlier source of the sentence and what was already said for it."""
        from semface.speech.languages import get_language
        tok = self.mt.tokenizer
        tok.src_lang = get_language(source).nllb
        src = (context_src + " " + text).strip()
        src_tokens = tok.convert_ids_to_tokens(tok(src, truncation=True).input_ids)
        prefix = [get_language(target).nllb] + (tok.tokenize(context_tgt) if context_tgt else [])
        r = self.mt.model.translate_batch([src_tokens], target_prefix=[prefix], beam_size=self.beam,
                                          max_decoding_length=256)[0]
        new = [t for t in r.hypotheses[0][len(prefix):] if t not in ("</s>",)]
        return tok.convert_tokens_to_string(new).strip()


def run_modes(mt: ContextMT, units: list[dict], source: str, target: str, max_gap_s: float = 1.5) -> dict:
    """Context resets after a clause that ended a sentence (. ? !) or a silence longer than `max_gap_s`. (Not at every
    utterance end: the relay ends an utterance at each pause of 0.5-0.7 s, and speakers pause inside sentences.)"""
    out = {"recorded": [u.get("translation", "") for u in units], "alone": [], "context": []}
    ctx_src = ctx_tgt = ""
    prev_end = None
    used = 0
    for u in units:
        text = u["source"].strip()
        out["alone"].append(mt.alone(text, source, target))
        if prev_end is not None and u["src_start"] - prev_end > max_gap_s:
            ctx_src = ctx_tgt = ""
        prev_end = u["src_end"]
        if ctx_src:
            used += 1
            piece = mt.continue_(ctx_src, ctx_tgt, text, source, target)
        else:
            piece = out["alone"][-1]
        out["context"].append(piece)
        if SENTENCE_END.search(text):
            ctx_src = ctx_tgt = ""
        else:
            ctx_src, ctx_tgt = (ctx_src + " " + text).strip(), (ctx_tgt + " " + piece).strip()
    out["_used"] = used
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", required=True, help="the reference translation of the whole talk")
    ap.add_argument("--source", default="en")
    ap.add_argument("--target", default="es")
    ap.add_argument("--model", default=None, help="default: the relay's (ServerConfig.mt_model)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "context_mt" / "summary.json"))
    args = ap.parse_args(argv)
    import sacrebleu
    from semface.server.config import default_mt_model
    mt = ContextMT(args.model or default_mt_model(), args.device)
    ref = Path(args.ref).read_text(encoding="utf-8").strip()
    res = {}
    for path in args.runs:
        units = load_units(path)
        modes = run_modes(mt, units, args.source, args.target)
        name = Path(path).parent.parent.name
        r = {"units": len(units), "with_context": modes.pop("_used")}
        for mode, pieces in modes.items():
            hyp = " ".join(p.strip() for p in pieces if p.strip())
            r[mode] = {"chrf++": round(sacrebleu.corpus_chrf([hyp], [[ref]], word_order=2).score, 2),
                       "bleu": round(sacrebleu.corpus_bleu([hyp], [[ref]]).score, 2), "chars": len(hyp)}
        res[name] = r
        print(name, json.dumps(r), flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        (Path(args.out).parent / f"{name}_pieces.json").write_text(
            json.dumps([{"source": u["source"], **{m: modes[m][i] for m in modes}} for i, u in enumerate(units)],
                       ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
