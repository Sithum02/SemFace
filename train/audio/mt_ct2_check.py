"""The relay's MT path on FLORES-200 devtest: NLLB through CTranslate2 at each weight type and beam size.

The MT scores in paper/results/07_speech.md come from PyTorch fp16 with beam 4; the relay runs the same model through
CTranslate2 (semface.speech.mt.NLLBCT2Translator; int8_float16 weights and beam 2 by default). This scores the relay's
own code path, sentence-split as live, for each variant: BLEU and chrF++ on all six directions, plus the time per
sentence translated one at a time (as a clause arrives in a call).

    python -m train.audio.mt_ct2_check --model facebook/nllb-200-distilled-1.3B \\
        --flores /mnt/pasindu_drive/semface_audio/mt/flores200_dataset --out outputs/audio/mt_ct2_check

Writes <out>/<model name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.audio.mt_bench import DIRECTIONS, LANGS, read_flores  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Hub name or fine-tuned folder")
    ap.add_argument("--flores", required=True)
    ap.add_argument("--variants", nargs="*", default=["int8_float16:2", "int8_float16:4", "float16:2", "float16:4"],
                    help="weight type:beam")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="sentences per direction (0 = all 1,012)")
    ap.add_argument("--timed", type=int, default=60, help="sentences per direction translated one at a time")
    ap.add_argument("--out", default="outputs/audio/mt_ct2_check")
    args = ap.parse_args()

    import sacrebleu

    from semface.speech.config import MTConfig
    from semface.speech.mt import create_translator
    flores = {lang: read_flores(Path(args.flores), lang)[:args.limit or None] for lang in LANGS}
    name = args.model.rstrip("/").replace("\\", "/")
    name = "-".join(name.split("/")[-2:]) if Path(args.model).is_dir() else name.split("/")[-1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"model": args.model, "variants": {}}
    for v in args.variants:
        ct, beam = v.split(":")
        cfg = MTConfig(backend="nllb-ct2", model=args.model, num_beams=int(beam), ct2_device=args.device,
                       ct2_compute_type=ct)
        tr = create_translator(cfg, "en", "es")
        row: dict = {}
        for s, t in DIRECTIONS:
            src, ref = flores[s], flores[t]
            t0 = time.perf_counter()
            hyp = tr.translate_batch(src, s, t)
            batch_s = time.perf_counter() - t0
            one = []
            for x in src[:args.timed]:
                t1 = time.perf_counter()
                tr.translate_batch([x], s, t)
                one.append(time.perf_counter() - t1)
            row[f"{s}-{t}"] = {"bleu": round(sacrebleu.corpus_bleu(hyp, [ref]).score, 2),
                               "chrf": round(sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score, 2),
                               "ms_per_sentence_batched": round(1000 * batch_s / len(src), 1),
                               "ms_one_at_a_time_p50": round(1000 * float(np.median(one)), 1)}
        row["mean"] = {k: round(float(np.mean([row[f"{s}-{t}"][k] for s, t in DIRECTIONS])), 2)
                       for k in ("bleu", "chrf", "ms_one_at_a_time_p50")}
        result["variants"][v] = row
        print(v, json.dumps(row["mean"]), flush=True)
        del tr
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
