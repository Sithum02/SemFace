"""Which translation backbone to fine-tune: candidate models on FLORES-200 devtest, all six directions
between English, Spanish and French, plus their speed for one sentence at a time (as in a call).

FLORES-200 has the same 1,012 sentences in every language, so each direction is scored on the same
content. Scores: sacreBLEU BLEU and chrF++ on detokenized text (and COMET-22 if `--comet`, from the saved
hypotheses). Each model's result is written to <out>/<model>.json as soon as it finishes, and finished
models are skipped on a rerun.

    python -m train.audio.mt_bench --flores /mnt/pasindu_drive/semface_audio/mt/flores200_dataset \
        --out outputs/audio/mt_bench --models opus-mt nllb-600m nllb-1.3b hy-mt-1.8b nllb-3.3b
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

LANGS = {"en": ("eng_Latn", "English"), "es": ("spa_Latn", "Spanish"), "fr": ("fra_Latn", "French")}
DIRECTIONS = [(s, t) for s in LANGS for t in LANGS if s != t]
MODELS = {
    "opus-mt": ("marian", "Helsinki-NLP/opus-mt-{s}-{t}"),       # one ~75 M model per direction
    "nllb-600m": ("nllb", "facebook/nllb-200-distilled-600M"),   # the relay's current model
    "nllb-1.3b": ("nllb", "facebook/nllb-200-distilled-1.3B"),
    "nllb-3.3b": ("nllb", "facebook/nllb-200-3.3B"),
    "hy-mt-1.8b": ("hy", "tencent/HY-MT1.5-1.8B"),               # decoder-only, prompted
    "madlad-3b": ("madlad", "google/madlad400-3b-mt"),           # T5: fp32 only (fp16 overflows)
}


def read_flores(root: Path, lang: str, split: str = "devtest") -> list[str]:
    code = LANGS[lang][0]
    return (root / split / f"{code}.{split}").read_text(encoding="utf-8").splitlines()


class Backbone:
    """Loads one candidate and translates a list of sentences for one direction."""

    def __init__(self, kind: str, repo: str, device: str, dtype: torch.dtype, beams: int):
        self.kind, self.repo, self.device, self.dtype, self.beams = kind, repo, device, dtype, beams
        self._cache: dict[str, tuple] = {}

    def _load(self, repo: str):
        if repo in self._cache:
            return self._cache[repo]
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        if self.kind == "hy":
            tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
            model = AutoModelForCausalLM.from_pretrained(repo, dtype=self.dtype)
        else:
            tok = AutoTokenizer.from_pretrained(repo)
            model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=self.dtype)
        model = model.to(self.device).eval()
        if self.kind == "marian":        # one model per direction: keep only the current one
            self._cache.clear()
            torch.cuda.empty_cache()
        self._cache[repo] = (tok, model)
        return tok, model

    def params(self) -> int:
        return sum(sum(p.numel() for p in m.parameters()) for _, m in self._cache.values())

    @torch.no_grad()
    def translate(self, sents: list[str], src: str, tgt: str, batch: int) -> list[str]:
        repo = self.repo.format(s=src, t=tgt)
        tok, model = self._load(repo)
        order = sorted(range(len(sents)), key=lambda i: len(sents[i]))
        out: list[str | None] = [None] * len(sents)
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            chunk = [sents[i] for i in idx]
            for i, hyp in zip(idx, self._run(tok, model, chunk, src, tgt)):
                out[i] = hyp.strip()
        return out  # type: ignore[return-value]

    def _run(self, tok, model, chunk: list[str], src: str, tgt: str) -> list[str]:
        gen = dict(max_new_tokens=256, num_beams=self.beams)
        if self.kind == "nllb":
            tok.src_lang = LANGS[src][0]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            ids = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(LANGS[tgt][0]), **gen)
            return tok.batch_decode(ids, skip_special_tokens=True)
        if self.kind == "marian":
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            return tok.batch_decode(model.generate(**enc, **gen), skip_special_tokens=True)
        if self.kind == "madlad":
            enc = tok([f"<2{tgt}> {s}" for s in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(self.device)
            return tok.batch_decode(model.generate(**enc, **gen), skip_special_tokens=True)
        # HY-MT1.5: the model card's prompt for pairs without Chinese; greedy (the card samples)
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": f"Translate the following segment into {LANGS[tgt][1]}, "
                                         f"without additional explanation.\n\n{s}"}],
            tokenize=False, add_generation_prompt=True) for s in chunk]
        tok.padding_side = "left"   # a decoder-only model continues from the right end of each row
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
                  return_token_type_ids=False).to(self.device)
        ids = model.generate(**enc, max_new_tokens=256, do_sample=False, num_beams=1,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def score(hyps: list[str], refs: list[str], tgt: str) -> dict:
    import sacrebleu
    return {"bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)}


def bench_model(name: str, args) -> dict:
    kind, repo = MODELS[name]
    dtype = torch.float32 if (kind == "madlad" or args.fp32) else torch.float16
    bb = Backbone(kind, repo, args.device, dtype, args.beams)
    flores = {l: read_flores(Path(args.flores), l) for l in LANGS}
    hyp_dir = Path(args.out) / "hyps" / name
    hyp_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"model": name, "repo": repo, "dtype": str(dtype), "beams": args.beams, "directions": {}}
    torch.cuda.reset_peak_memory_stats()
    for s, t in DIRECTIONS:
        if not args.conv_only:
            src, refs = flores[s][:args.limit or None], flores[t][:args.limit or None]
            t0 = time.time()
            hyps = bb.translate(src, s, t, args.batch)
            wall = time.time() - t0
            (hyp_dir / f"{s}-{t}.txt").write_text("\n".join(h.replace("\n", " ") for h in hyps) + "\n", encoding="utf-8")
            # one sentence at a time, as the relay translates each finished clause
            one = src[:args.single]
            torch.cuda.synchronize()
            t1 = time.time()
            for x in one:
                bb.translate([x], s, t, 1)
            torch.cuda.synchronize()
            ms = (time.time() - t1) / max(1, len(one)) * 1000
            res["directions"][f"{s}-{t}"] = {**score(hyps, refs, t), "batch_s": round(wall, 1), "ms_per_sentence": round(ms, 1)}
            print(f"{name} {s}->{t}: {res['directions'][f'{s}-{t}']}", flush=True)
        if args.conv:   # conversational held-out pairs (mt_finetune.py --write-holdout), never trained on
            f = Path(args.conv) / f"conv_{s}-{t}.tsv"
            rev = not f.is_file()
            rows = [l.split("\t") for l in (Path(args.conv) / (f"conv_{t}-{s}.tsv" if rev else f.name))
                    .read_text(encoding="utf-8").splitlines() if "\t" in l][:args.conv_n]
            src_c, ref_c = ([r[1] for r in rows], [r[0] for r in rows]) if rev else ([r[0] for r in rows], [r[1] for r in rows])
            hyps_c = bb.translate(src_c, s, t, args.batch)
            (hyp_dir / f"conv_{s}-{t}.txt").write_text("\n".join(h.replace("\n", " ") for h in hyps_c) + "\n", encoding="utf-8")
            res.setdefault("conv", {})[f"{s}-{t}"] = score(hyps_c, ref_c, t)
            print(f"{name} {s}->{t} conversational: {res['conv'][f'{s}-{t}']}", flush=True)
    res["params_m"] = round(bb.params() / 1e6, 1)
    res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    d = res["directions"].values()
    if d:
        res["mean"] = {k: round(sum(x[k] for x in d) / len(DIRECTIONS), 2) for k in ("bleu", "chrf++", "ms_per_sentence")}
    if "conv" in res:
        res["mean_conv"] = {k: round(sum(x[k] for x in res["conv"].values()) / len(res["conv"]), 2) for k in ("bleu", "chrf++")}
        res["conv_n"] = args.conv_n
    return res


def comet(args) -> None:
    """COMET-22 for every saved hypothesis file (needs unbabel-comet and Unbabel/wmt22-comet-da)."""
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    flores = {l: read_flores(Path(args.flores), l) for l in LANGS}
    for js in sorted(Path(args.out).glob("*.json")):
        res = json.loads(js.read_text())
        for d, row in res["directions"].items():
            if "comet" in row:
                continue
            s, t = d.split("-")
            hyps = (Path(args.out) / "hyps" / res["model"] / f"{d}.txt").read_text(encoding="utf-8").splitlines()
            n = len(hyps)
            data = [{"src": a, "mt": b, "ref": c} for a, b, c in zip(flores[s][:n], hyps, flores[t][:n])]
            row["comet"] = round(model.predict(data, batch_size=32, gpus=1, progress_bar=False).system_score, 4)
            print(f"{res['model']} {d}: COMET {row['comet']}", flush=True)
        res["mean"]["comet"] = round(sum(r["comet"] for r in res["directions"].values()) / len(res["directions"]), 4)
        js.write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flores", required=True, help="the unpacked flores200_dataset folder")
    ap.add_argument("--out", default="outputs/audio/mt_bench")
    ap.add_argument("--models", nargs="+", default=["opus-mt", "nllb-600m", "nllb-1.3b", "hy-mt-1.8b", "nllb-3.3b"],
                    choices=sorted(MODELS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--single", type=int, default=40, help="sentences timed one at a time")
    ap.add_argument("--limit", type=int, default=0, help="first N sentences only (a quick check)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--comet", action="store_true", help="only add COMET-22 to the saved results")
    ap.add_argument("--extra", nargs="*", default=[], metavar="NAME=KIND:PATH",
                    help="also a local model, e.g. nllb13-ft=nllb:outputs/audio/mt_ft/nllb13/last")
    ap.add_argument("--conv", default="", help="folder with conv_<pair>.tsv: also score conversational held-out text")
    ap.add_argument("--conv-n", type=int, default=1000)
    ap.add_argument("--conv-only", action="store_true",
                    help="with --conv: only the conversational scores, added to a model's existing results")
    args = ap.parse_args()
    if args.conv_only and not args.conv:
        ap.error("--conv-only needs --conv")
    for e in args.extra:
        name, _, spec = e.partition("=")
        kind, _, path = spec.partition(":")
        MODELS[name] = (kind, path)
        args.models.append(name)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.comet:
        return comet(args)
    for name in args.models:
        js = Path(args.out) / f"{name}.json"
        old = json.loads(js.read_text()) if js.is_file() else None
        if old and not args.limit and (not args.conv_only or "conv" in old):
            print(f"{name}: done before, skipped", flush=True)
            continue
        try:
            res = bench_model(name, args)
        except Exception as e:  # one failing candidate must not stop the others
            print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
            continue
        if args.conv_only and old:
            res = {**old, "conv": res["conv"], "mean_conv": res["mean_conv"], "conv_n": res["conv_n"]}
        js.write_text(json.dumps(res, indent=2))
        print(f"{name}: mean {res.get('mean')}, conv {res.get('mean_conv')}, {res['params_m']} M params, "
              f"peak {res['peak_gb']} GB", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
