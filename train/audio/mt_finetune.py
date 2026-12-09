"""Fine-tune a pretrained translation backbone on conversational text (train/audio/mt_data.py output),
all six directions between English, Spanish and French in one model.

Kinds (as in mt_bench): "nllb" and "marian" (encoder-decoder; Marian needs one model per direction, so
only `--directions` it covers), "hy" (decoder-only HY-MT, prompted; the loss covers only the translation).

Memory on a 24 GB Turing card: Adafactor (no momentum: ~4 bytes of state per parameter instead of 8),
the shared embedding frozen (NLLB's 256k-row vocabulary is ~20 % of its weights), gradient checkpointing,
fp16 autocast with fp32 master weights. Checkpoints every `--save-every` steps (`--resume` continues).

The first `--holdout` lines of each pair's shuffled TSV are never trained on: `--write-holdout` saves
them as a conversational test set (`conv_<pair>.tsv`) for mt_bench next to FLORES. The next `--dev`
lines are a conversational dev set: with FLORES dev it picks the best checkpoint (`<run>/best/`, saved
only when it beats the base model on the mean of the two chrF++ scores).

`--kd` adds sequence-level knowledge distillation: teacher translations from mt_distill.py, mixed with
the human pairs (`--kd-frac` of the examples).

    python -m train.audio.mt_finetune --kind nllb --base facebook/nllb-200-distilled-600M \
        --data /mnt/pasindu_drive/semface_audio/mt/filtered --run outputs/audio/mt_ft/nllb600 --steps 12000
    python -m train.audio.mt_finetune ... --kd outputs/audio/mt_kd outputs/audio/mt_kd2 --kd-frac 0.5
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch

LANGS = {"en": ("eng_Latn", "English"), "es": ("spa_Latn", "Spanish"), "fr": ("fra_Latn", "French")}
PAIRS = ["en-es", "en-fr", "es-fr"]


def read_pair(data: Path, pair: str, holdout: int, limit: int, dev: int = 0) -> tuple[list, list, list]:
    """(train, test, dev): lines [0, holdout) are the test set, the next `dev` lines a development set
    for choosing the checkpoint, the rest training pairs (at most `limit`)."""
    test, dev_rows, train = [], [], []
    with open(data / f"{pair}.tsv", encoding="utf-8") as f:
        for i, line in enumerate(f):
            a, _, b = line.rstrip("\n").partition("\t")
            if not b:
                continue
            (test if i < holdout else dev_rows if i < holdout + dev else train).append((a, b))
            if limit and len(train) >= limit:
                break
    return train, test, dev_rows


def read_kd(dirs: list[Path], s: str, t: str) -> list[tuple[str, str]]:
    """(source, teacher translation) for s->t from mt_distill.py outputs (kd_<s>-<t>.tsv in each folder;
    their sources are training lines only, so the test and dev sets stay unseen). Duplicates dropped."""
    rows, seen = [], set()
    for d in dirs:
        f = d / f"kd_{s}-{t}.tsv"
        if not f.is_file():
            continue
        for line in open(f, encoding="utf-8"):
            src, _, rest = line.rstrip("\n").partition("\t")
            hyp = rest.split("\t")[0].strip()
            if src and hyp and src not in seen:
                seen.add(src)
                rows.append((src, hyp))
    return rows


class Examples:
    """Endless stream of (src_lang, tgt_lang, src, tgt), directions mixed evenly. With teacher data
    (`kd`), a direction's example is a (source, teacher) pair with probability `kd_frac`, else human."""

    def __init__(self, data: Path, directions: list[tuple[str, str]], holdout: int, per_pair: int, seed: int, dev: int = 0,
                 kd: list[Path] | None = None, kd_frac: float = 0.5):
        self.rng = random.Random(seed)
        self.pools, self.dev, self.kd, self.kd_frac = {}, {}, {}, kd_frac
        for pair in PAIRS:
            a, b = pair.split("-")
            if (a, b) not in directions and (b, a) not in directions:
                continue
            train, _, self.dev[pair] = read_pair(data, pair, holdout, per_pair, dev)
            self.pools[pair] = train
            print(f"{pair}: {len(train):,} training pairs", flush=True)
        for s, t in directions if kd else []:
            rows = read_kd(kd, s, t)
            if rows:
                self.kd[(s, t)] = rows
            print(f"{s}->{t}: {len(rows):,} teacher pairs", flush=True)
        self.directions = directions

    def __iter__(self):
        while True:
            s, t = self.rng.choice(self.directions)
            if (s, t) in self.kd and self.rng.random() < self.kd_frac:
                a, b = self.rng.choice(self.kd[(s, t)])
                yield s, t, a, b
                continue
            pair = f"{s}-{t}" if f"{s}-{t}" in self.pools else f"{t}-{s}"
            a, b = self.rng.choice(self.pools[pair])
            yield (s, t, a, b) if pair == f"{s}-{t}" else (s, t, b, a)


class Model:
    def __init__(self, kind: str, base: str, device: str):
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        self.kind = kind
        if kind == "hy":
            self.tok = AutoTokenizer.from_pretrained(base, padding_side="right")
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.net = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
        else:
            self.tok = AutoTokenizer.from_pretrained(base)
            self.net = AutoModelForSeq2SeqLM.from_pretrained(base, dtype=torch.float32)
        self.net.to(device)
        self.device = device
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def freeze_embeddings(self) -> int:
        emb = self.net.get_input_embeddings()
        emb.weight.requires_grad_(False)
        return emb.weight.numel()

    def prompt(self, s: str, t: str, text: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": f"Translate the following segment into {LANGS[t][1]}, without additional explanation.\n\n{text}"}],
            tokenize=False, add_generation_prompt=True)

    def batch(self, rows: list[tuple[str, str, str, str]], max_len: int) -> dict:
        if self.kind == "hy":
            ids, labels = [], []
            for s, t, a, b in rows:
                p = self.tok(self.prompt(s, t, a), add_special_tokens=False)["input_ids"][:max_len]
                y = self.tok(b + self.tok.eos_token, add_special_tokens=False)["input_ids"][:max_len]
                ids.append(p + y)
                labels.append([-100] * len(p) + y)
            n = max(map(len, ids))
            pad = self.tok.pad_token_id
            return {"input_ids": torch.tensor([x + [pad] * (n - len(x)) for x in ids]),
                    "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids]),
                    "labels": torch.tensor([y + [-100] * (n - len(y)) for y in labels])}
        if self.kind == "nllb":
            enc = {"input_ids": [], "labels": []}
            for s, t, a, b in rows:     # per-row language codes: tokenize one at a time
                self.tok.src_lang, self.tok.tgt_lang = LANGS[s][0], LANGS[t][0]
                e = self.tok(a, text_target=b, truncation=True, max_length=max_len)
                enc["input_ids"].append(e["input_ids"])
                enc["labels"].append(e["labels"])
        else:
            e = self.tok([r[2] for r in rows], text_target=[r[3] for r in rows], truncation=True, max_length=max_len)
            enc = {"input_ids": e["input_ids"], "labels": e["labels"]}
        n, m = max(map(len, enc["input_ids"])), max(map(len, enc["labels"]))
        pad = self.tok.pad_token_id
        return {"input_ids": torch.tensor([x + [pad] * (n - len(x)) for x in enc["input_ids"]]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in enc["input_ids"]]),
                "labels": torch.tensor([y + [-100] * (m - len(y)) for y in enc["labels"]])}

    @torch.no_grad()
    def translate(self, sents: list[str], s: str, t: str, batch: int = 32) -> list[str]:
        self.net.eval()
        out = []
        for i in range(0, len(sents), batch):
            chunk = sents[i:i + batch]
            with torch.autocast("cuda", dtype=torch.float16):
                if self.kind == "hy":
                    self.tok.padding_side = "left"
                    enc = self.tok([self.prompt(s, t, x) for x in chunk], return_tensors="pt", padding=True,
                                   add_special_tokens=False, return_token_type_ids=False).to(self.device)
                    ids = self.net.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=self.tok.pad_token_id, use_cache=True)
                    out += self.tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    self.tok.padding_side = "right"
                else:
                    if self.kind == "nllb":
                        self.tok.src_lang = LANGS[s][0]
                    enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=200).to(self.device)
                    kw = {"forced_bos_token_id": self.tok.convert_tokens_to_ids(LANGS[t][0])} if self.kind == "nllb" else {}
                    ids = self.net.generate(**enc, max_new_tokens=200, num_beams=1, use_cache=True, **kw)
                    out += self.tok.batch_decode(ids, skip_special_tokens=True)
        self.net.train()
        return [x.strip() for x in out]


def validate(model: Model, flores: Path, directions, n: int, dev: dict | None = None) -> dict:
    """chrF++ per direction on FLORES dev and, given `dev` ({pair: [(a, b)]}), on the conversational dev
    set; "score" (the mean of the two means) chooses the best checkpoint."""
    import sacrebleu
    res, conv = {}, {}
    for s, t in directions:
        src = (flores / "dev" / f"{LANGS[s][0]}.dev").read_text(encoding="utf-8").splitlines()[:n]
        ref = (flores / "dev" / f"{LANGS[t][0]}.dev").read_text(encoding="utf-8").splitlines()[:n]
        res[f"{s}-{t}"] = round(sacrebleu.corpus_chrf(model.translate(src, s, t), [ref], word_order=2).score, 2)
        if dev:
            pair = f"{s}-{t}" if f"{s}-{t}" in dev else f"{t}-{s}"
            rows = dev[pair][:n] if pair == f"{s}-{t}" else [(b, a) for a, b in dev[pair][:n]]
            hyp = model.translate([a for a, _ in rows], s, t)
            conv[f"{s}-{t}"] = round(sacrebleu.corpus_chrf(hyp, [[b for _, b in rows]], word_order=2).score, 2)
    out = {"flores": res, "mean": round(sum(res.values()) / len(res), 2)}
    if conv:
        out["conv"] = conv
        out["conv_mean"] = round(sum(conv.values()) / len(conv), 2)
    out["score"] = round((out["mean"] + out.get("conv_mean", out["mean"])) / 2, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=("nllb", "marian", "hy"), required=True)
    ap.add_argument("--base", required=True, help="HF repo or local folder")
    ap.add_argument("--data", required=True, help="mt_data.py output folder")
    ap.add_argument("--flores", default="/mnt/pasindu_drive/semface_audio/mt/flores200_dataset")
    ap.add_argument("--run", required=True)
    ap.add_argument("--directions", nargs="+", default=[f"{s}-{t}" for s in LANGS for t in LANGS if s != t])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16, help="sentences per micro-batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--per-pair", type=int, default=2_000_000, help="training pairs read per language pair")
    ap.add_argument("--holdout", type=int, default=2000)
    ap.add_argument("--dev", type=int, default=500, help="conversational dev pairs per pair (after the test lines)")
    ap.add_argument("--kd", nargs="*", default=[], help="mt_distill.py output folders (teacher translations)")
    ap.add_argument("--kd-frac", type=float, default=0.5, help="share of training examples taken from --kd")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep-only-best", action="store_true", help="at the end delete last/ and opt.pt, store best/ in fp16")
    ap.add_argument("--write-holdout", action="store_true", help="only write conv_<pair>.tsv test sets and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run, data = Path(args.run), Path(args.data)
    run.mkdir(parents=True, exist_ok=True)
    if args.write_holdout:
        for pair in PAIRS:
            _, test, _ = read_pair(data, pair, args.holdout, 1)
            (data / f"conv_{pair}.tsv").write_text("".join(f"{a}\t{b}\n" for a, b in test), encoding="utf-8")
            print(f"conv_{pair}.tsv: {len(test)} pairs")
        return
    directions = [tuple(d.split("-")) for d in args.directions]
    torch.manual_seed(args.seed)
    ckpt = run / "last"
    model = Model(args.kind, str(ckpt) if args.resume and ckpt.is_dir() else args.base, "cuda")
    frozen = model.freeze_embeddings()
    model.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.net.enable_input_require_grads()   # frozen embeddings: checkpointed blocks still need a grad path
    model.net.config.use_cache = False
    model.net.train()
    from transformers.optimization import Adafactor
    params = [p for p in model.net.parameters() if p.requires_grad]
    opt = Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False, clip_threshold=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / args.warmup) *
                                              max(0.1, 1 - k / args.steps))
    scaler = torch.amp.GradScaler("cuda")
    step, best = 0, -1.0
    state = run / "state.json"
    if args.resume and state.is_file():
        st = json.loads(state.read_text())
        step, best = st["step"], st.get("best", -1.0)
        if (run / "opt.pt").is_file():
            opt.load_state_dict(torch.load(run / "opt.pt", map_location="cuda"))
        for _ in range(step):
            sched.step()
        print(f"resumed at step {step}", flush=True)
    print(f"{args.kind} {args.base}: {sum(p.numel() for p in params) / 1e6:.0f} M trained, "
          f"{frozen / 1e6:.0f} M frozen (embeddings)", flush=True)
    examples = Examples(data, directions, args.holdout, args.per_pair, args.seed + step, args.dev,
                        [Path(k) for k in args.kd], args.kd_frac)
    stream = iter(examples)
    log = open(run / "log.csv", "a")
    if step == 0:
        log.write("step,loss,lr,sec,val_flores,val_conv,val_score\n")
        v = validate(model, Path(args.flores), directions, args.val_n, examples.dev)
        print(f"step 0 (base model) dev chrF++ {json.dumps(v)}", flush=True)
        log.write(f"0,,,,{v['mean']},{v.get('conv_mean', '')},{v['score']}\n")
        best = v["score"]   # the fine-tune has to beat the base model to be saved as best/
    t0, losses = time.time(), []
    while step < args.steps:
        for _ in range(args.accum):
            rows = list(itertools.islice(stream, args.batch))
            b = {k: v.to("cuda") for k, v in model.batch(rows, args.max_len).items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model.net(**b).loss / args.accum
            scaler.scale(loss).backward()
            losses.append(loss.item() * args.accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % 100 == 0:
            ml = sum(losses) / len(losses)
            print(f"step {step:6d}  loss {ml:.4f}  lr {sched.get_last_lr()[0]:.2e}  {(time.time() - t0) / 100:.2f} s/step  "
                  f"vram {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            log.write(f"{step},{ml:.4f},{sched.get_last_lr()[0]:.3e},{(time.time() - t0) / 100:.3f},\n")
            log.flush()
            t0, losses = time.time(), []
        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, Path(args.flores), directions, args.val_n, examples.dev)
            print(f"step {step} dev chrF++ {json.dumps(v)}", flush=True)
            log.write(f"{step},,,,{v['mean']},{v.get('conv_mean', '')},{v['score']}\n")
            log.flush()
            if v["score"] > best:
                best = v["score"]
                import shutil
                if (run / "best").exists():
                    shutil.rmtree(run / "best")
                model.net.save_pretrained(run / "best", safe_serialization=True)
                model.tok.save_pretrained(run / "best")
                (run / "best" / "val.json").write_text(json.dumps({"step": step, **v}, indent=1))
                print(f"  new best {best} -> {run / 'best'}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            model.net.save_pretrained(run / "last.tmp", safe_serialization=True)
            model.tok.save_pretrained(run / "last.tmp")
            torch.save(opt.state_dict(), run / "opt.pt")
            if ckpt.exists():
                import shutil
                shutil.rmtree(ckpt)
            (run / "last.tmp").rename(ckpt)
            state.write_text(json.dumps({"step": step, "base": args.base, "kind": args.kind, "best": best}))
    if args.keep_only_best:   # for runs whose output is downloaded (Kaggle): best/ only, in float16
        import shutil
        from safetensors.torch import load_file, save_file
        shutil.rmtree(ckpt, ignore_errors=True)
        (run / "opt.pt").unlink(missing_ok=True)
        for f in (run / "best").glob("*.safetensors"):
            sd = load_file(str(f))
            save_file({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, str(f), metadata={"format": "pt"})
    print("done", flush=True)


if __name__ == "__main__":
    main()
