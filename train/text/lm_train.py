"""Idea C: language-model arithmetic coding of text (captions, transcripts, chat) - how many bits per character?

An arithmetic coder spends -log2 p(symbol) bits, so the better a model predicts the next byte, the fewer
bits a text costs (Shannon: English carries about 1 bit per character). This trains small byte-level models
we could run on both ends of a call (a GRU and a tiny transformer, English + Spanish + French, one language
byte up front), and compares the bits per character of each line, coded on its own, with:

    utf8      8 bits a byte, as sent today
    huffman   static per-language byte Huffman code (+ end of line)
    zlib      raw deflate of the line, level 9; and with a 32 KB preset dictionary of training text
    brotli    quality 11 (it has a built-in dictionary of common words)
    ours      -log2 p of every byte and the end-of-line symbol, line by line (state reset), and with the
              previous lines of the conversation as context
    llm       Qwen2.5-0.5B, as a large-model bound (not deterministic enough to code with across machines)

Data: OpenSubtitles 2018 monolingual (OPUS), streamed: the first lines train, the next ones validate and
test. FLEURS test sentences (read Wikipedia text) are a second, out-of-domain test.

    python -m train.text.lm_train --out /kaggle/working/lm --train-lines 2000000
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import math
import os
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np

LANGS = ("en", "es", "fr")
OPUS = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/{}.txt.gz"
FLEURS = {"en": "en_us", "es": "es_419", "fr": "fr_fr"}
EOS, LANG0 = 256, 257                       # byte tokens 0-255, end of line, then one token per language
VOCAB = LANG0 + len(LANGS)


# ── data ─────────────────────────────────────────────────────────────────────

def stream_lines(lang: str, n: int, max_chars: int = 200) -> list[str]:
    out, last = [], None
    with urllib.request.urlopen(OPUS.format(lang), timeout=120) as resp, gzip.GzipFile(fileobj=resp) as gz:
        for raw in gz:
            line = raw.decode("utf-8", "replace").strip()
            if not line or len(line) > max_chars or line == last:
                continue
            out.append(line)
            last = line
            if len(out) >= n:
                break
    return out


def fleurs_lines(lang: str, n: int) -> list[str]:
    import csv
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/{FLEURS[lang]}/test.tsv", repo_type="dataset")
    seen, rows = set(), []
    with open(tsv, encoding="utf-8", newline="") as f:
        for c in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(c) >= 3 and c[2].strip() not in seen:
                seen.add(c[2].strip())
                rows.append(c[2].strip())
    return rows[:n]


def load_data(args) -> dict:
    cache = Path(os.environ.get("LM_DATA_CACHE", "/tmp/lm_data.json"))     # not in the output folder (~300 MB)
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    data = {}
    for lang in LANGS:
        t0 = time.time()
        lines = stream_lines(lang, args.train_lines + args.val_lines + args.test_lines)
        a, b = args.train_lines, args.train_lines + args.val_lines
        data[lang] = {"train": lines[:a], "val": lines[a:b], "test": lines[b:], "fleurs": fleurs_lines(lang, args.test_lines)}
        print(f"{lang}: {len(lines)} lines in {time.time() - t0:.0f} s", flush=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def encode_line(line: str, lang: str) -> list[int]:
    return [LANG0 + LANGS.index(lang), *line.encode("utf-8"), EOS]


def batches(data, split, seq, batch, rng):
    """Random windows of `seq + 1` tokens from the languages' lines laid end to end."""
    streams = []
    for lang in LANGS:          # the same tokens as encode_line, built without a Python loop over bytes
        arr = np.frombuffer(("\n".join(data[lang][split]) + "\n").encode("utf-8"), dtype=np.uint8).astype(np.int16)
        ends = np.flatnonzero(arr == 10)
        arr[ends] = EOS
        toks = np.insert(arr, np.concatenate([[0], ends[:-1] + 1]), LANG0 + LANGS.index(lang))
        streams.append(toks)
    while True:
        xs = []
        for _ in range(batch):
            s = streams[rng.integers(len(streams))]
            i = rng.integers(0, len(s) - seq - 1)
            xs.append(s[i:i + seq + 1])
        yield np.stack(xs).astype(np.int64)


# ── models ───────────────────────────────────────────────────────────────────

def parse_arch(arch: str) -> tuple[str, int, int]:
    """"gru" / "tx" (the first run's sizes) or "kind:DxL", e.g. "tx:512x8" = width 512, 8 layers."""
    kind, _, size = arch.partition(":")
    d, layers = (int(v) for v in size.split("x")) if size else ((512, 2) if kind == "gru" else (256, 4))
    return kind, d, layers


def make_model(arch: str, ctx: int = 512):
    import torch
    nn = torch.nn

    class GRULM(nn.Module):
        def __init__(self, d=512, layers=2):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, d)
            self.rnn = nn.GRU(d, d, layers, batch_first=True)
            self.out = nn.Linear(d, VOCAB)

        def forward(self, x, h=None):
            y, h = self.rnn(self.emb(x), h)
            return self.out(y), h

    class TinyTX(nn.Module):
        def __init__(self, d=256, layers=4, heads=4, ctx=512):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, d)
            self.pos = nn.Embedding(ctx, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.out = nn.Linear(d, VOCAB)

        def forward(self, x, h=None):
            n = x.shape[1]
            mask = torch.triu(torch.full((n, n), float("-inf"), device=x.device), 1)
            y = self.body(self.emb(x) + self.pos(torch.arange(n, device=x.device)), mask=mask, is_causal=True)
            return self.out(self.norm(y)), None

    kind, d, layers = parse_arch(arch)
    if kind == "gru":
        return GRULM(d, layers)
    return TinyTX(d, layers, max(4, d // 64), ctx)


def train(arch: str, data: dict, args) -> "object":
    import torch
    dev = "cuda"
    torch.manual_seed(0)
    model = make_model(arch, args.seq).to(dev)
    model.ctx = args.seq
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    gen, vgen = batches(data, "train", args.seq, args.batch, rng), batches(data, "val", args.seq, 64, np.random.default_rng(1))
    scaler = torch.amp.GradScaler()
    t0, log = time.time(), []
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 500) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        x = torch.from_numpy(next(gen)).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x[:, :-1])
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 1000 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                v = torch.from_numpy(next(vgen)).to(dev)
                vl, _ = model(v[:, :-1])
                vloss = float(torch.nn.functional.cross_entropy(vl.float().reshape(-1, VOCAB), v[:, 1:].reshape(-1)))
            model.train()
            row = {"step": step, "train_bits": float(loss) / math.log(2), "val_bits_per_token": vloss / math.log(2),
                   "min": round((time.time() - t0) / 60, 1)}
            log.append(row)
            print(arch, json.dumps(row), flush=True)
    torch.save({"arch": arch, "seq": args.seq, "state": model.state_dict(), "params": n_params, "log": log},
               Path(args.out) / f"lm_{arch.replace(':', '_')}.pt")
    model.n_params = n_params
    return model.eval()


# ── scoring ──────────────────────────────────────────────────────────────────

def model_bits(model, lines: list[str], lang: str, history: bool) -> float:
    """Total bits of the lines (bytes + end of line), each coded on its own, or after the previous lines.

    The history is cut to the window the model was trained on (`model.ctx` tokens): the first run scored the
    transformer with 512 tokens after training it on 256, and its untrained positions gave 5.4-5.9 bits/char."""
    import torch
    dev = next(model.parameters()).device
    window = getattr(model, "ctx", 256)
    total, ctx = 0.0, []
    with torch.no_grad():
        for line in lines:
            toks = encode_line(line, lang)
            seq = (ctx + toks) if history else toks
            seq = seq[-window:]
            x = torch.tensor(seq, device=dev)[None]
            logits, _ = model(x[:, :-1])
            logp = torch.log_softmax(logits.float(), -1)[0]
            n = len(toks) - 1                                   # the language token is given, not coded
            tgt = x[0, 1:]
            total += float(-logp[-n:].gather(1, tgt[-n:, None]).sum()) / math.log(2)
            ctx = (ctx + toks)[-window:]
    return total


def huffman_lengths(freq: dict) -> dict:
    heap = [(f, i, (s,)) for i, (s, f) in enumerate(freq.items())]
    heapq.heapify(heap)
    length = {s: 0 for s in freq}
    k = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        for s in a + b:
            length[s] += 1
        heapq.heappush(heap, (f1 + f2, k, a + b))
        k += 1
    return length


def llm_bits(lines: list[str]) -> float:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float16).cuda().eval()
    total = 0.0
    with torch.no_grad():
        for line in lines:
            ids = tok(line + "\n")["input_ids"]
            x = torch.tensor([[tok.eos_token_id or 0] + ids], device="cuda")   # a start symbol, as for ours
            logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
            total += float(-logp.gather(1, x[0, 1:, None]).sum()) / math.log(2)
    return total


def score(models: dict, data: dict, args) -> dict:
    try:
        import brotli
    except ImportError:
        brotli = None
    res = {}
    for lang in LANGS:
        train_bytes = "\n".join(data[lang]["train"][:200000]).encode("utf-8")
        freq = {b: 1 for b in range(256)}
        freq[EOS] = 1
        for line in data[lang]["train"][:200000]:
            for b in line.encode("utf-8"):
                freq[b] += 1
            freq[EOS] += 1
        hl = huffman_lengths(freq)
        zdict = train_bytes[-32768:]
        for split in ("test", "fleurs"):
            lines = data[lang][split][:args.test_lines]
            chars = sum(len(s) for s in lines)
            r = {"lines": len(lines), "chars": chars, "utf8": 8 * sum(len(s.encode("utf-8")) for s in lines) / chars}
            r["huffman"] = sum(sum(hl[b] for b in s.encode("utf-8")) + hl[EOS] for s in lines) / chars

            def deflate(s, zd=None):
                c = zlib.compressobj(9, zlib.DEFLATED, -15, zdict=zd) if zd else zlib.compressobj(9, zlib.DEFLATED, -15)
                return len(c.compress(s.encode("utf-8")) + c.flush())
            r["zlib"] = 8 * sum(deflate(s) for s in lines) / chars
            r["zlib_dict"] = 8 * sum(deflate(s, zdict) for s in lines) / chars
            if brotli is not None:
                r["brotli"] = 8 * sum(len(brotli.compress(s.encode("utf-8"), quality=11)) for s in lines) / chars
            for arch, m in models.items():
                r[f"{arch}_line"] = model_bits(m, lines, lang, history=False) / chars
                if split == "test":
                    r[f"{arch}_history"] = model_bits(m, lines, lang, history=True) / chars
            if args.llm:
                r["llm_qwen0.5b_line"] = llm_bits(lines) / chars
            res.setdefault(lang, {})[split] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
            print(lang, split, json.dumps(res[lang][split]), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/text_lm")
    ap.add_argument("--train-lines", type=int, default=2_000_000)
    ap.add_argument("--val-lines", type=int, default=20_000)
    ap.add_argument("--test-lines", type=int, default=2_000)
    ap.add_argument("--archs", nargs="+", default=["gru", "tx"])
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--llm", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    data = load_data(args)
    models = {}
    for arch in args.archs:
        models[arch] = train(arch, data, args)
    res = score(models, data, args)
    res["_models"] = {a: {"params": int(m.n_params), "seq": args.seq, "steps": args.steps} for a, m in models.items()}
    (Path(args.out) / "summary.json").write_text(json.dumps(res, indent=2))
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
