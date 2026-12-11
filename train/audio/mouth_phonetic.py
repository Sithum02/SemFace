"""Does a mouth driver articulate Spanish and French? The relay drives the avatar's mouth from translated es/fr speech,
but the a2m model learned from English video (HDTF) and no tracked es/fr talking-face set is at hand. A phonetic check
instead: align each utterance's letters to its audio (torchaudio MMS_FA, a multilingual aligner), then measure on the
driver's 25 fps output three contrasts that every one of these languages makes, each as Cohen's d (positive = the
expected direction), with a 95 % bootstrap interval over utterances:

  closure   lips shut on p, b, m (es: also v) before a vowel/r/l   vs  the open vowel a      (lip opening lower)
  rounding  rounded vowels (es o u; fr o u ou; en oo, w)           vs  spread i (es: also e) (pucker + funnel higher)
  opening   a                                                      vs  spread i (es: also e) (jawOpen higher)

Lip opening = jawOpen - mouthClose + mean(mouthLowerDown, mouthUpperUp). Letters stand in for phonemes, so the
classes are approximate (English spelling most of all). On English HDTF test clips the same contrasts are measured on
the tracked real mouth as well (the webcam-code track the model is trained on), which checks the measure: a good
driver reproduces the real mouth's d. Sources:

  --hdtf N          HDTF test clips (English), transcribed with faster-whisper: real mouth + drivers
  --fleurs N        N FLEURS test sentences that exist in en, es and fr, natural recordings: drivers
  --tts DIR         TTS outputs DIR/<lang>/<fleurs id>.wav (e.g. ~/semface_data/audio/tts_rate.py): drivers

    python -m train.audio.mouth_phonetic --drivers a2m lam null --a2m weights/mouth/a2m.pt \
        --hdtf 54 --fleurs 100 --tts outputs/audio/tts_rate/xvector --out outputs/audio/mouth_phonetic

Writes <out>/summary.json: per source/language/track, d and its interval per contrast, token counts.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.audio.mouth_eval import PREP, run_driver, test_clips  # noqa: E402

FLEURS = Path("/mnt/pasindu_drive/semface_audio/fleurs")
LANGS = ("en", "es", "fr")
VOWELS = set("aeiouy")
CONTRASTS = {"closure": ("open", "bilabial", "lip"), "rounding": ("round", "spread", "round"),
             "opening": ("open", "spread", "jaw")}  # (higher class, lower class, feature)
WINDOW = 1  # frames either side of a letter's centre frame (3 x 40 ms)


def normalise(text: str) -> list[str]:
    """Lower-case words of a-z and apostrophes (accents dropped: MMS_FA's alphabet)."""
    t = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe").replace("æ", "ae"))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = "".join(c if ("a" <= c <= "z" or c == "'") else " " for c in t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def letter_classes(word: str, lang: str) -> dict[int, str]:
    """Index -> class for the letters whose sound is clear enough from spelling."""
    out = {}
    for j, ch in enumerate(word):
        prev = word[j - 1] if j else ""
        nxt = word[j + 1] if j + 1 < len(word) else ""
        if ch in "pbm" or (lang == "es" and ch == "v"):
            if nxt and (nxt in VOWELS or nxt in "rl") and not (ch == "p" and nxt == "h"):
                out[j] = "bilabial"
        elif ch == "a":
            if nxt not in ("u", "i", "y", "w") and not (lang == "fr" and nxt in ("n", "m")):
                out[j] = "open"
        elif ch == "i":
            if prev not in ("a", "e", "o", "u") and not (lang == "fr" and nxt in ("n", "m")):
                out[j] = "spread"
        elif ch == "e" and lang == "es":
            out[j] = "spread"
        elif ch == "o":
            if lang == "es" or (lang == "fr" and nxt not in ("i", "n", "m")) or (lang == "en" and nxt == "o"):
                out[j] = "round"
        elif ch == "u":
            if lang in ("es", "fr") and prev not in ("q", "g"):
                out[j] = "round"
        elif ch == "w" and lang == "en" and nxt in VOWELS:
            out[j] = "round"
    return out


def features(track: np.ndarray, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    ix = {n: i for i, n in enumerate(names)}
    g = lambda *ns: np.mean([track[:, ix[n]] for n in ns], 0)  # noqa: E731
    return {"lip": g("jawOpen") - g("mouthClose") + g("mouthLowerDownLeft", "mouthLowerDownRight",
                                                      "mouthUpperUpLeft", "mouthUpperUpRight"),
            "round": g("mouthPucker") + g("mouthFunnel"), "jaw": g("jawOpen")}


class Aligner:
    def __init__(self, device: str):
        import torch
        import torchaudio
        self.torch = torch
        b = torchaudio.pipelines.MMS_FA
        self.model = b.get_model(with_star=False).to(device).eval()
        self.tokenizer, self.aligner, self.device = b.get_tokenizer(), b.get_aligner(), device
        self.alphabet = set(b.get_dict(star=None))

    def __call__(self, w16: np.ndarray, words: list[str]) -> list[tuple[str, list[tuple[float, float]]]]:
        """[(word, [(start_s, end_s) per letter])]; words with letters outside the alphabet are dropped."""
        words = ["".join(c for c in w if c in self.alphabet) for w in words]
        words = [w for w in words if w]
        if not words or len(w16) < 1600:
            return []
        torch = self.torch
        x = torch.from_numpy(w16.astype(np.float32))[None].to(self.device)
        with torch.inference_mode():
            em, _ = self.model(x)
            if em.shape[1] < sum(map(len, words)) + len(words):
                return []
            spans = self.aligner(em[0], self.tokenizer(words))
        sec = len(w16) / 16000 / em.shape[1]
        return [(w, [(s.start * sec, s.end * sec) for s in sp]) for w, sp in zip(words, spans)]


def tokens(aligned, lang: str, offset_s: float = 0.0) -> list[tuple[str, float]]:
    """(class, centre time) for each classified letter."""
    out = []
    for word, spans in aligned:
        for j, cls in letter_classes(word, lang).items():
            if j < len(spans):
                a, b = spans[j]
                out.append((cls, offset_s + (a + b) / 2))
    return out


def sample(feats: dict[str, np.ndarray], toks: list[tuple[str, float]]) -> list[dict]:
    n = len(next(iter(feats.values())))
    rows = []
    for cls, t in toks:
        k = int(t / 0.04)
        lo, hi = max(0, k - WINDOW), min(n, k + WINDOW + 1)
        if lo >= hi:
            continue
        vals = {f: float(np.nanmean(v[lo:hi])) for f, v in feats.items()}
        if all(np.isfinite(list(vals.values()))):
            rows.append({"cls": cls, **vals})
    return rows


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 1e-9 else float("nan")


def contrasts(utts: list[list[dict]], boot: int = 300, seed: int = 0) -> dict:
    """Cohen's d per contrast over all tokens, with a bootstrap over utterances."""
    def ds(sel):
        rows = [r for u in sel for r in u]
        out = {}
        for name, (hi, lo, f) in CONTRASTS.items():
            a = np.array([r[f] for r in rows if r["cls"] == hi])
            b = np.array([r[f] for r in rows if r["cls"] == lo])
            out[name] = cohen_d(a, b)
        return out
    res = {k: {"d": round(v, 3)} for k, v in ds(utts).items()}
    rng = np.random.default_rng(seed)
    bs = [ds([utts[i] for i in rng.integers(0, len(utts), len(utts))]) for _ in range(boot)]
    for k in res:
        v = np.array([b[k] for b in bs])
        v = v[np.isfinite(v)]
        if len(v):
            res[k]["ci"] = [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    rows = [r for u in utts for r in u]
    res["tokens"] = {c: sum(r["cls"] == c for r in rows) for c in ("bilabial", "open", "round", "spread")}
    res["utterances"] = len(utts)
    return res


def resample(w: np.ndarray, sr: int, to: int) -> np.ndarray:
    from scipy.signal import resample_poly
    if sr == to:
        return w.astype(np.float32)
    g = gcd(sr, to)
    return resample_poly(w, to // g, sr // g).astype(np.float32)


def fleurs_rows(lang: str) -> dict[int, list[dict]]:
    by: dict[int, list[dict]] = {}
    for line in open(FLEURS / f"{lang}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(r["id"], []).append(r)
    return by


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drivers", nargs="+", default=["a2m"], choices=("a2m", "lam", "null"))
    ap.add_argument("--a2m", default="weights/mouth/a2m.pt")
    ap.add_argument("--lam-dir", default="third_party/LAM_Audio2Expression")
    ap.add_argument("--hdtf", type=int, default=0, help="number of HDTF test clips (0 = none)")
    ap.add_argument("--fleurs", type=int, default=0, help="FLEURS sentences per language (0 = none)")
    ap.add_argument("--tts", default=None, help="folder of TTS outputs <lang>/<fleurs id>.wav")
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--whisper", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--out", default="outputs/audio/mouth_phonetic")
    args = ap.parse_args()

    import soundfile as sf

    from semface.code import FLAG_NO_FACE
    from semface.code.calibration import NeutralCalibration
    from semface.code.channels import MOUTH_ARTICULATION
    from semface.server.mouth import MouthFactory

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    align = Aligner(args.device)
    # (source, lang) -> list of utterances: (16 kHz audio, tokens, real-mouth track or None)
    sets: dict[tuple[str, str], list] = {}

    if args.hdtf:
        from faster_whisper import WhisperModel
        asr = WhisperModel(args.whisper, device="cuda", device_index=int(args.device.split(":")[-1]),
                           compute_type="float16")
        utts = []
        for c in test_clips(Path(args.prep), "test")[:args.hdtf]:
            w, sr = sf.read(str(c / "audio16k.wav"), dtype="float32")
            w = resample(w if w.ndim == 1 else w.mean(1), sr, 16000)
            segs, _ = asr.transcribe(w, language="en", beam_size=1, vad_filter=False)
            toks = []
            for s in segs:
                a, b = max(0.0, s.start - 0.3), min(len(w) / 16000, s.end + 0.3)
                toks += tokens(align(w[int(a * 16000):int(b * 16000)], normalise(s.text)), "en", a)
            z = np.load(c / "codes.npz", allow_pickle=True)
            names = [str(n) for n in z["channels"]]
            real = NeutralCalibration(z["neutral"]).apply(z["blend"])[:, [names.index(n) for n in MOUTH_ARTICULATION]]
            real = real.astype(np.float32)
            real[(z["flags"] & FLAG_NO_FACE) != 0] = np.nan
            utts.append((w, toks, real))
            print(f"hdtf {c.name}: {len(toks)} tokens", flush=True)
        sets[("hdtf", "en")] = utts
        del asr

    if args.fleurs or args.tts:
        data = {l: fleurs_rows(l) for l in LANGS}
        common = [i for i in data["en"] if all(i in data[l] for l in LANGS)]
    if args.fleurs:
        for lang in LANGS:
            utts = []
            for i in common[:args.fleurs]:
                r = data[lang][i][0]
                w, sr = sf.read(r["path"], dtype="float32")
                w = resample(w if w.ndim == 1 else w.mean(1), sr, 16000)
                utts.append((w, tokens(align(w, normalise(r["text"])), lang), None))
            sets[("fleurs", lang)] = utts
            print(f"fleurs {lang}: {len(utts)} utterances, {sum(len(u[1]) for u in utts)} tokens", flush=True)
    if args.tts:
        for lang in LANGS:
            utts = []
            for f in sorted((Path(args.tts) / lang).glob("*.wav")):
                i = int(f.stem)
                if i not in data[lang]:
                    continue
                w, sr = sf.read(str(f), dtype="float32")
                w = resample(w if w.ndim == 1 else w.mean(1), sr, 16000)
                utts.append((w, tokens(align(w, normalise(data[lang][i][0]["text"])), lang), None))
            sets[("tts", lang)] = utts
            print(f"tts {lang}: {len(utts)} utterances, {sum(len(u[1]) for u in utts)} tokens", flush=True)
    del align

    summary: dict = {}
    for (src, lang), utts in sets.items():
        if utts and utts[0][2] is not None:
            rows = [sample(features(real, MOUTH_ARTICULATION), toks) for _, toks, real in utts]
            summary[f"{src}/{lang}/real"] = contrasts(rows)
            print(src, lang, "real", json.dumps(summary[f"{src}/{lang}/real"]), flush=True)
    for kind in args.drivers:
        factory = MouthFactory(kind, lam_dir=args.lam_dir, device=args.device, a2m_path=args.a2m)
        factory.load()
        if factory.failed:
            print(f"{kind} did not load; skipped", flush=True)
            continue
        for (src, lang), utts in sets.items():
            rows = []
            for w, toks, real in utts:
                n = len(real) if real is not None else int(np.ceil(len(w) / 640))
                track = run_driver(factory(), resample(w, 16000, 24000), n)
                rows.append(sample(features(track, MOUTH_ARTICULATION), toks))
            summary[f"{src}/{lang}/{kind}"] = contrasts(rows)
            print(src, lang, kind, json.dumps(summary[f"{src}/{lang}/{kind}"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
