"""How should the relay speed the translated voice up? Phase vocoder (today) against WSOLA, at the same rates.

25 Dec: every clip the relay's stretcher (librosa phase vocoder, semface/server/audio.py) had sped up scored UTMOS
~1.3 against 4.4 for the original, already at 1.2x (tools/clone_ab.py stretch), and the relay speeds nearly every
clause up. This checks whether that is the method or the rate: the same clips through
    pv       librosa.effects.time_stretch (whole clip), also at rate 1.0
    relay    semface.server.audio.PhaseVocoderStretcher (the relay's streaming form of pv until 26 Dec, 0.64 s pieces)
    wsola    audiotsm WSOLA (waveform-similarity overlap-add: keeps whole pitch periods, made for speech), also 1.0
scored with UTMOS, speaker similarity (ECAPA) to the unstretched clip, and Whisper WER.

    python tools/stretch_check.py make  --src outputs/audio/clone_ab/icl30 --lang es --n 48   # .venv
    python tools/stretch_check.py asr                                                          # .venv
    python tools/stretch_check.py score                                                        # .venv-audio
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VARIANTS = [("orig", 1.0), ("pv", 1.0), ("pv", 1.3), ("relay", 1.3), ("wsola", 1.0), ("wsola", 1.2), ("wsola", 1.3),
            ("wsola", 1.4), ("wsola", 1.5)]


def wsola(wav, rate: float, sr: int):
    import numpy as np
    from audiotsm import wsola as make
    from audiotsm.io.array import ArrayReader, ArrayWriter
    frame = int(round(0.040 * sr))                       # 40 ms frames, half overlap, 10 ms search either way
    reader, writer = ArrayReader(wav[None, :].astype(np.float32)), ArrayWriter(channels=1)
    make(channels=1, speed=rate, frame_length=frame, synthesis_hop=frame // 2, tolerance=int(0.010 * sr)).run(reader, writer)
    return writer.data[0].astype(np.float32)


def make(args) -> None:
    import numpy as np
    import soundfile as sf
    from semface.server.audio import PhaseVocoderStretcher, _stretch
    src = Path(args.src)
    rows = [r for r in json.loads((src / "rows.json").read_text(encoding="utf-8")) if r["lang"] == args.lang]
    rows = rows[:: max(1, len(rows) // args.n)][: args.n]
    out = Path(args.out)
    for name, rate in VARIANTS:
        d = out / f"{name}_{rate:g}"
        d.mkdir(parents=True, exist_ok=True)
        for r in rows:
            wav, sr = sf.read(src / r["wav"], dtype="float32")
            if name == "orig":
                y = wav
            elif name == "pv":
                y = _stretch(wav, rate)
            elif name == "relay":
                st, piece = PhaseVocoderStretcher(rate), int(0.64 * sr)
                parts = [st.push(wav[i:i + piece]) for i in range(0, len(wav), piece)] + [st.flush()]
                y = np.concatenate([p for p in parts if p is not None and len(p)])
            else:
                y = wsola(wav, rate, sr)
            sf.write(d / Path(r["wav"]).name, y, sr)
    (out / "rows.json").write_text(json.dumps([{**r, "name": Path(r["wav"]).name} for r in rows], ensure_ascii=False,
                                              indent=1), encoding="utf-8")
    print(f"{len(rows)} clips x {len(VARIANTS)} variants -> {out}", flush=True)


def asr(args) -> None:
    from faster_whisper import WhisperModel
    out = Path(args.out)
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    w = WhisperModel("Systran/faster-whisper-large-v3", device="cuda", compute_type="float16")
    hyps = {}
    for name, rate in VARIANTS:
        d = out / f"{name}_{rate:g}"
        hyps[d.name] = [" ".join(s.text.strip() for s in w.transcribe(str(d / r["name"]), language=r["lang"],
                                                                       beam_size=5)[0]) for r in rows]
        print(d.name, "transcribed", flush=True)
    (out / "asr.json").write_text(json.dumps(hyps, ensure_ascii=False, indent=1), encoding="utf-8")


def score(args) -> None:
    import jiwer
    import numpy as np
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier
    from train.audio.tts_bench import normalize
    out = Path(args.out)
    rows = json.loads((out / "rows.json").read_text(encoding="utf-8"))
    hyps = json.loads((out / "asr.json").read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                           savedir=str(out / "_ecapa"))

    def load16(path):
        w, sr = torchaudio.load(str(path))
        return torchaudio.functional.resample(w.mean(0), sr, 16000)

    @torch.no_grad()
    def emb(path):
        return torch.nn.functional.normalize(ecapa.encode_batch(load16(path)[None].to(dev)).flatten(), dim=0)

    orig = {r["name"]: emb(out / "orig_1" / r["name"]) for r in rows}
    table = {}
    for name, rate in VARIANTS:
        d = out / f"{name}_{rate:g}"
        with torch.no_grad():
            m = [float(mos(load16(d / r["name"])[None].to(dev), 16000)) for r in rows]
        sim = [float(emb(d / r["name"]) @ orig[r["name"]]) for r in rows]
        wer = jiwer.wer([normalize(r["text"]) for r in rows], [normalize(h) for h in hyps[d.name]])
        table[d.name] = {"utmos": round(float(np.mean(m)), 3), "ecapa_to_orig": round(float(np.mean(sim)), 4),
                         "wer": round(100 * wer, 2)}
        print(d.name, json.dumps(table[d.name]), flush=True)
    (out / "summary.json").write_text(json.dumps(table, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("make", "asr", "score"))
    ap.add_argument("--src", default=str(ROOT / "outputs" / "audio" / "clone_ab" / "icl30"))
    ap.add_argument("--lang", default="es")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "audio" / "stretch_check"))
    args = ap.parse_args(argv)
    {"make": make, "asr": asr, "score": score}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
