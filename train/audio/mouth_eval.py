"""How well do the relay's mouth drivers follow a real mouth? Audio in, the 22 articulation channels out, against the
blendshapes MediaPipe tracked on the same video, on the HDTF test people (public; 54 clips, 32 identities).

The relay drives the avatar's mouth from the translated speech (semface/server/mouth.py): "null" opens the jaw with
loudness, "lam" is LAM_Audio2Expression (wav2vec2 -> 52 ARKit blendshapes), "a2m" our own model
(train/audio/mouth_train.py). Here each driver gets each clip's original audio exactly as the relay feeds it (24 kHz,
20 ms pieces) and its 25 fps output is compared with the tracked blendshapes of the same frames: Pearson r per channel
(also at the best lag within +-320 ms, to see any offset) and mean absolute error over the articulation channels,
against the raw tracked blendshapes and (cal_*) against what the sender's webcam code would carry: smoothed and
relative to the clip's neutral face, the space the receiver merges the mouth into.

    python -m train.audio.mouth_eval --drivers null lam a2m --a2m outputs/audio/a2m/w2v2/best.pt

Writes <out>/summary.json (and <out>/<driver>.json per clip).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREP = Path.home() / "semface_data" / "hdtf" / "prep"
MAX_LAG = 8  # frames (40 ms each)
GROUPS = {  # channels reported on their own or as left/right means
    "jawOpen": ["jawOpen"], "mouthClose": ["mouthClose"], "mouthFunnel": ["mouthFunnel"],
    "mouthPucker": ["mouthPucker"], "mouthStretch": ["mouthStretchLeft", "mouthStretchRight"],
    "mouthLowerDown": ["mouthLowerDownLeft", "mouthLowerDownRight"],
    "mouthUpperUp": ["mouthUpperUpLeft", "mouthUpperUpRight"], "mouthRoll": ["mouthRollLower", "mouthRollUpper"],
    "mouthPress": ["mouthPressLeft", "mouthPressRight"], "mouthShrug": ["mouthShrugLower", "mouthShrugUpper"],
}


def test_clips(prep: Path, split: str) -> list[Path]:
    splits = json.loads((prep / "splits.json").read_text())["identities"]
    out = []
    for line in (prep / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        if splits.get(f"{m['dataset']}/{m['identity']}") == split:
            out.append(prep / m["clip_dir"])
    return sorted(out)


def sent_mouth(z) -> np.ndarray:
    """(T, 22) the mouth a webcam sender would have sent for a prepared clip (its codes.npz): today's smoothing
    (semface/tracker/smoothing.py) of the raw blendshapes, relative to the clip's neutral face."""
    from semface.code import FLAG_NO_FACE
    from semface.code.calibration import NeutralCalibration
    from semface.code.channels import MOUTH_ARTICULATION
    from semface.tracker.smoothing import smooth_blend
    names = [str(n) for n in z["channels"]]
    smooth = smooth_blend(z["raw_blend"], z["t_ms"], (z["flags"] & FLAG_NO_FACE) == 0)
    rel = NeutralCalibration(z["neutral"]).apply(smooth)
    return rel[:, [names.index(n) for n in MOUTH_ARTICULATION]].astype(np.float32)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else float("nan")


def run_driver(driver, audio24: np.ndarray, n_frames: int) -> np.ndarray:
    """The driver's 22 channels at 25 fps, frame k = the 40 ms window starting at k*40 ms."""
    from semface.server.mouth import N_ARTICULATION
    out = np.full((n_frames, N_ARTICULATION), np.nan, np.float32)
    frames = []
    step = 480  # 20 ms at 24 kHz, as the relay's scheduler hands audio on
    for i in range(0, len(audio24), step):
        frames += driver(audio24[i:i + step], int(i / 24))
    frames += driver.flush()
    for t_ms, art in frames:
        k = int(t_ms // 40)
        if 0 <= k < n_frames:
            out[k] = art
    return out


def score_clip(pred: np.ndarray, gt: np.ndarray, names: tuple[str, ...]) -> dict:
    ok = np.isfinite(pred).all(1) & np.isfinite(gt).all(1)
    p, g = pred[ok], gt[ok]
    idx = {n: i for i, n in enumerate(names)}
    res: dict = {"frames": int(ok.sum()), "mae": float(np.abs(p - g).mean())}
    for name, chans in GROUPS.items():
        rs = [pearson(p[:, idx[c]], g[:, idx[c]]) for c in chans if g[:, idx[c]].std() > 0.01]
        res[f"r_{name}"] = float(np.nanmean(rs)) if rs and not np.all(np.isnan(rs)) else float("nan")
    j = idx["jawOpen"]
    lags = {}
    for lag in range(-MAX_LAG, MAX_LAG + 1):   # lag > 0: the prediction comes later than the real mouth
        a = p[max(lag, 0):len(p) + min(lag, 0), j]
        b = g[max(-lag, 0):len(g) + min(-lag, 0), j]
        lags[lag] = pearson(a, b)
    best = max(lags, key=lambda k: -1 if np.isnan(lags[k]) else lags[k])
    res.update(r_jaw_best=lags[best], jaw_best_lag_ms=40 * best)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drivers", nargs="*", default=["null", "lam"], help="null, lam, a2m")
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--split", default="test")
    ap.add_argument("--lam-dir", default="third_party/LAM_Audio2Expression")
    ap.add_argument("--a2m", default=None, help="checkpoint for the a2m driver")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="play each clip this much faster, as the relay's speed-up does (phase vocoder, pitch kept); "
                         "the tracked frames are mapped onto the faster timeline")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clips", nargs="*", default=[], help="only these clip names")
    ap.add_argument("--save-tracks", default=None,
                    help="folder: save each clip's predicted track as <clip>_<driver>[_<tag>].npy (tools/mouth_demo.py)")
    ap.add_argument("--tag", default="", help="suffix for --save-tracks file names (e.g. which a2m checkpoint)")
    ap.add_argument("--out", default="outputs/audio/mouth_eval")
    args = ap.parse_args()

    import soundfile as sf
    from scipy.signal import resample_poly

    from semface.code import FLAG_NO_FACE
    from semface.code.calibration import NeutralCalibration
    from semface.code.channels import MOUTH_ARTICULATION
    from semface.server.mouth import MouthFactory
    clips = test_clips(Path(args.prep), args.split)
    if args.clips:
        clips = [c for c in clips if c.name in set(args.clips)]
    clips = clips[:args.limit or None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} {args.split} clips", flush=True)
    summary: dict = {"split": args.split, "clips": len(clips), "speed": args.speed, "drivers": {}}
    for kind in args.drivers:
        factory = MouthFactory(kind, lam_dir=args.lam_dir, device=args.device, a2m_path=args.a2m)
        factory.load()
        if factory.failed:
            print(f"{kind} did not load; skipped", flush=True)
            continue
        per, t0, audio_s = {}, time.time(), 0.0
        for c in clips:
            z = np.load(c / "codes.npz", allow_pickle=True)
            names = [str(n) for n in z["channels"]]
            gt = z["raw_blend"][:, [names.index(n) for n in MOUTH_ARTICULATION]].astype(np.float32)
            cal = sent_mouth(z)
            cal[(z["flags"] & FLAG_NO_FACE) != 0] = np.nan
            w, sr = sf.read(str(c / "audio16k.wav"), dtype="float32")
            w = w if w.ndim == 1 else w.mean(1)
            g = gcd(sr, 24000)
            w24 = resample_poly(w, 24000 // g, sr // g).astype(np.float32)
            audio_s += len(w) / sr
            if args.speed != 1.0:
                from semface.server.audio import _stretch
                w24 = _stretch(w24, args.speed)
                src = np.minimum(np.round(np.arange(int(len(gt) / args.speed)) * args.speed).astype(int), len(gt) - 1)
                gt, cal = gt[src], cal[src]
            pred = run_driver(factory(), w24, len(gt))
            if args.save_tracks:
                Path(args.save_tracks).mkdir(parents=True, exist_ok=True)
                np.save(Path(args.save_tracks) / f"{c.name}_{kind}{'_' + args.tag if args.tag else ''}.npy", pred)
            per[c.name] = score_clip(pred, gt, MOUTH_ARTICULATION)
            per[c.name].update({f"cal_{k}": v for k, v in score_clip(pred, cal, MOUTH_ARTICULATION).items()
                                if k != "frames"})
        keys = [k for k in next(iter(per.values())) if k != "frames"]
        mean = {k: round(float(np.nanmean([v[k] for v in per.values()])), 4) for k in keys}
        for pre in ("", "cal_"):  # mean r over the channel groups
            mean[f"{pre}r_groups"] = round(float(np.nanmean([mean[f"{pre}r_{g}"] for g in GROUPS])), 4)
        mean["jaw_best_lag_ms_median"] = float(np.median([v["jaw_best_lag_ms"] for v in per.values()]))
        mean["x_real_time"] = round(audio_s / (time.time() - t0), 1)
        summary["drivers"][kind] = mean
        (out / f"{kind}.json").write_text(json.dumps(per, indent=1))
        print(kind, json.dumps(mean), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
