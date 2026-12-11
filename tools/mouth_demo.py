"""Side-by-side video of the relay's mouth drivers on one avatar: the same head motion, upper face and voice, with
the 22 speech-articulation channels from (1) the tracked real mouth, (2) loudness, (3) LAM_Audio2Expression,
(4) our audio->mouth model before and (5) after its output calibration. Public data only: an HDTF test clip's
codes and audio drive a public reference face (s42 by default).

The mouth tracks come from the relay's own drivers on the server, saved by
    python -m train.audio.mouth_eval --drivers lam null --clips CLIP --save-tracks DIR
    python -m train.audio.mouth_eval --drivers a2m --a2m outputs/audio/a2m/mhubert/best.pt --tag raw --clips CLIP --save-tracks DIR
    python -m train.audio.mouth_eval --drivers a2m --a2m weights/mouth/a2m.pt --tag slope --clips CLIP --save-tracks DIR
then copied with the clip's codes.npz and audio16k.wav into one folder:

    python tools/mouth_demo.py --dir outputs/mouth_demo --clip WRA_ShelleyMooreCapito0_0 --start 30 --seconds 20

Writes <dir>/<clip>_mouth_demo.mp4 (with the clip's audio) and <clip>_mouth_demo.json: for each panel, how the
re-tracked jawOpen of the render follows the panel driven by the real mouth (Pearson r) and how much it moves
(std ratio).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.demo_video import HEADER, PANEL, STUDENT_DEFAULT, Mp4Writer, compose, default_map, mux_audio  # noqa: E402

PANELS = [("real", None, "tracked real mouth"), ("null", "null", "loudness"), ("lam", "lam", "LAM_Audio2Expression"),
          ("raw", "a2m_raw", "ours (raw)"), ("slope", "a2m_slope", "ours (calibrated, installed)")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="outputs/mouth_demo")
    ap.add_argument("--clip", default="WRA_ShelleyMooreCapito0_0")
    ap.add_argument("--ref", default=r"D:\FYP\FOMM\img\s42.jpg", help="a public reference face")
    ap.add_argument("--start", type=float, default=30.0, help="seconds into the clip")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    import soundfile as sf
    from PIL import Image

    from semface.code import FLAG_NO_FACE
    from semface.code.calibration import NeutralCalibration
    from semface.code.channels import MOUTH_ARTICULATION
    from semface.code.semantic_code import SemanticCode
    from semface.render import get_renderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker

    d = Path(args.dir)
    z = np.load(d / f"{args.clip}_codes.npz", allow_pickle=True)
    names = [str(n) for n in z["channels"]]
    blend = NeutralCalibration(z["neutral"]).apply(z["blend"])  # what the sender's webcam code carries
    art_idx = [names.index(n) for n in MOUTH_ARTICULATION]
    fps = float(z["fps"])
    a, b = int(args.start * fps), int((args.start + args.seconds) * fps)
    b = min(b, len(blend))
    tracks = {"real": blend[:, art_idx]}
    for key, file, _ in PANELS[1:]:
        t = np.load(d / f"{args.clip}_{file}.npy")
        tracks[key] = np.nan_to_num(t, nan=0.0)

    kw = {"fp16": not args.fp32, "refiner_ckpt": STUDENT_DEFAULT}
    m = default_map()
    if m:
        kw["arkit_map"] = m
    renderer = get_renderer("gagavatar", **kw)
    ref = np.asarray(Image.open(args.ref).convert("RGB"))
    avatar = renderer.build([ref])
    tracker = MediaPipeTracker(mode="image", smoothing=False)
    jaw = {k: [] for k, _, _ in PANELS}
    stem = d / f"{args.clip}_mouth_demo"
    silent = stem.with_name(stem.name + "_silent.mp4")
    writer = Mp4Writer(silent, fps)
    t0 = time.perf_counter()
    import cv2
    for i in range(a, b):
        flags = int(z["flags"][i])
        base = SemanticCode(int(z["t_ms"][i]), z["pose"][i], blend[i], flags=flags & FLAG_NO_FACE)
        panels = []
        for key, _, _ in PANELS:
            code = base.with_mouth(np.clip(tracks[key][i], 0, 1)) if not base.no_face else base
            img = renderer.render(avatar, code)[..., :3]
            if img.shape[0] != PANEL:
                img = cv2.resize(img, (PANEL, PANEL))
            res = tracker.process(np.ascontiguousarray(img), 0)
            jaw[key].append(np.nan if res.code.no_face else float(res.code.blend[names.index("jawOpen")]))
            panels.append(img)
        sec = (i - a) / fps + args.start
        writer.write(compose(panels, [t for _, _, t in PANELS],
                             [f"Same head motion, upper face and voice; only the mouth source differs  |  HDTF test "
                              f"clip {args.clip} (an unseen person) driving the public face s42",
                              f"t = {sec:5.1f} s   mouth: 22 articulation channels at 25 fps"], [""] * len(PANELS)))
        if (i - a) % 100 == 0:
            print(f"frame {i - a}/{b - a}  {(time.perf_counter() - t0) / max(1, i - a + 1) * 1000:.0f} ms/frame",
                  flush=True)
    writer.close()
    tracker.close()

    w, sr = sf.read(str(d / f"{args.clip}_audio16k.wav"), dtype="float32")
    cut = d / f"{args.clip}_cut.wav"
    sf.write(str(cut), w[int(a / fps * sr):int(b / fps * sr)], sr)
    out = stem.with_suffix(".mp4")
    if mux_audio(silent, str(cut), out):
        silent.unlink()
        cut.unlink()
    ref_jaw = np.array(jaw["real"])
    report = {"clip": args.clip, "start_s": args.start, "seconds": (b - a) / fps, "panels": {}}
    for key, _, title in PANELS:
        j = np.array(jaw[key])
        ok = np.isfinite(j) & np.isfinite(ref_jaw)
        r = float(np.corrcoef(j[ok], ref_jaw[ok])[0, 1]) if key != "real" else 1.0
        report["panels"][title] = {"rendered_jaw_r_vs_real_panel": round(r, 3),
                                   "rendered_jaw_std_ratio": round(float(j[ok].std() / ref_jaw[ok].std()), 3)}
        print(f"{title:32s} rendered jaw r vs the real-mouth panel {r:.3f}, movement {j[ok].std() / ref_jaw[ok].std():.2f}x")
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print("wrote", out if out.exists() else silent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
