"""Do the drawn eyes close when the real ones do? ARKit->FLAME maps (with or without a blink curve) on real videos.

Like real_eval (HDTF people no map was fitted on), but the frames are half blinks and half random ones, and the measure
is the eyelids themselves: the eye's opening over its width, divided by its median on the clip's open-eyed frames
(1 = as open as usual, about 0.3 = shut). Printed per map: correlation and slope of the drawn opening against the real
one; the drawn opening when the real eyes are shut, and when they are open (should stay 1); and what it does to the brows.

    python -m train.map.blink_eval --maps now=weights/arkit_to_flame/gagavatar_synth.npz new=...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from semface.code.channels import ARKIT_INDEX
from train.map.real_eval import PREP, corr, face_frame

EYES = (((33, 133), ((159, 145), (160, 144), (158, 153))), ((362, 263), ((386, 374), (385, 380), (387, 373))))
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
BL = [ARKIT_INDEX["eyeBlinkLeft"], ARKIT_INDEX["eyeBlinkRight"]]


def opening(f: np.ndarray) -> float:
    r = [np.mean([np.linalg.norm(f[a] - f[b]) for a, b in lids]) / np.linalg.norm(f[c[0]] - f[c[1]]) for c, lids in EYES]
    return float(np.mean(r))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", nargs="+", required=True, help="NAME=map.npz")
    ap.add_argument("--split", default="val")
    ap.add_argument("--prep", type=Path, default=PREP)
    ap.add_argument("--clips", type=int, default=15)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--student", default="weights/refiner/student_v5.pt")
    ap.add_argument("--out", default="outputs/map_real/blink.json")
    args = ap.parse_args()
    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.render import get_renderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from semface.tracker.smoothing import smooth_blend
    from train.data.records import load_tracked_refs
    maps = {s.partition("=")[0]: ArkitToFlame.load(s.partition("=")[2]) for s in args.maps}
    now = next(iter(maps))
    r = get_renderer("gagavatar", fp16=True, refiner_ckpt=Path(args.student))
    r.load()
    tr = MediaPipeTracker(mode="image", smoothing=False)
    ids = json.loads((args.prep / "splits.json").read_text())["identities"]
    dirs, seen = [], set()
    for d in sorted((args.prep / "clips").iterdir()):
        if not (d / "refs_tracked.npz").is_file():
            continue
        meta = json.loads((d / "meta.json").read_text())
        key = f"{meta['dataset']}/{meta['identity']}"
        if ids.get(key) == args.split and key not in seen:
            seen.add(key)
            dirs.append(d)
    rng = np.random.default_rng(0)
    rows = {n: {k: [] for k in ("corr", "slope", "shut", "open", "brow", "real_shut")} for n in maps}
    for d in dirs[: args.clips]:
        refs, _ = load_tracked_refs(d / "refs_tracked.npz")
        if not refs:
            continue
        av = r.build_from_tracked(next(iter(refs.values())))
        z = np.load(d / "codes.npz", allow_pickle=True)
        n, pose, lms, raw = z["neutral"], z["pose"], z["landmarks"], z["raw_blend"]
        ok = (z["flags"] & 1) == 0
        send = np.clip((smooth_blend(raw, z["t_ms"], ok) - n) / np.maximum(1 - n, 1e-3), 0, 1)
        blink = raw[:, BL].mean(1)
        hi = np.flatnonzero(ok & (blink > max(0.35, np.percentile(blink, 90))))
        half = args.frames // 2
        idx = np.unique(np.concatenate([rng.choice(hi, min(half, len(hi)), replace=False),
                                        rng.choice(np.flatnonzero(ok), half, replace=False)]))
        sw, sh = z["src_size"]
        rf = [face_frame(lms[i], sw, sh) for i in idx]
        ro = np.array([opening(f) for f in rf])
        got = {name: [] for name in maps}
        for i in idx:
            for name, m in maps.items():
                res = tr.process(r.render_flame(av, dict(m(send[i], pose[i]))), 0)
                got[name].append(None if res.code.no_face else face_frame(res.landmarks, 512, 512))
        good = np.array([all(got[name][k] is not None for name in maps) for k in range(len(idx))])
        rest = good & (blink[idx] < np.percentile(blink[ok], 50))
        if rest.sum() < 5 or good.sum() < 20:
            continue
        real = ro / np.median(ro[rest])
        shut, wide = good & (real < 0.5), rest
        browr = np.array([np.mean(f[BROWS, 1]) for f in rf])
        for name in maps:
            o = np.array([opening(g) if g is not None else np.nan for g in got[name]])
            o = o / np.median(o[rest])
            bd = np.array([np.mean(g[BROWS, 1]) if g is not None else np.nan for g in got[name]])
            R = rows[name]
            R["corr"].append(corr(real[good], o[good]))
            R["slope"].append(float(np.polyfit(real[good], o[good], 1)[0]))
            R["brow"].append(corr(browr[good], bd[good]))
            R["open"].append(float(o[wide].mean()))
            if shut.sum() >= 2:
                R["shut"].append(float(o[shut].mean()))
                R["real_shut"].append(float(real[shut].mean()))
        print(d.name, int(shut.sum()), "blinks |", "  ".join(f"{k} {v['corr'][-1]:.2f} x{v['slope'][-1]:.2f}" for k, v in rows.items()), flush=True)
    print(f"\n{'map':9s} corr  slope  shut (real {np.mean(rows[now]['real_shut']):.2f})  open  brows")
    for name, R in rows.items():
        print(f"{name:9s} {np.mean(R['corr']):.3f} {np.mean(R['slope']):.2f}   {np.mean(R['shut']):.2f}            "
              f"{np.mean(R['open']):.2f}  {np.nanmean(R['brow']):.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
