"""The input curve for the two eyeBlink channels: the drawn eyelids should close as far as the real ones.

A tracker's blink score is not how far the eye is shut: a fully shut eye often scores only 0.4-0.8 after the
resting-face calibration, while the avatars need about 1.0 (and above 1.1 their lids cross and the eyes look open
again). Two measurements on HDTF *training* people, both as the eye's opening relative to its usual one (blink_eval):

  real   the opening of real eyes, given the code a sender would send (landmarks and codes of every clip)
  drawn  the opening of the avatars' eyes, given the blink value the map gets (a sweep on --faces avatars)

and the curve is drawn^-1(real(code)): monotone, at most 1.

    python -m train.map.blink_fit --out weights/arkit_to_flame/gagavatar_synth_v3b.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train.map.blink_eval import BL, opening
from train.map.real_eval import PREP, face_frame


def train_clips(prep: Path) -> list[Path]:
    ids = json.loads((prep / "splits.json").read_text())["identities"]
    out, seen = [], set()
    for d in sorted((prep / "clips").iterdir()):
        if not (d / "codes.npz").is_file() or not (d / "refs_tracked.npz").is_file():
            continue
        m = json.loads((d / "meta.json").read_text())
        key = f"{m['dataset']}/{m['identity']}"
        if ids.get(key) == "train" and key not in seen:
            seen.add(key)
            out.append(d)
    return out


def real_one(d: Path, every: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(code's blink, real opening relative to the resting one), frames of one clip."""
    from semface.tracker.smoothing import smooth_blend
    with np.load(d / "codes.npz", allow_pickle=True) as z:
        n, ok, raw, t = z["neutral"], (z["flags"] & 1) == 0, z["raw_blend"], z["t_ms"]
        lms, (sw, sh) = z["landmarks"], z["src_size"]
    send = np.clip((smooth_blend(raw, t, ok) - n) / np.maximum(1 - n, 1e-3), 0, 1)[:, BL].mean(1)
    idx = np.flatnonzero(ok)
    blinks = idx[send[idx] > 0.3]
    idx = np.unique(np.concatenate([idx[::every], blinks[: 400]]))
    if len(idx) < 30:
        return None
    o = np.array([opening(face_frame(lms[i], sw, sh)) for i in idx])
    b = send[idx]
    return b, o / np.median(o[b < np.median(b) + 1e-6])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default="weights/arkit_to_flame/gagavatar_synth.npz")
    ap.add_argument("--prep", type=Path, default=PREP)
    ap.add_argument("--faces", type=int, default=20)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--student", default="weights/refiner/student_v5.pt")
    ap.add_argument("--out", default="weights/arkit_to_flame/gagavatar_synth_v3b.npz")
    args = ap.parse_args()
    from functools import partial
    from multiprocessing import get_context

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.render import get_renderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from train.data.records import load_tracked_refs
    dirs = train_clips(args.prep)
    with get_context("spawn").Pool(args.workers) as pool:
        got = [g for g in pool.imap(partial(real_one, every=args.every), dirs) if g is not None]
    # each person's own curve on bins of the code, then the mean over people: frequent blinkers count once
    edges = np.array([0, 0.03, 0.08, 0.15, 0.22, 0.3, 0.38, 0.46, 0.54, 0.62, 0.7, 0.8, 1.01])
    per = np.full((len(got), len(edges) - 1), np.nan)
    for k, (b, o) in enumerate(got):
        for j in range(len(edges) - 1):
            sel = (b >= edges[j]) & (b < edges[j + 1])
            if sel.sum() >= 3:
                per[k, j] = np.mean(o[sel])
    mids = np.array([np.mean(np.concatenate([b[(b >= a) & (b < c)] for b, _ in got])) for a, c in zip(edges, edges[1:])])
    real, people = np.nanmean(per, 0), np.sum(~np.isnan(per), 0)
    real = np.minimum.accumulate(np.minimum(real, 1.0))
    print("real: code", mids.round(2), "\n      opening", real.round(2), "\n      people", people, flush=True)

    r = get_renderer("gagavatar", fp16=True, refiner_ckpt=Path(args.student))
    r.load()
    tr = MediaPipeTracker(mode="image", smoothing=False)
    m = ArkitToFlame.load(args.map)
    vals = np.linspace(0, 1.0, 11)
    drawn = []
    for d in dirs[:: max(1, len(dirs) // args.faces)]:
        refs, _ = load_tracked_refs(d / "refs_tracked.npz")
        if not refs:
            continue
        av = r.build_from_tracked(next(iter(refs.values())))
        with np.load(d / "codes.npz", allow_pickle=True) as z:
            pose = z["pose"][z["neutral_idx"][0]]
        o = []
        for v in vals:
            b = np.zeros(52, np.float32)
            b[BL] = v
            res = tr.process(r.render_flame(av, dict(m(b, pose))), 0)
            o.append(np.nan if res.code.no_face else opening(face_frame(res.landmarks, 512, 512)))
        if np.isfinite(o).all():
            drawn.append(np.array(o) / o[0])
    drawn = np.minimum.accumulate(np.mean(drawn, 0))
    print(f"drawn ({args.faces} faces): blink", vals.round(1), "\n      opening", drawn.round(2), flush=True)

    # y = drawn^-1(real(code)), through (0, 0), monotone, at most 1
    y = np.interp(-real, -drawn, vals)
    grid = np.linspace(0, 1, 21)
    cy = np.interp(grid, np.concatenate([[0], mids, [1.0]]), np.concatenate([[0], y, [max(y[-1], 1.0)]]))
    cy = np.maximum.accumulate(np.clip(np.maximum(cy, 0), 0, 1))
    print("curve:", "  ".join(f"{a:.2f}->{b:.2f}" for a, b in zip(grid, cy)))
    cx2, cy2 = np.tile(grid, (52, 1)), np.tile(grid, (52, 1))
    cy2[BL] = cy
    m.set_curves(cx2, cy2)
    m.meta = {**m.meta, "blink_curve": f"real eyelids of {len(got)} HDTF train people, {args.faces} avatars"}
    m.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
