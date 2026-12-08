"""Head-to-head check of ARKit->FLAME maps (e.g. the active map against map v2).

Two checks, each on data the maps were not fitted on:

1. Pairs from unseen identities (CPU, seconds). The pairs files
   (fit_map_synth.py --collect-only) are split by identity, and each map is
   scored (R^2) on the held-out identities. A map fitted on all of these pairs
   would be scored on its own training data, so --refit adds ridge maps fitted
   on the training identities only: the fair score for a map built from these
   pairs. A gain-corrected map (fit_map_synth --loop-iters) scores lower here
   by design: its rows are tuned for the closed loop, not for this inverse.
2. Closed loop on real codes (GPU): code -> map -> GAGAvatar -> MediaPipe, per
   channel the slope (loop gain; 1 = faithful) and the correlation. Every map
   gets the same avatars and the same frames. Give avatars that no map was
   fitted on (tracked_public_holdout: not in map v2's 32 faces, not in v1's 2).

    python tools/compare_maps.py \\
        --maps active=weights/arkit_to_flame/gagavatar_synth.npz v2=outputs/map_v2/gagavatar_synth_v2.npz \\
        --pairs "outputs/map_v2/gagavatar_synth_v2_pairs_*of2.npz" --refit 1e-3 1e-1 \\
        --loop 300 --refs-from-tracked outputs/refiner/tracked_public_holdout --codes "outputs/codes_public/*.npz"
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.arkit_to_flame import ArkitToFlame, fit_linear_map  # noqa: E402
from tools.fit_map_synth import (TRACKED, avatar_neutral, build_avatar, closed_loop,  # noqa: E402
                                 real_codes, ref_name)

TARGETS = ("expression", "jaw_pose", "eye_pose")
LOOP_KEYS = ("jawOpen", "mouthLowerDownLeft", "mouthFunnel", "mouthPucker", "mouthSmileLeft", "mouthStretchLeft",
             "mouthUpperUpLeft", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookOutLeft",
             "eyeSquintLeft", "browInnerUp", "browDownLeft", "browOuterUpLeft")


def load_pairs(files: list[str]) -> dict[str, np.ndarray]:
    parts = [np.load(f) for f in files]
    return {k: np.concatenate([z[k] for z in parts]) for k in ("blend", *TARGETS, "identity")}


def identity_split(ident: np.ndarray, holdout: float, seed: int) -> np.ndarray:
    """True for the samples of the held-out identities (at least one)."""
    ids = np.unique(ident)
    n_test = max(1, int(round(holdout * len(ids))))
    test_ids = np.random.default_rng(seed).permutation(ids)[:n_test]
    return np.isin(ident, test_ids)


def r2(Y: np.ndarray, P: np.ndarray) -> float:
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def score_pairs(m: ArkitToFlame, P: dict, mask: np.ndarray) -> dict[str, float]:
    pred = m(P["blend"][mask])
    out = {k: r2(P[k][mask], pred[k]) for k in TARGETS}
    jy, jp = P["jaw_pose"][mask, 0], pred["jaw_pose"][:, 0]
    out["jaw_corr"] = float(np.corrcoef(jy, jp)[0, 1])
    out["jaw_slope"] = float(np.polyfit(jy, jp, 1)[0])
    return out


def loop_summary(rep: dict, keys: list[str]) -> dict[str, float]:
    """Over the channels every map reports: mean correlation, mean |log2 gain|
    (0 = every gain exactly 1) and how many gains sit within 0.8-1.25."""
    s = np.array([rep[k]["slope"] for k in keys])
    c = np.array([rep[k]["corr"] for k in keys])
    return {"mean_corr": float(c.mean()), "gain_err": float(np.abs(np.log2(np.clip(s, 1e-3, None))).mean()),
            "gains_ok": int(((s >= 0.8) & (s <= 1.25)).sum()), "channels": len(keys)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", nargs="+", required=True, help="name=path.npz (or just a path)")
    ap.add_argument("--pairs", nargs="*", default=[], help="pairs .npz files (globs ok) for check 1")
    ap.add_argument("--holdout", type=float, default=0.15, help="fraction of identities held out in check 1")
    ap.add_argument("--refit", type=float, nargs="*", default=[], metavar="RIDGE",
                    help="also fit ridge maps on the training identities only, one per value")
    ap.add_argument("--loop", type=int, default=0, help="check 2 on this many real frames per avatar (GPU)")
    ap.add_argument("--refs", nargs="*", default=[], help="avatars for check 2 (images, clip.mp4#N, tracked:<f.pt>)")
    ap.add_argument("--refs-from-tracked", help="also every tracked avatar (*.pt) in this folder")
    ap.add_argument("--codes", nargs="*", default=[], help="real code .npz files (globs ok) for check 2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write every number here")
    args = ap.parse_args(argv)

    maps: dict[str, ArkitToFlame] = {}
    for item in args.maps:
        name, _, path = item.rpartition("=")
        maps[name or Path(path).stem] = ArkitToFlame.load(path)
    report: dict = {"maps": {n: str(p.rpartition("=")[2]) for n, p in zip(maps, args.maps)}}

    pair_files = sorted({f for g in args.pairs for f in glob.glob(g)})
    if pair_files:
        P = load_pairs(pair_files)
        test = identity_split(P["identity"], args.holdout, args.seed)
        n_ids = len(np.unique(P["identity"]))
        print(f"check 1: {len(P['blend'])} pairs from {n_ids} identities in {len(pair_files)} files; "
              f"{len(np.unique(P['identity'][test]))} identities ({test.sum()} pairs) held out")
        scored = dict(maps)
        for lam in args.refit:
            targets = {k: P[k] for k in TARGETS}
            scored[f"refit ridge {lam:g}"] = fit_linear_map(P["blend"], None, targets, ridge=lam, mask=~test)
        rows = {name: score_pairs(m, P, test) for name, m in scored.items()}
        w = max(len(n) for n in rows)
        print(f"  {'map':<{w}}  expression  jaw_pose  eye_pose  jaw corr/slope")
        for name, s in rows.items():
            print(f"  {name:<{w}}  {s['expression']:10.3f}  {s['jaw_pose']:8.3f}  {s['eye_pose']:8.3f}  "
                  f"{s['jaw_corr']:.3f}/{s['jaw_slope']:.2f}")
        report["pairs"] = {"files": [Path(f).name for f in pair_files], "identities": n_ids,
                           "held_out_identities": int(len(np.unique(P["identity"][test]))), "scores": rows}

    if args.loop:
        refs = list(args.refs)
        if args.refs_from_tracked:
            refs += [TRACKED + str(p) for p in sorted(Path(args.refs_from_tracked).glob("*.pt"))]
        code_files = sorted({f for g in args.codes for f in glob.glob(g)})
        if not refs or not code_files:
            ap.error("check 2 needs avatars (--refs / --refs-from-tracked) and --codes")
        from semface.render import get_renderer
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        r = get_renderer("gagavatar", fp16=True)
        r.load()
        tracker = MediaPipeTracker(mode="image", smoothing=False)
        avatars = []
        for spec in refs:
            av = build_avatar(r, spec)
            avatars.append((av, avatar_neutral(r, tracker, av)))
        # the same evaluation frames fit_map_synth reports its loop on (seed + 8)
        b, p = real_codes(code_files, args.loop, np.random.default_rng(args.seed + 8))
        print(f"check 2: {len(b)} real frames from {len(code_files)} clips x {len(avatars)} avatars")
        loops = {}
        for name, m in maps.items():
            loops[name] = closed_loop(m, r, tracker, avatars, b, p)
            print(f"  {name}: done")
        tracker.close()
        common = [k for k in loops[next(iter(loops))] if all(k in rep for rep in loops.values())]
        w = max(len(n) for n in maps)
        print(f"  {'channel':<20}" + "".join(f"  {n:>{max(w, 11)}}" for n in maps) + "   (slope/corr)")
        for k in [k for k in LOOP_KEYS if k in common]:
            print(f"  {k:<20}" + "".join(f"  {loops[n][k]['slope']:>{max(w, 11) - 6}.2f}/{loops[n][k]['corr']:+.2f}"
                                         for n in maps))
        sums = {n: loop_summary(loops[n], common) for n in maps}
        for n, s in sums.items():
            print(f"  {n}: mean corr {s['mean_corr']:.3f}, mean |log2 gain| {s['gain_err']:.3f}, "
                  f"gains within 0.8-1.25: {s['gains_ok']}/{s['channels']}")
        report["loop"] = {"avatars": [Path(ref_name(s)).name for s in refs], "frames": int(len(b)),
                          "clips": [Path(f).name for f in code_files], "summary": sums, "channels": loops}

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"report -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
