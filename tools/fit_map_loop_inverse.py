"""Closed-loop inverse of an ARKit->FLAME map: make "what MediaPipe reads back
from the render" follow "what was sent", channel crosstalk included.

Why (8 Dec 2026): the closed loop (code -> map -> GAGAvatar -> MediaPipe) is
under-expressed on the lip channels (mouthFunnel slope 0.46, lowerDown 0.41,
shrugLower 0.55) and some others. Per-channel input gains (fit_map_synth
--loop-iters, the brow gains of map v2) fix one channel at a time, but the
mouth channels share FLAME directions: a funnel gain also opens the jaw (jaw
corr 0.82 -> 0.79), and full per-channel steps oscillate. A learned forward
model of the loop was tried first: MediaPipe's read-back is too noisy to learn
(R^2 0.50 even on the faces it was fitted on; 0.12 for eyeWide), so this works
on the real loop instead.

Method: on fitting avatars and real frames, fit the loop's linear response
back = sent @ J + c (ridge; 52 x 52, so off-diagonal terms are the crosstalk).
On the channels the loop can see (input moves, loop corr >= --min-corr), solve
P = argmin ||P J - I||^2 + mu ||P - I||^2, damp it (I + alpha (P - I)), make it
left/right symmetric, cap its singular values to [1/g, g], and fold it into the
map's input side: W <- P W (y = x W + b, x' = x P). Repeat: each round
measures the residual loop. Score the result with tools/compare_maps.py on
avatars it was not fitted on.

First run (8 Dec, J fitted on the clean real frames, 8 avatars x 400 frames,
alpha 0.6): round 1 improved slightly (mean corr 0.758 -> 0.768), then rounds 2-3
degraded (0.714, 0.703; lowerDown corr 0.62 -> 0.19), and the funnel slope did
not rise (0.39 -> 0.34) despite a 1.4-1.6 diagonal gain. In speech the channels
move together, so J from those frames is confounded and its inverse amplifies
the error. Hence --excite: J from a second pass with independent nudges.

Second run (--excite 0.1, alpha 0.5, ridge 1e-2, 2 rounds): also worse, mean corr
0.758 -> 0.744 -> 0.717; funnel slope 0.39 -> 0.32 -> 0.29, lowerDown 0.46 -> 0.30.
The cause is not crosstalk but a non-linear loop: binned by what was sent, jaw
gives back 0.10 -> 0.05 but 0.35 -> 0.40 (a dead zone, then overshoot), and a
linear inverse fitted around one operating point is wrong at the others. An
offline check agrees: a linear forward model FLAME -> MediaPipe fitted on map
v2's 80k render pairs predicts loop gains (jaw 0.67) far from the measured ones
(0.97). Superseded by tools/fit_map_curves.py (per-channel monotone input curves).

    python tools/fit_map_loop_inverse.py --map weights/arkit_to_flame/gagavatar_synth.npz \\
        --refs-from-tracked outputs/refiner/tracked_public --n-refs 8 --codes "outputs/codes_public/*.npz" \\
        --frames 400 --iters 3 --out outputs/map_v3/loopinv.npz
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

from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.code.channels import ARKIT_52, ARKIT_INDEX  # noqa: E402
from tools.compare_maps import LOOP_KEYS, loop_summary  # noqa: E402
from tools.fit_map_synth import TRACKED, avatar_neutral, build_avatar, closed_loop, real_codes, ref_name  # noqa: E402


def select_refs(refs: list[str], refs_from_tracked: str | None, n_refs: int, exclude: list[str],
                seed: int) -> list[str]:
    """--refs plus a seeded subset of n_refs tracked avatars, skipping those whose
    spec contains any of `exclude` (the people whose clips drive the loop)."""
    refs = list(refs)
    if refs_from_tracked:
        import torch
        files = sorted(Path(refs_from_tracked).glob("*.pt"))
        keep = [f for f in files if not any(x in str(torch.load(f, map_location="cpu", weights_only=False)
                                                       .get("spec", "")) for x in exclude)]
        if n_refs and len(keep) > n_refs:
            keep = [keep[i] for i in sorted(np.random.default_rng(seed).choice(len(keep), n_refs, False))]
        refs += [TRACKED + str(f) for f in keep]
    return refs


def mirror_perm() -> np.ndarray:
    """Index permutation that swaps every ...Left channel with its ...Right."""
    perm = np.arange(len(ARKIT_52))
    for name, i in ARKIT_INDEX.items():
        for a, b in (("Left", "Right"), ("Right", "Left")):
            if name.endswith(a) and name[:-len(a)] + b in ARKIT_INDEX:
                perm[i] = ARKIT_INDEX[name[:-len(a)] + b]
    return perm


def fit_response(sent: np.ndarray, back: np.ndarray, active: np.ndarray, ridge: float) -> np.ndarray:
    """J (52 x 52): back ~= sent[:, active] @ J[active] + c. Rows of inactive
    inputs stay zero (the loop never saw them move)."""
    X = sent[:, active] - sent[:, active].mean(0)
    Y = back - back.mean(0)
    lam = ridge * len(X) * X.var(0).mean()
    Ja = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    J = np.zeros((sent.shape[1], back.shape[1]))
    J[active] = Ja
    return J


def compensator(J: np.ndarray, ctrl: np.ndarray, mu: float, alpha: float, max_gain: float,
                symmetric: bool = True) -> np.ndarray:
    """P (52 x 52) acting on the input side, identity outside the controlled
    channels: argmin ||P J - I||^2 + mu ||P - I||^2 on that block, damped,
    mirrored and singular values capped."""
    n = J.shape[0]
    Jc = J[np.ix_(ctrl, ctrl)]
    k = Jc.shape[0]
    Pc = (Jc.T + mu * np.eye(k)) @ np.linalg.inv(Jc @ Jc.T + mu * np.eye(k))
    Pc = np.eye(k) + alpha * (Pc - np.eye(k))
    P = np.eye(n)
    P[np.ix_(ctrl, ctrl)] = Pc
    if symmetric:
        m = mirror_perm()
        P = 0.5 * (P + P[np.ix_(m, m)])
    U, s, Vt = np.linalg.svd(P)
    return (U * np.clip(s, 1.0 / max_gain, max_gain)) @ Vt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="the map to start from (.npz)")
    ap.add_argument("--refs", nargs="*", default=[], help="fitting avatars (images, clip.mp4#N, tracked:<f.pt>)")
    ap.add_argument("--refs-from-tracked", help="fitting avatars: tracked files (*.pt) in this folder")
    ap.add_argument("--n-refs", type=int, default=8, help="seeded subset of --refs-from-tracked")
    ap.add_argument("--exclude", nargs="*", default=["d11", "d13", "s18"],
                    help="skip tracked avatars whose spec contains these (the people in --codes)")
    ap.add_argument("--codes", nargs="+", required=True, help="real code .npz files (globs ok)")
    ap.add_argument("--frames", type=int, default=400, help="real frames per avatar per round")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=1e-3, help="ridge for the loop response J")
    ap.add_argument("--mu", type=float, default=0.05, help="pull of the inverse towards identity")
    ap.add_argument("--alpha", type=float, default=0.6, help="damping of each round's step")
    ap.add_argument("--max-gain", type=float, default=2.5, help="cap on the compensator's singular values")
    ap.add_argument("--min-std", type=float, default=0.02, help="inputs that move less are left alone")
    ap.add_argument("--min-corr", type=float, default=0.3, help="channels the loop sees worse are left alone")
    ap.add_argument("--no-symmetric", action="store_true", help="don't mirror the compensator left/right")
    ap.add_argument("--excite", type=float, default=0.0,
                    help="fit J on a second pass with independent Gaussian nudges of this std on every active "
                         "channel (identifies crosstalk that natural speech confounds; 0 = fit on the clean pass)")
    ap.add_argument("--seed", type=int, default=100, help="frame sampling (compare_maps scores on seed 8)")
    ap.add_argument("--out", required=True, help="the new map (.npz)")
    ap.add_argument("--json", help="per-round numbers (default: next to --out)")
    args = ap.parse_args(argv)

    m = ArkitToFlame.load(args.map)
    refs = select_refs(args.refs, args.refs_from_tracked, args.n_refs, args.exclude, args.seed)
    code_files = sorted({f for g in args.codes for f in glob.glob(g)})
    if not refs or not code_files:
        ap.error("needs fitting avatars and --codes")

    from semface.render import get_renderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    r = get_renderer("gagavatar", fp16=True)
    r.load()
    tracker = MediaPipeTracker(mode="image", smoothing=False)
    avatars = []
    for spec in refs:
        av = build_avatar(r, spec)
        avatars.append((av, avatar_neutral(r, tracker, av)))
    names = [Path(ref_name(s)).name for s in refs]
    print(f"fitting avatars ({len(names)}): {', '.join(names)}")

    rounds = []
    P_total = np.eye(len(ARKIT_52))
    for it in range(args.iters + 1):
        b, p = real_codes(code_files, args.frames, np.random.default_rng([args.seed, it]))
        arrays: dict = {}
        loop = closed_loop(m, r, tracker, avatars, b, p, arrays=arrays)
        keys = [k for k in LOOP_KEYS if k in loop]
        s = loop_summary(loop, list(loop))
        row = {"round": it, "summary": s, "channels": {k: loop[k] for k in keys}}
        print(f"round {it}: mean corr {s['mean_corr']:.3f}, mean |log2 gain| {s['gain_err']:.3f}, "
              f"gains within 0.8-1.25: {s['gains_ok']}/{s['channels']}   "
              + "  ".join(f"{k[:10]} {loop[k]['slope']:.2f}/{loop[k]['corr']:.2f}" for k in
                          ("jawOpen", "mouthFunnel", "mouthLowerDownLeft", "mouthPucker", "eyeBlinkLeft",
                           "browInnerUp") if k in loop))
        rounds.append(row)
        dump = Path(args.out).with_name(Path(args.out).stem + f"_round{it}.npz")
        dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dump, sent=arrays["sent"], back=arrays["back"])
        if it == args.iters:
            break
        active = arrays["sent"].std(0) >= args.min_std
        ctrl = active & np.array([loop.get(n, {}).get("corr", 0.0) >= args.min_corr for n in ARKIT_52])
        if args.excite > 0:
            # natural speech moves channels together (funnel with jaw), so their effects cannot be told
            # apart; independent nudges on every active channel identify each one's own effect
            rng = np.random.default_rng([args.seed, it, 7])
            bx = b + rng.normal(0.0, args.excite, b.shape).astype(np.float32) * active
            ex: dict = {}
            closed_loop(m, r, tracker, avatars, bx, p, arrays=ex)
            np.savez(dump.with_name(dump.stem + "_excited.npz"), sent=ex["sent"], back=ex["back"])
            sent, back = ex["sent"], ex["back"]
        else:
            sent, back = arrays["sent"], arrays["back"]
        J = fit_response(sent, back, active, args.ridge)
        P = compensator(J, ctrl, args.mu, args.alpha, args.max_gain, symmetric=not args.no_symmetric)
        P_total = P_total @ P
        m = ArkitToFlame((P @ m.W).astype(np.float32), m.b, m.n_exp, use_pose=m.use_pose,
                         head_rotation=m.head_rotation, meta=dict(m.meta), curve_x=m.curve_x, curve_y=m.curve_y)
        diag = {n: round(float(P[i, i]), 3) for i, n in enumerate(ARKIT_52) if ctrl[i] and abs(P[i, i] - 1) > 0.05}
        print(f"  step {it + 1}: {int(ctrl.sum())} channels compensated; diagonal gains {diag}")
    tracker.close()

    m.meta["loop_inverse"] = {"from": Path(args.map).name, "iters": args.iters, "frames": args.frames,
                              "avatars": len(refs), "mu": args.mu, "alpha": args.alpha, "max_gain": args.max_gain,
                              "min_corr": args.min_corr, "symmetric": not args.no_symmetric}
    out = m.save(args.out)
    np.save(Path(out).with_name(Path(out).stem + "_P.npy"), P_total.astype(np.float32))
    js = Path(args.json) if args.json else Path(out).with_suffix(".json")
    js.write_text(json.dumps({"avatars": names, "clips": [Path(f).name for f in code_files], "rounds": rounds},
                             indent=1), encoding="utf-8")
    print(f"map -> {out}; rounds -> {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
