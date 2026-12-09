"""Per-channel input curves for the ARKit->FLAME map, fitted in closed loop.

    python tools/fit_map_curves.py --map weights/arkit_to_flame/gagavatar_synth.npz \
        --refs-from-tracked outputs/refiner/tracked_public --n-refs 8 \
        --codes "outputs/codes_public/*.npz" --iters 2 --out outputs/map_v3/curves.npz
    # then score it on avatars it never saw:
    python tools/compare_maps.py --maps active=weights/arkit_to_flame/gagavatar_synth.npz \
        new=outputs/map_v3/curves.npz --loop 300 --refs-from-tracked outputs/refiner/tracked_public_holdout \
        --codes "outputs/codes_public/*.npz"

Why (8 Dec 2026): the loop code -> map -> GAGAvatar -> MediaPipe -> code is not
linear. Binned by what was sent, map v2 gives back:
  jawOpen     0.10 -> 0.05, 0.22 -> 0.22, 0.35 -> 0.40  (dead zone, then overshoot)
  mouthFunnel 0.08 -> 0.02, 0.24 -> 0.07, 0.38 -> 0.18
  eyeWide     0.12 -> 0.01, 0.25 -> 0.01             (no response at any gain)
A single gain per channel (r1/selE) or a 52x52 inverse (fit_map_loop_inverse.py)
cannot straighten a curve, and both made the loop worse. Here each channel gets a
monotone piecewise-linear input curve g (ArkitToFlame curve_x/curve_y) so that
"what comes back" follows "what was sent" at every amplitude:

  1. Closed loop on real speech codes over the fitting avatars (as compare_maps).
  2. Per channel: the response r(s) = E[back | sent = s] - E[back | sent ~ 0] in
     equal-count bins, made monotone (pool-adjacent-violators).
  3. For each knot t, the sent value s_t with r(s_t) = t; damped (alpha); the new
     curve is the old one composed with it, g_new(t) = g_old(s_t), and its gain
     g(t)/t is kept within [1/max_gain, max_gain].
  4. Left/Right curves are averaged. Channels that barely move, that the loop
     reads with low correlation, or that do not respond at all keep the identity.
Repeat; every round's raw sent/back frames are saved next to --out.

Result (server, 8 Dec 2026 22:05; outputs/map_v3/curves_check2.json): IT DID NOT
WORK. On 300 real frames x 4 held-out avatars the curves lost to the active map
(v2 + brow gains): mean corr 0.656 vs 0.783, |log2 gain| 1.02 vs 0.76. They
helped the channels they straightened on the fitting avatars (mouthLowerDown
gain 0.41 -> 0.74, mouthFunnel 0.46 -> 0.95, browDown 0.49 -> 0.89) but cost
correlation where it matters (jawOpen 0.83 -> 0.55, eyeLookOut 0.95 -> 0.32,
mouthUpperUp 0.90 -> 0.78): a curve fitted through one renderer + MediaPipe
loop on 8 faces does not transfer. Kept for the record; not used. With the
learned forward model and the 52x52 inverse (fit_map_loop_inverse.py), the
third closed-loop map idea that failed.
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
from semface.code.channels import ARKIT_52  # noqa: E402
from tools.compare_maps import LOOP_KEYS, loop_summary  # noqa: E402
from tools.fit_map_loop_inverse import mirror_perm, select_refs  # noqa: E402
from tools.fit_map_synth import avatar_neutral, build_avatar, closed_loop, real_codes, ref_name  # noqa: E402

GRID = np.array([0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0], np.float32)


def isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: the non-decreasing fit to y with weights w."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(np.asarray(y, float), np.asarray(w, float)):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wts[-2] += wts[-1]; cnt[-2] += cnt[-1]; vals[-2] = v
            vals.pop(); wts.pop(); cnt.pop()
    return np.repeat(vals, cnt)


def response(sent: np.ndarray, back: np.ndarray, n_bins: int = 10, zero: float = 0.005,
             min_count: int = 30) -> tuple[np.ndarray, np.ndarray] | None:
    """Monotone response of one channel: points (s, r), r(0) = 0, from equal-count
    bins of the frames where it was sent (> zero). None if too few frames."""
    on = sent > zero
    base = float(back[~on].mean()) if (~on).sum() >= min_count else 0.0
    s, b = sent[on], back[on] - base
    n_bins = min(n_bins, len(s) // min_count)
    if n_bins < 2:
        return None
    order = np.argsort(s)
    chunks = np.array_split(order, n_bins)
    xs = np.array([s[c].mean() for c in chunks])
    ys = np.array([b[c].mean() for c in chunks])
    ys = isotonic(ys, np.array([len(c) for c in chunks]))
    xs, ys = np.concatenate([[0.0], xs]), np.concatenate([[0.0], np.maximum(ys, 0.0)])
    return xs, ys


def inverse_targets(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray, alpha: float) -> np.ndarray:
    """For each target t, the sent value s_t whose response is t (past the last
    point: the last point's ratio), damped towards s_t = t."""
    ys = ys + 1e-6 * np.arange(len(ys))            # strictly increasing for np.interp
    s = np.interp(grid, ys, xs)
    top = grid > ys[-1]
    s[top] = grid[top] * (xs[-1] / max(ys[-1], 1e-6))
    return grid + alpha * (s - grid)


def compose(grid: np.ndarray, old_y: np.ndarray, s_t: np.ndarray, max_gain: float) -> np.ndarray:
    """g_new(t) = g_old(s_t) on the grid, monotone, gain within [1/max_gain, max_gain]."""
    g = np.interp(s_t, grid, old_y)
    over = s_t > grid[-1]
    g[over] = old_y[-1] + (s_t[over] - grid[-1])
    g = np.clip(g, grid / max_gain, grid * max_gain)
    g[0] = 0.0
    return np.maximum.accumulate(g).astype(np.float32)


def fit_round(m: ArkitToFlame, sent: np.ndarray, back: np.ndarray, loop: dict, *, alpha: float, max_gain: float,
              min_std: float, min_corr: float, min_resp: float, symmetric: bool) -> tuple[ArkitToFlame, dict]:
    """One correction step: new map (same W, b) with updated curves; and per
    channel the curve's gain at a few amplitudes (for the log)."""
    n = len(ARKIT_52)
    cx = np.tile(GRID, (n, 1)) if m.curve_x is None else m.curve_x.copy()
    cy = np.tile(GRID, (n, 1)) if m.curve_y is None else m.curve_y.copy()
    if not np.allclose(cx, np.tile(GRID, (n, 1))):
        raise ValueError("the map's curves use other knots than GRID")
    new_y = cy.copy()
    ok = np.zeros(n, bool)
    for c, name in enumerate(ARKIT_52):
        if sent[:, c].std() < min_std or loop.get(name, {}).get("corr", 0.0) < min_corr:
            continue
        resp = response(sent[:, c], back[:, c])
        if resp is None:
            continue
        xs, ys = resp
        if ys[-1] < min_resp * xs[-1]:              # e.g. eyeWide: nothing comes back at any amplitude
            continue
        new_y[c] = compose(GRID, cy[c], inverse_targets(GRID, xs, ys, alpha), max_gain)
        ok[c] = True
    if symmetric:
        perm = mirror_perm()
        both = ok & ok[perm]
        new_y = np.where(both[:, None], 0.5 * (new_y + new_y[perm]), np.where((ok & ~ok[perm])[:, None], cy, new_y))
        ok = both | (ok & (perm == np.arange(n)))
    out = ArkitToFlame(m.W, m.b, m.n_exp, use_pose=m.use_pose, head_rotation=m.head_rotation, meta=dict(m.meta),
                       curve_x=cx, curve_y=new_y)
    probe = np.array([0.05, 0.1, 0.2, 0.4])
    gains = {name: [round(float(np.interp(p, GRID, new_y[c]) / p), 2) for p in probe]
             for c, name in enumerate(ARKIT_52) if ok[c]}
    return out, gains


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="the map to start from (.npz); its W and b are kept")
    ap.add_argument("--refs", nargs="*", default=[], help="fitting avatars (images, clip.mp4#N, tracked:<f.pt>)")
    ap.add_argument("--refs-from-tracked", help="fitting avatars: tracked files (*.pt) in this folder")
    ap.add_argument("--n-refs", type=int, default=8, help="seeded subset of --refs-from-tracked")
    ap.add_argument("--exclude", nargs="*", default=["d11", "d13", "s18"],
                    help="skip tracked avatars whose spec contains these (the people in --codes)")
    ap.add_argument("--codes", nargs="+", required=True, help="real code .npz files (globs ok)")
    ap.add_argument("--frames", type=int, default=400, help="real frames per avatar per round")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.7, help="damping of each round's step")
    ap.add_argument("--max-gain", type=float, default=2.5, help="cap on g(t)/t either way")
    ap.add_argument("--min-std", type=float, default=0.02, help="inputs that move less are left alone")
    ap.add_argument("--min-corr", type=float, default=0.3, help="channels the loop reads worse are left alone")
    ap.add_argument("--min-resp", type=float, default=0.15,
                    help="channels whose top response is below this fraction of what was sent are left alone")
    ap.add_argument("--no-symmetric", action="store_true", help="don't average Left/Right curves")
    ap.add_argument("--seed", type=int, default=200, help="frame sampling (compare_maps scores on seed 8)")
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
    print(f"fitting avatars ({len(names)}): {', '.join(names)}", flush=True)

    rounds = []
    for it in range(args.iters + 1):
        b, p = real_codes(code_files, args.frames, np.random.default_rng([args.seed, it]))
        arrays: dict = {}
        loop = closed_loop(m, r, tracker, avatars, b, p, arrays=arrays)
        keys = [k for k in LOOP_KEYS if k in loop]
        s = loop_summary(loop, list(loop))
        rounds.append({"round": it, "summary": s, "channels": {k: loop[k] for k in keys}})
        print(f"round {it}: mean corr {s['mean_corr']:.3f}, mean |log2 gain| {s['gain_err']:.3f}, "
              f"gains within 0.8-1.25: {s['gains_ok']}/{s['channels']}   "
              + "  ".join(f"{k[:10]} {loop[k]['slope']:.2f}/{loop[k]['corr']:.2f}" for k in
                          ("jawOpen", "mouthFunnel", "mouthLowerDownLeft", "mouthPucker", "eyeBlinkLeft",
                           "browDownLeft", "browInnerUp") if k in loop), flush=True)
        dump = Path(args.out).with_name(Path(args.out).stem + f"_round{it}.npz")
        dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dump, sent=arrays["sent"], back=arrays["back"])
        if it == args.iters:
            break
        m, gains = fit_round(m, arrays["sent"], arrays["back"], loop, alpha=args.alpha, max_gain=args.max_gain,
                             min_std=args.min_std, min_corr=args.min_corr, min_resp=args.min_resp,
                             symmetric=not args.no_symmetric)
        print(f"  step {it + 1}: curves on {len(gains)} channels; gain at 0.05/0.1/0.2/0.4: "
              + ", ".join(f"{k} {v}" for k, v in gains.items()), flush=True)
    tracker.close()

    m.meta["curves"] = {"from": Path(args.map).name, "iters": args.iters, "frames": args.frames,
                        "avatars": len(refs), "alpha": args.alpha, "max_gain": args.max_gain,
                        "min_corr": args.min_corr, "min_resp": args.min_resp, "symmetric": not args.no_symmetric}
    out = m.save(args.out)
    js = Path(args.json) if args.json else Path(out).with_suffix(".json")
    js.write_text(json.dumps({"avatars": names, "clips": [Path(f).name for f in code_files], "rounds": rounds},
                             indent=1), encoding="utf-8")
    print(f"map -> {out}; rounds -> {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
