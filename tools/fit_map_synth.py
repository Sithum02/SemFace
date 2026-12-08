"""Fit our own ARKit->FLAME map for GAGAvatar by analysis-by-synthesis.

    python tools/fit_map_synth.py --refs "clip.mp4#13" D:/FYP/FOMM/img/s42.jpg \
        --codes outputs/codes/*.npz --samples 1200 --out weights/arkit_to_flame/gagavatar_synth.npz
    # refit from saved pairs, then a closed-loop check on 300 real frames + 2 gain-correction rounds
    python tools/fit_map_synth.py --pairs weights/arkit_to_flame/gagavatar_synth_pairs.npz \
        --refs "clip.mp4#13" D:/FYP/FOMM/img/s42.jpg --codes outputs/codes/*.npz --loop 300 --loop-iters 2
    # server, many identities on one GPU in 4 processes, then fit on the merged pairs:
    python tools/fit_map_synth.py --ref-dir refs/ --codes "codes/*.npz" --samples 1000 \
        --pose-range 45 15 8 --shard 0/4 --collect-only        # ... and 1/4, 2/4, 3/4
    python tools/fit_map_synth.py --pairs weights/arkit_to_flame/gagavatar_synth_pairs_*of4.npz \
        --refs <2 refs> --codes "codes/*.npz" --loop 500 --loop-iters 2

Why: a map fitted for another FLAME tracker (PeizhiYan's) gives the right
directions but the wrong gains on this renderer. Real talking jawOpen ~0.17 gave
~3 degrees of jaw, which GAGAvatar renders as a closed mouth: camera-to-avatar
jawOpen gain 0.03 (6 Dec 2026). Here the map is learned as the inverse of the
renderer itself:

  1. FLAME samples (expression 100, jaw 3, eyes 6) around real expressions:
     seeds = PeizhiYan's map applied to real, neutral-calibrated codes, scaled
     and perturbed. The jaw opening is drawn independently, so it can be
     identified, and 10 % of samples are the exact neutral (code 0 -> FLAME 0).
     Random head poses make the map robust to MediaPipe's pose dependence.
  2. GAGAvatar renders each sample on several identities.
  3. MediaPipe tracks the render. The blend is calibrated against that avatar's
     own neutral render, the same convention as the sender.
  4. Ridge regression: calibrated blend (52) -> FLAME (109)
     (semface.code.arkit_to_flame.fit_linear_map), R^2 on held-out samples.

The pairs are saved next to the map (…_pairs.npz), so a refit (another ridge,
or an MLP) does not need to render again. Use the map with
--map/--arkit-map, or put it at weights/arkit_to_flame/gagavatar_synth.npz,
where the GAGAvatar renderer picks it up by default.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.arkit_to_flame import ArkitToFlame, fit_linear_map  # noqa: E402
from semface.code.channels import ARKIT_52, ARKIT_INDEX  # noqa: E402
from semface.code.calibration import NeutralCalibration, neutral_frames  # noqa: E402
from semface.code.sequence import load_npz  # noqa: E402

N_EXP = 100
DEFAULT_OUT = ROOT / "weights" / "arkit_to_flame" / "gagavatar_synth.npz"
PEIZHI = ROOT / "third_party" / "mediapipe-blendshapes-to-flame" / "mappings"


TRACKED = "tracked:"


def build_avatar(r, spec: str):
    """An avatar from an image / clip frame (needs GAGAvatar_track), or from a
    tracked file ('tracked:<file.pt>', train.refiner.export_tracked: no tracker)."""
    if spec.startswith(TRACKED):
        import torch
        return r.build_from_tracked(torch.load(spec[len(TRACKED):], map_location="cpu", weights_only=False))
    return r.build([load_ref(spec)])


def ref_name(spec: str) -> str:
    """The name to log and save: a tracked file's own neutral spec, else the path."""
    if spec.startswith(TRACKED):
        import torch
        return str(torch.load(spec[len(TRACKED):], map_location="cpu", weights_only=False).get("spec", spec))
    return spec


def load_ref(spec: str) -> np.ndarray:
    """An image path, or 'video.mp4#N' for frame N of a clip."""
    if "#" in spec and Path(spec.rsplit("#", 1)[0]).is_file():
        import cv2
        path, n = spec.rsplit("#", 1)
        cap = cv2.VideoCapture(path)
        for _ in range(int(n) + 1):
            ok, bgr = cap.read()
            if not ok:
                raise SystemExit(f"{path} has no frame {n}")
        cap.release()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from semface.render.base import load_rgb
    return load_rgb(spec)


def seed_params(code_files: list[str]) -> dict[str, np.ndarray]:
    """FLAME seeds from real codes: each clip calibrated to its own neutral,
    then PeizhiYan's map."""
    m = ArkitToFlame.from_mp2flame(PEIZHI, n_exp=N_EXP)
    blends = []
    for f in code_files:
        a = load_npz(f)
        win = a.face & (a.t_ms >= 500) & (a.t_ms <= 6000)
        if not win.any():
            win = a.face
        cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, win)])
        blends.append(cal.apply(a.blend[a.face]))
    b = np.concatenate(blends)
    out = m(b)
    return {"expression": out["expression"], "jaw_pose": out["jaw_pose"], "eye_pose": out["eye_pose"]}


def sample(seeds: dict, rng: np.random.Generator, global_from_pose,
           pose_range: tuple[float, float, float] = (25.0, 12.0, 6.0)) -> tuple[dict, np.ndarray]:
    """One FLAME sample + the head pose6 used (uniform within +-pose_range degrees)."""
    y, p, r = pose_range
    pose6 = np.array([rng.uniform(-y, y), rng.uniform(-p, p), rng.uniform(-r, r), 0, 0, 0], np.float32)
    if rng.random() < 0.10:                                   # exact neutral
        exp, jaw, eye = np.zeros(N_EXP, np.float32), np.zeros(3, np.float32), np.zeros(6, np.float32)
    else:
        i = rng.integers(len(seeds["expression"]))
        std = seeds["expression"].std(0) + 1e-3
        exp = seeds["expression"][i] * rng.uniform(0.5, 1.8) + rng.normal(0, 0.35, N_EXP) * std
        jaw = np.zeros(3, np.float32)
        if rng.random() < 0.75:
            jaw[0] = rng.uniform(0.0, 0.40)                   # independent opening
        jaw[1] = rng.normal(0, 0.03)
        eye = seeds["eye_pose"][i] + rng.normal(0, 0.05, 6)
        if rng.random() < 0.3:                                # blinks and squints need eye-region variety
            exp = exp + seeds["expression"][rng.integers(len(seeds["expression"]))] * rng.uniform(0.5, 1.5)
    params = {"expression": exp.astype(np.float32), "jaw_pose": jaw.astype(np.float32),
              "eye_pose": eye.astype(np.float32), "global_pose": global_from_pose(pose6)}
    return params, pose6


# ── rendering helpers (need the GPU) ─────────────────────────────────────────

def global_from_pose(pose6: np.ndarray) -> np.ndarray:
    """SemanticCode pose -> FLAME global rotation, exactly as the code path does it."""
    return ArkitToFlame.default()(np.zeros(52, np.float32), pose6)["global_pose"]


def avatar_neutral(r, tracker, avatar) -> NeutralCalibration:
    """This avatar's own resting blendshapes, from FLAME-zero renders at a few
    head poses: the avatar-side counterpart of the sender's calibration."""
    neutral = []
    for yaw in (-10, 0, 10):
        p6 = np.array([yaw, 0, 0, 0, 0, 0], np.float32)
        c = tracker.track(r.render_flame(avatar, {"global_pose": global_from_pose(p6)}), 0)
        if not c.no_face:
            neutral.append(c.blend)
    return NeutralCalibration.from_frames(np.array(neutral)) if neutral else NeutralCalibration.identity()


def collect_pairs(r, tracker, refs: list[str], seeds: dict, samples: int, rng: np.random.Generator,
                  pose_range: tuple[float, float, float], id_offset: int = 0,
                  names: dict | None = None) -> dict[str, np.ndarray]:
    X, E, J, Y, ident = [], [], [], [], []
    names = names or {}
    for k, spec in enumerate(refs):
        try:
            avatar = build_avatar(r, spec)
        except Exception as exc:                       # e.g. no face found by GAGAvatar_track
            print(f"  skip {names.get(spec, spec)}: {exc}")
            continue
        cal = avatar_neutral(r, tracker, avatar)
        t0, kept = time.perf_counter(), 0
        for n in range(samples):
            params, _ = sample(seeds, rng, global_from_pose, pose_range)
            c = tracker.track(r.render_flame(avatar, params), 0)
            if c.no_face:
                continue
            X.append(cal.apply(c.blend))
            E.append(params["expression"]); J.append(params["jaw_pose"]); Y.append(params["eye_pose"])
            ident.append(id_offset + k)
            kept += 1
            if (n + 1) % 200 == 0:
                print(f"  identity {id_offset + k} ({Path(names.get(spec, spec)).name}): {n + 1}/{samples}, "
                      f"{(time.perf_counter() - t0) / (n + 1) * 1000:.0f} ms/sample")
        print(f"identity {id_offset + k}: {kept} usable samples")
    return {"blend": np.array(X, np.float32), "expression": np.array(E, np.float32),
            "jaw_pose": np.array(J, np.float32), "eye_pose": np.array(Y, np.float32),
            "identity": np.array(ident, np.int32)}


# ── fit ──────────────────────────────────────────────────────────────────────

def fit(P: dict[str, np.ndarray], ridge: float, holdout: float, seed: int) -> ArkitToFlame:
    X = P["blend"]
    test = np.random.default_rng(seed + 1).random(len(X)) < holdout
    targets = {k: P[k] for k in ("expression", "jaw_pose", "eye_pose")}
    m = fit_linear_map(X, None, targets, ridge=ridge, mask=~test)
    pred = m(X[test])
    r2 = {k: float(1 - ((targets[k][test] - pred[k]) ** 2).sum()
                   / ((targets[k][test] - targets[k][test].mean(0)) ** 2).sum()) for k in targets}
    jy, jp = P["jaw_pose"][test, 0], pred["jaw_pose"][:, 0]
    m.meta.update(source="fit_map_synth (GAGAvatar analysis-by-synthesis)", samples=int(len(X)),
                  identities=int(len(np.unique(P["identity"]))), r2_holdout=r2,
                  jaw_open_corr=float(np.corrcoef(jy, jp)[0, 1]), jaw_open_slope=float(np.polyfit(jy, jp, 1)[0]))
    print("held-out R^2: " + ", ".join(f"{k} {v:.3f}" for k, v in r2.items())
          + f"; jaw opening corr {m.meta['jaw_open_corr']:.3f}, slope {m.meta['jaw_open_slope']:.2f}")
    return m


# ── closed loop on real codes: code -> map -> render -> MediaPipe -> code ────

def real_codes(code_files: list[str], n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n random face frames from real clips, each clip calibrated to its own
    neutral (what a sender transmits), with their real head poses."""
    B, P = [], []
    for f in code_files:
        a = load_npz(f)
        win = a.face & (a.t_ms >= 500) & (a.t_ms <= 6000)
        cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, win if win.any() else a.face)])
        B.append(cal.apply(a.blend[a.face])); P.append(a.pose[a.face])
    B, P = np.concatenate(B), np.concatenate(P)
    idx = rng.choice(len(B), size=min(n, len(B)), replace=False)
    return B[idx], P[idx]


def closed_loop(m: ArkitToFlame, r, tracker, avatars: list, blend: np.ndarray, pose: np.ndarray,
                arrays: dict | None = None) -> dict:
    """Per input channel: slope and correlation of what MediaPipe reads back
    from the render against what was sent. The input is exact (no measurement
    noise), so the slope is an unbiased loop gain; 1 = faithful.
    arrays: if given, filled with the raw "sent" and "back" frames (N, 52)."""
    sent, back = [], []
    for avatar, cal in avatars:
        for b, p in zip(blend, pose):
            params = dict(m(b, p))
            c = tracker.track(r.render_flame(avatar, params), 0)
            if c.no_face:
                continue
            sent.append(b); back.append(cal.apply(c.blend))
    sent, back = np.array(sent), np.array(back)
    if arrays is not None:
        arrays.update(sent=sent, back=back)
    out = {}
    for j, name in enumerate(ARKIT_52):
        if sent[:, j].std() < 0.03:
            continue                                  # the channel barely moves in real speech
        out[name] = {"slope": float(np.polyfit(sent[:, j], back[:, j], 1)[0]),
                     "corr": float(np.corrcoef(sent[:, j], back[:, j])[0, 1]), "std_in": float(sent[:, j].std())}
    return out


def correct_gains(m: ArkitToFlame, loop: dict, min_corr: float = 0.5, damping: float = 0.5,
                  deadband: tuple[float, float] = (0.85, 1.2),
                  lo: float = 0.5, hi: float = 3.0, symmetric: bool = False) -> tuple[ArkitToFlame, dict]:
    """Scale the map's input rows so each well-tracked channel's loop gain
    moves towards 1 (y = x W + b, so scaling row c = scaling input c).

    Damped (k = slope^-damping) and only outside the deadband. The mouth
    channels share FLAME directions, so full per-channel steps overshoot and
    oscillate: tried 6 Dec, the jaw went 0.65 -> 1.68 -> 0.67 in two rounds.
    Channels the loop cannot see reliably (corr < min_corr) are left alone.
    symmetric: a Left/Right pair gets one gain, sqrt(kL * kR) (an uncorrected
    side counts as 1), so a face is not made lopsided by the avatars' own
    asymmetry (the r1sym map, 7 Dec)."""
    applied = {}
    for name, s in loop.items():
        if s["corr"] < min_corr or s["slope"] <= 0 or deadband[0] <= s["slope"] <= deadband[1]:
            continue
        applied[name] = float(np.clip(s["slope"] ** -damping, lo, hi))
    if symmetric:
        for name in list(applied):
            for a, b in (("Left", "Right"), ("Right", "Left")):
                if name.endswith(a) and name[:-len(a)] + b in ARKIT_INDEX:
                    other = name[:-len(a)] + b
                    applied[name] = applied[other] = float(np.sqrt(applied[name] * applied.get(other, 1.0)))
                    break
    W = m.W.copy()
    for name, k in applied.items():
        W[ARKIT_INDEX[name], :] *= k
    applied = {name: round(k, 3) for name, k in applied.items()}
    out = ArkitToFlame(W, m.b, m.n_exp, use_pose=m.use_pose, head_rotation=m.head_rotation, meta=dict(m.meta))
    total = dict(out.meta.get("input_gain", {}))      # cumulative over rounds, for the record
    for name, k in applied.items():
        total[name] = round(total.get(name, 1.0) * k, 3)
    out.meta["input_gain"] = total
    return out, applied


def print_loop(loop: dict, title: str) -> None:
    keys = [k for k in ("jawOpen", "mouthLowerDownLeft", "mouthFunnel", "mouthPucker", "mouthSmileLeft",
                        "mouthStretchLeft", "mouthUpperUpLeft", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
                        "eyeLookOutLeft", "eyeSquintLeft", "browInnerUp", "browDownLeft") if k in loop]
    print(f"{title}: " + ", ".join(f"{k} {loop[k]['slope']:.2f}/{loop[k]['corr']:+.2f}" for k in keys)
          + "  (slope/corr)")


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", nargs="*", default=[], help="reference images, or clip.mp4#frame")
    ap.add_argument("--ref-dir", help="also every .jpg/.png in this folder (many identities, e.g. on the server)")
    ap.add_argument("--refs-from-tracked", help="also every tracked avatar (*.pt) in this folder "
                                                "(train.refiner.export_tracked): no tracker needed (Kaggle)")
    ap.add_argument("--codes", nargs="+", required=True, help="real code .npz files (globs ok): seeds + loop check")
    ap.add_argument("--samples", type=int, default=1200, help="renders per identity")
    ap.add_argument("--pose-range", type=float, nargs=3, default=(25.0, 12.0, 6.0), metavar=("YAW", "PITCH", "ROLL"),
                    help="uniform head-pose range in degrees (real calls reach yaw +-60)")
    ap.add_argument("--shard", default="0/1", help="k/n: this process renders refs[k::n] (run n in parallel)")
    ap.add_argument("--pairs", nargs="+", help="fit from saved _pairs.npz files (merged; no rendering)")
    ap.add_argument("--collect-only", action="store_true", help="render pairs, do not fit")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--loop", type=int, default=0, help="closed-loop check on this many real frames (GPU)")
    ap.add_argument("--loop-iters", type=int, default=0, help="gain-correction rounds after the check")
    ap.add_argument("--loop-refs", type=int, default=2, help="how many identities the loop check uses")
    ap.add_argument("--loop-sym", action="store_true", help="one gain per Left/Right pair (as the r1sym map)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    refs = list(args.refs)
    if args.ref_dir:
        refs += sorted(str(p) for p in Path(args.ref_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.refs_from_tracked:
        refs += [TRACKED + str(p) for p in sorted(Path(args.refs_from_tracked).glob("*.pt"))]
    names = {s: ref_name(s) for s in refs}
    k, n = (int(v) for v in args.shard.split("/"))
    code_files = sorted({f for g in args.codes for f in glob.glob(g)})
    rng = np.random.default_rng(args.seed + 1000 * k)

    r = tracker = None
    if args.pairs:
        parts = [np.load(p) for p in args.pairs]
        P = {key: np.concatenate([z[key] for z in parts]) for key in
             ("blend", "expression", "jaw_pose", "eye_pose", "identity")}
    else:
        if not refs:
            ap.error("give --refs and/or --ref-dir (or --pairs)")
        seeds = seed_params(code_files)
        print(f"{len(seeds['expression'])} seed frames from {len(code_files)} clips; "
              f"{len(refs[k::n])} identities in shard {k}/{n}")
        from semface.render import get_renderer
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        r = get_renderer("gagavatar", fp16=True)
        r.load()
        tracker = MediaPipeTracker(mode="image", smoothing=False)
        P = collect_pairs(r, tracker, refs[k::n], seeds, args.samples, rng, tuple(args.pose_range),
                          id_offset=k * 100000, names=names)
        suffix = f"_pairs{'' if n == 1 else f'_{k}of{n}'}.npz"
        pairs_path = out.with_name(out.stem + suffix)
        np.savez_compressed(pairs_path, **P, refs=np.array([names[s] for s in refs[k::n]]))
        print(f"pairs -> {pairs_path}")
        if args.collect_only:
            tracker.close()
            return 0

    m = fit(P, args.ridge, args.holdout, args.seed)
    m.meta["refs"] = [names[s] for s in refs]

    if args.loop:
        if r is None:
            from semface.render import get_renderer
            from semface.tracker.mediapipe_tracker import MediaPipeTracker
            r = get_renderer("gagavatar", fp16=True)
            r.load()
            tracker = MediaPipeTracker(mode="image", smoothing=False)
        if not refs:
            ap.error("the closed loop needs --refs for its avatars")
        avatars = []
        for spec in refs[:args.loop_refs]:
            av = build_avatar(r, spec)
            avatars.append((av, avatar_neutral(r, tracker, av)))
        # gains are estimated on one set of real frames and reported on another
        b_fit, p_fit = real_codes(code_files, args.loop, np.random.default_rng(args.seed + 7))
        b_eval, p_eval = real_codes(code_files, args.loop, np.random.default_rng(args.seed + 8))
        report = closed_loop(m, r, tracker, avatars, b_eval, p_eval)
        print_loop(report, "closed loop (eval frames), fitted map")
        m.meta["loop_before"] = {k: round(v["slope"], 3) for k, v in report.items()}
        for it in range(args.loop_iters):
            m, applied = correct_gains(m, closed_loop(m, r, tracker, avatars, b_fit, p_fit),
                                       symmetric=args.loop_sym)
            print(f"round {it + 1}: input gains {applied}")
            report = closed_loop(m, r, tracker, avatars, b_eval, p_eval)
            print_loop(report, f"closed loop (eval frames) after round {it + 1}")
        m.meta["loop_after"] = {k: round(v["slope"], 3) for k, v in report.items()}
    if tracker is not None:
        tracker.close()
    m.save(out)
    print(f"map -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
