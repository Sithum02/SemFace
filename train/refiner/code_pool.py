"""A pool of FLAME codes for distillation (train.py --pairs), from map pairs
files: the codes the live call produces (the map applied to the ARKit
blendshapes MediaPipe read back from renders) and, optionally, the sampled
FLAME codes themselves (wider coverage).

Why (8 Dec 2026): v1-v4 sampled from 2,400 rows of the first map's pairs. Map
v2 (outputs/map_v2, Kaggle) has 80,000 pairs on 32 public faces, and it is the
live map from 8 Dec, so its outputs are what the receiver's refiner now sees.

    python -m train.refiner.code_pool --pairs "outputs/map_v2/gagavatar_synth_v2_pairs_*of2.npz" \\
        --map weights/arkit_to_flame/gagavatar_synth.npz --sampled 0.5 \\
        --also outputs/refiner/server_seed/flame_codes.npz --out outputs/refiner/server_seed/flame_codes_v2.npz

Only FLAME rows are written (no reference names, no blendshapes), so the file
is safe to copy to the server.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KEYS = ("expression", "jaw_pose", "eye_pose")
N_EXP = 100


def _pad(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, np.float32)
    return np.pad(e, ((0, 0), (0, N_EXP - e.shape[1]))) if e.shape[1] < N_EXP else e[:, :N_EXP]


def build_pool(pair_files: list[str], map_path: str | Path, sampled: float = 0.5,
               also: list[str] = (), seed: int = 0) -> dict[str, np.ndarray]:
    """Rows: map(blend) for every pair, a `sampled` fraction of the pairs'
    own FLAME codes, and every row of the `also` files."""
    from semface.code.arkit_to_flame import ArkitToFlame
    mapping = ArkitToFlame.load(map_path)
    rng = np.random.default_rng(seed)
    parts: list[dict[str, np.ndarray]] = []
    for f in pair_files:
        z = np.load(f)
        out = mapping(z["blend"])
        parts.append({"expression": _pad(out["expression"]), "jaw_pose": out["jaw_pose"],
                      "eye_pose": out["eye_pose"]})
        if sampled > 0:
            idx = np.flatnonzero(rng.random(len(z["blend"])) < sampled)
            parts.append({"expression": _pad(z["expression"][idx]), "jaw_pose": z["jaw_pose"][idx],
                          "eye_pose": z["eye_pose"][idx]})
    for f in also:
        z = np.load(f)
        parts.append({"expression": _pad(z["expression"]), "jaw_pose": z["jaw_pose"], "eye_pose": z["eye_pose"]})
    return {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in KEYS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True, help="map pairs files (globs ok)")
    ap.add_argument("--map", required=True, help="the live ARKit->FLAME map")
    ap.add_argument("--sampled", type=float, default=0.5, help="fraction of the sampled FLAME codes to add too")
    ap.add_argument("--also", nargs="*", default=[], help="FLAME code files to append (e.g. the old pool)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    files = sorted({f for g in args.pairs for f in glob.glob(os.path.expanduser(g))})
    if not files:
        ap.error("no pairs files")
    pool = build_pool(files, args.map, args.sampled, args.also, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **pool)
    jaw = pool["jaw_pose"][:, 0]
    print(f"{len(jaw)} codes from {len(files)} pairs files (+{len(args.also)} more) -> {out}; "
          f"|expression| p50 {np.median(np.abs(pool['expression']).sum(1)):.2f}, jaw open p50/p95 "
          f"{np.median(jaw):.3f}/{np.percentile(jaw, 95):.3f} rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
