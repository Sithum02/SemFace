"""Fit ARKit->FLAME map candidates on real-face pairs (real_pairs.py), starting from the map fitted on renders.

Every candidate is linear (52 blendshapes -> 100 expression + 3 jaw; the 6 eye-pose columns and the offset stay the
old map's). Two choices vary:
  towards   ridge regression that pulls W towards the old map instead of towards zero: the real pairs change what they
            have evidence for, and nothing else
  rows      which inputs may change: "mouth" keeps the old rows for eyes and brows, which EMICA measures badly

    python -m train.map.real_fit --train outputs/map_real/train.npz --val outputs/map_real/val.npz --out outputs/map_real
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.arkit_to_flame import ArkitToFlame  # noqa: E402
from semface.code.channels import ARKIT_52  # noqa: E402


def load(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    parts = [np.load(f) for f in files]
    return (np.concatenate([z["blend"] for z in parts]).astype(np.float64),
            np.concatenate([np.concatenate([z["expression"], z["jaw_pose"]], 1) for z in parts]).astype(np.float64))


def r2(Y: np.ndarray, P: np.ndarray) -> float:
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--old", default="weights/arkit_to_flame/gagavatar_synth.npz")
    ap.add_argument("--out", default="outputs/map_real")
    ap.add_argument("--lam", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1])
    args = ap.parse_args()
    X, Y = load(args.train)
    Xv, Yv = load(args.val)
    old = ArkitToFlame.load(args.old)
    n = old.n_exp
    W0 = old.W[:52, : n + 3].astype(np.float64)
    # the old map may have an offset; the pairs are relative to rest, so only the slopes are compared
    mouth = np.array([c.startswith(("jaw", "mouth", "cheek", "nose", "tongue")) for c in ARKIT_52])
    print(len(X), "train pairs,", len(Xv), "val pairs; old map R2 on val: expression",
          round(r2(Yv[:, :n], Xv @ W0[:, :n]), 3), "jaw", round(r2(Yv[:, n:], Xv @ W0[:, n:]), 3))
    XtX = X.T @ X / len(X)
    for rows in ("all", "mouth"):
        for lam in args.lam:
            W = W0.copy()
            c = np.ones(52, bool) if rows == "all" else mouth
            R = Y - X @ W0                                        # what the old map leaves
            W[c] += np.linalg.solve(XtX[np.ix_(c, c)] + lam * np.eye(c.sum()), X[:, c].T @ R / len(X))
            full = old.W.copy()
            full[:52, : n + 3] = W
            m = ArkitToFlame(full, old.b, n, use_pose=old.use_pose, head_rotation=old.head_rotation,
                             meta={**old.meta, "real_pairs": f"{len(X)} HDTF train frames (EMICA), rows {rows}, lam {lam:g}"})
            f = Path(args.out) / f"map_{rows}_{lam:g}.npz"
            m.save(f)
            print(f"{rows:5s} lam {lam:g}: val R2 expression {r2(Yv[:, :n], Xv @ W[:, :n]):.3f} jaw "
                  f"{r2(Yv[:, n:], Xv @ W[:, n:]):.3f}; |W| {np.linalg.norm(W):.1f} (old {np.linalg.norm(W0):.1f}) -> {f.name}")


if __name__ == "__main__":
    main()
