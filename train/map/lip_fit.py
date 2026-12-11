"""Tune the ARKit->FLAME map so that the 3D face's lips go where the lips of real videos go.

The map in use was fitted on renders read back by MediaPipe. On real videos the 52 blendshapes predict the speaker's
lip opening at r = 0.89, but the avatar driven through the map shows it at 0.76 (train/map/real_eval.py): the map
loses it. Here the mouth rows of the map are trained directly. A frame's blendshapes go through the map into FLAME,
and FLAME's 20 lip landmarks (turned like the speaker's head, in a face frame fixed by the eyes) must move as the
speaker's 20 lip points do. FLAME is differentiable and needs no renderer, so this takes minutes.

Kept close to the old map: the rows of eyes and brows do not change, the rest of the face (eye, brow and nose
landmarks) must move as before, and the change in the expression coefficients is penalised, because GAGAvatar only
draws expressions like the ones it was trained on.

    python -m train.map.lip_fit data --out outputs/map_real/lips.npz            # CPU, HDTF train + val
    python -m train.map.lip_fit fit --data outputs/map_real/lips.npz --out outputs/map_real/map_lips.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.map.real_eval import PREP, corr  # noqa: E402

# the 68-point lips (48-59 outer, 60-67 inner) on MediaPipe's mesh, and the points the face frame stands on
MP_LIPS = [61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
MP_EYES = [33, 133, 362, 263]
MP_NOSE = 168
MP_CHIN = 152
F_LIPS = list(range(48, 68)) + [8]    # the 20 lip points, then the chin (so that the jaw drops, not only the lips)
F_EYES = [36, 39, 42, 45]
F_NOSE = 27
F_KEEP = list(range(17, 48))          # brows, nose, eyes
TOP, BOTTOM, LEFT, RIGHT = 14, 18, 12, 16   # inner lips, within the 20


def frame2d(p, eyes, nose, lib):
    """(..., N, 2) image points (y down) -> a frame fixed by the eye corners and the nose bridge, unit = eye distance."""
    e0, e1 = (p[..., eyes[0], :] + p[..., eyes[1], :]) / 2, (p[..., eyes[2], :] + p[..., eyes[3], :]) / 2
    o = (p[..., eyes[0], :] + p[..., eyes[1], :] + p[..., eyes[2], :] + p[..., eyes[3], :] + p[..., nose, :]) / 5
    x = e1 - e0
    s = (x * x).sum(-1) ** 0.5
    x = x / s[..., None]
    q = (p - o[..., None, :]) / s[..., None, None]
    return lib.stack([q[..., 0] * x[..., None, 0] + q[..., 1] * x[..., None, 1],
                      -q[..., 0] * x[..., None, 1] + q[..., 1] * x[..., None, 0]], -1)


def one_clip(args):
    d, n = args
    from train.data.records import load_tracked_refs
    z = np.load(d / "codes.npz", allow_pickle=True)
    refs, _ = load_tracked_refs(d / "refs_tracked.npz")
    if not refs:
        return None
    lm, pose, raw, nb = z["landmarks"][..., :2].astype(np.float32), z["raw_pose"], z["raw_blend"], z["neutral"]
    face = (z["flags"] & 1) == 0
    rest = z["neutral_idx"][face[z["neutral_idx"]]]
    if len(rest) < 10:
        return None
    p0 = np.median(pose[rest], 0)
    near = face & (np.abs(pose[:, 0] - p0[0]) < 8) & (np.abs(pose[:, 1] - p0[1]) < 6) & (np.abs(pose[:, 0]) < 22)
    idx = np.flatnonzero(near)
    if len(idx) < 100:
        return None
    idx = idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)]
    sel = MP_LIPS + MP_EYES + [MP_NOSE, MP_CHIN]
    p = lm[idx][:, sel] * z["src_size"].astype(np.float32)
    q = frame2d(p, [20, 21, 22, 23], 24, np)[:, [*range(20), 25]]
    x = np.clip((raw[idx] - nb) / np.maximum(1 - nb, 1e-3), 0, 1)
    return x.astype(np.float32), q.astype(np.float32), next(iter(refs.values()))["shapecode"].astype(np.float32), p0[:3].astype(np.float32), d.name


def data(args) -> None:
    ids = json.loads((PREP / "splits.json").read_text())["identities"]
    out = {}
    for split in ("train", "val"):
        dirs = []
        for d in sorted((PREP / "clips").iterdir()):
            if (d / "refs_tracked.npz").is_file():
                m = json.loads((d / "meta.json").read_text())
                if ids.get(f"{m['dataset']}/{m['identity']}") == split:
                    dirs.append(d)
        with Pool(args.workers) as pool:
            got = [g for g in pool.map(one_clip, [(d, args.per_clip) for d in dirs], chunksize=1) if g]
        out[f"{split}_x"] = np.concatenate([g[0] for g in got])
        out[f"{split}_lips"] = np.concatenate([g[1] for g in got])
        out[f"{split}_clip"] = np.concatenate([np.full(len(g[0]), i) for i, g in enumerate(got)])
        out[f"{split}_shape"] = np.stack([g[2].reshape(-1) for g in got])
        out[f"{split}_pose"] = np.stack([g[3] for g in got])
        print(split, len(got), "clips", len(out[f"{split}_x"]), "frames", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)


def fit(args) -> None:
    import torch

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.channels import ARKIT_52
    from semface.code.pose_utils import euler_to_matrix
    from semface.render.base import add_to_sys_path
    from semface.render._win_patches import apply_all
    add_to_sys_path(ROOT / "third_party" / "GAGAvatar")
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines.flame_model import FLAMEModel
    dev = args.device
    flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0).to(dev)
    z = np.load(args.data)
    old = ArkitToFlame.load(args.old)
    W0 = torch.from_numpy(old.W[:52, :103]).to(dev)
    b = torch.from_numpy(old.b[:103]).to(dev)
    mouth = torch.tensor([c.startswith(("jaw", "mouth", "cheek", "nose")) for c in ARKIT_52], device=dev)
    S = {}
    for sp in ("train", "val"):
        R = np.stack([euler_to_matrix(*p) for p in z[f"{sp}_pose"]]).astype(np.float32)
        S[sp] = {"x": torch.from_numpy(z[f"{sp}_x"]).to(dev), "lips": torch.from_numpy(z[f"{sp}_lips"]).to(dev),
                 "clip": torch.from_numpy(z[f"{sp}_clip"].astype(np.int64)).to(dev),
                 "shape": torch.from_numpy(z[f"{sp}_shape"]).to(dev), "R": torch.from_numpy(R).to(dev)}

    def landmarks(y, shape, R):
        pose = torch.cat([torch.zeros_like(y[:, 100:103]), y[:, 100:103]], 1)
        _, lmk = flame(shape_params=shape, expression_params=y[:, :100], pose_params=pose)
        p = torch.einsum("bij,bnj->bni", R, lmk[:, :68])
        eye = (lmk[:, F_EYES[2]] + lmk[:, F_EYES[3]] - lmk[:, F_EYES[0]] - lmk[:, F_EYES[1]]).norm(dim=-1) / 2
        depth = (lmk[:, 48:68, 2] - lmk[:, F_NOSE, 2][:, None]) / eye[:, None]     # how far the lips stick out
        return frame2d(torch.stack([p[..., 0], -p[..., 1]], -1), F_EYES, F_NOSE, torch), depth

    def centred(v, g):
        """(G*K, ...) -> minus its clip's mean; g = frames per clip."""
        v = v.reshape(-1, g, *v.shape[1:])
        return v - v.mean(1, keepdim=True)

    def evaluate(W, sp="val"):
        s, rows = S[sp], []
        with torch.no_grad():
            for c in range(len(s["shape"])):
                i = (s["clip"] == c).nonzero().flatten()
                q, _ = landmarks(s["x"][i] @ W + b, s["shape"][c][None].expand(len(i), -1), s["R"][c][None].expand(len(i), -1, -1))
                a, h = s["lips"][i].cpu().numpy(), q[:, F_LIPS].cpu().numpy()
                chin = (corr(a[:, 20, 1], h[:, 20, 1]), np.polyfit(a[:, 20, 1], h[:, 20, 1], 1)[0])
                a, h = a[:, :20], h[:, :20]
                a, h = a - a.mean(0), h - h.mean(0)
                fa = [a[:, BOTTOM, 1] - a[:, TOP, 1], a[:, 6, 0] - a[:, 0, 0]]
                fh = [h[:, BOTTOM, 1] - h[:, TOP, 1], h[:, 6, 0] - h[:, 0, 0]]
                rows.append([corr(a.ravel(), h.ravel()), np.linalg.norm(a - h, axis=-1).mean(),
                             corr(fa[0], fh[0]), np.polyfit(fa[0], fh[0], 1)[0], corr(fa[1], fh[1]), np.polyfit(fa[1], fh[1], 1)[0], *chin])
        m = np.nanmean(rows, 0)
        return f"lips r {m[0]:.3f} err {m[1]:.4f} | opening r {m[2]:.3f} x{m[3]:.2f} | width r {m[4]:.3f} x{m[5]:.2f} | chin r {m[6]:.3f} x{m[7]:.2f}"

    print("FLAME lips against real lips, val people")
    print("  old map        ", evaluate(W0), flush=True)
    rng = torch.Generator(device="cpu").manual_seed(0)
    s = S["train"]
    byclip = [(s["clip"] == c).nonzero().flatten() for c in range(len(s["shape"]))]
    G, K = 16, 32
    for lam in args.lam:
        dW = torch.zeros_like(W0, requires_grad=True)
        opt = torch.optim.Adam([dW], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
        for step in range(args.steps):
            cs = torch.randperm(len(byclip), generator=rng)[:G]
            i = torch.cat([byclip[c][torch.randint(len(byclip[c]), (K,), generator=rng).to(dev)] for c in cs])
            cc = cs.repeat_interleave(K).to(dev)
            x, shape, R = s["x"][i], s["shape"][cc], s["R"][cc]
            y0 = x @ W0 + b
            y = x @ (W0 + dW * mouth[:, None]) + b
            (q, depth), (q0, depth0) = landmarks(y, shape, R), landmarks(y0, shape, R)
            d = centred(q[:, F_LIPS], K) - centred(s["lips"][i], K)
            e = torch.sqrt((d ** 2).sum(-1) + 1e-6)
            lips, chin = e[..., :20].mean(), e[..., 20].mean()
            out = (depth - depth0).abs().mean()     # unseen from the front, so kept: pushed-out lips stay pushed out
            h, a = centred(q[:, F_LIPS], K), centred(s["lips"][i], K)
            opening = ((h[..., BOTTOM, 1] - h[..., TOP, 1]) - (a[..., BOTTOM, 1] - a[..., TOP, 1])).abs().mean()
            width = ((h[..., 6, 0] - h[..., 0, 0]) - (a[..., 6, 0] - a[..., 0, 0])).abs().mean()
            keep = torch.sqrt(((q[:, F_KEEP] - q0[:, F_KEEP]) ** 2).sum(-1) + 1e-8).mean()
            coef = ((y - y0) ** 2).mean()
            # Regression alone moves less than people do (it averages what it cannot predict), and a viewer sees that:
            # the size of the opening, width and chin movements must match too.
            amp = sum((u.std(1) - v.std(1)).abs().mean() for u, v in (
                (h[..., BOTTOM, 1] - h[..., TOP, 1], a[..., BOTTOM, 1] - a[..., TOP, 1]),
                (h[..., 6, 0] - h[..., 0, 0], a[..., 6, 0] - a[..., 0, 0]), (h[..., 20, 1], a[..., 20, 1])))
            loss = lips + chin + 0.5 * opening + 0.5 * width + keep + out + lam * coef + args.amp * amp
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        W = (W0 + dW * mouth[:, None]).detach()
        full = old.W.copy()
        full[:52, :103] = W.cpu().numpy()
        f = Path(args.out).with_name(Path(args.out).stem + f"_{lam:g}.npz")
        ArkitToFlame(full, old.b, old.n_exp, use_pose=old.use_pose, head_rotation=old.head_rotation,
                     meta={**old.meta, "lip_fit": f"HDTF train lips, lam {lam:g}"}).save(f)
        print(f"  lam {lam:<10g} ", evaluate(W), f"| coefficient change {float(((s['x'][:4000] @ (W - W0)) ** 2).mean() ** 0.5):.3f} "
              f"(old size {float(((s['x'][:4000] @ W0) ** 2).mean() ** 0.5):.3f}) -> {f.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", required=True)
    d.add_argument("--per-clip", type=int, default=250)
    d.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--old", default="weights/arkit_to_flame/gagavatar_synth.npz")
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--steps", type=int, default=2500)
    f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--amp", type=float, default=1.0, help="weight of matching the size of the movements")
    f.add_argument("--lam", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0])
    args = ap.parse_args()
    data(args) if args.cmd == "data" else fit(args)


if __name__ == "__main__":
    main()
