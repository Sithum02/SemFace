"""The sender's lip correction: change the mouth values it sends until the drawn lips go where its own lips are.

MediaPipe gives both blendshapes and lip points. The blendshapes are coarse: through the map, the avatar's mouth follows
the speaker's at r = 0.72 (lip points) on unseen people. The points know better. Here a small network takes the
calibrated blendshapes and how far the lip points are from their rest, and gives a correction of the mouth values,
trained through the frozen map and FLAME (as lip_fit) on HDTF train people. Only the sender changes: the code, the
packets and the receiver stay the same. The points are turned to face the camera first, so head turns do not count.

    python -m train.map.lip_refine data --out outputs/map_real/lips3.npz
    python -m train.map.lip_refine fit --data outputs/map_real/lips3.npz --out outputs/map_real/lip_refine.npz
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

from train.map.lip_fit import BOTTOM, F_EYES, F_KEEP, F_LIPS, F_NOSE, TOP, frame2d  # noqa: E402
from train.map.real_eval import PREP, corr  # noqa: E402


def one_clip(args):
    d, n = args
    from semface.code.lip_refine import lip_points
    from train.data.records import load_tracked_refs
    with np.load(d / "codes.npz", allow_pickle=True) as f:
        z = {k: f[k] for k in ("flags", "neutral_idx", "neutral", "raw_pose", "raw_blend", "landmarks", "src_size")}
    refs, _ = load_tracked_refs(d / "refs_tracked.npz")
    if not refs:
        return None
    face = (z["flags"] & 1) == 0
    rest = z["neutral_idx"][face[z["neutral_idx"]]]
    idx = np.flatnonzero(face & (np.abs(z["raw_pose"][:, 0]) < 35))
    if len(rest) < 10 or len(idx) < 100:
        return None
    w, h = z["src_size"]
    pts = lambda ii: np.stack([lip_points(z["landmarks"][i], z["raw_pose"][i, :3], w, h) for i in ii])   # noqa: E731
    l0 = np.median(pts(rest), 0)
    idx = idx[np.linspace(0, len(idx) - 1, min(n, len(idx))).astype(int)]
    x = np.clip((z["raw_blend"][idx] - z["neutral"]) / np.maximum(1 - z["neutral"], 1e-3), 0, 1)
    return (x.astype(np.float32), (pts(idx) - l0).astype(np.float32), next(iter(refs.values()))["shapecode"].astype(np.float32),
            z["raw_pose"][idx, :3].astype(np.float32))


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
        out[f"{split}_d"] = np.concatenate([g[1] for g in got])
        out[f"{split}_clip"] = np.concatenate([np.full(len(g[0]), i) for i, g in enumerate(got)])
        out[f"{split}_shape"] = np.stack([g[2].reshape(-1) for g in got])
        out[f"{split}_pose"] = np.concatenate([g[3] for g in got])
        print(split, len(got), "clips", len(out[f"{split}_x"]), "frames", flush=True)
    np.savez_compressed(args.out, **out)


def fit(args) -> None:
    import torch

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.channels import ARKIT_52
    from semface.code.lip_refine import LipRefiner
    from semface.render._win_patches import apply_all
    from semface.render.base import add_to_sys_path
    add_to_sys_path(ROOT / "third_party" / "GAGAvatar")
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines.flame_model import FLAMEModel
    dev = args.device
    flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0).to(dev)
    m = ArkitToFlame.load(args.map)
    W, b = torch.from_numpy(m.W[:52, :103]).to(dev), torch.from_numpy(m.b[:103]).to(dev)
    cx, cy = (torch.from_numpy(np.asarray(v, np.float32)).to(dev) if v is not None else None for v in (m.curve_x, m.curve_y))
    mouth = [i for i, c in enumerate(ARKIT_52) if c.startswith(("jaw", "mouth", "cheekPuff"))]
    M = torch.tensor(mouth, device=dev)
    z = np.load(args.data)
    S = {}
    for sp in ("train", "val"):
        x = torch.from_numpy(np.asarray(m.apply_curves(z[f"{sp}_x"]), np.float32)).to(dev)     # the eyes' curve: not the mouth
        S[sp] = {"x": x, "d": torch.from_numpy(z[f"{sp}_d"]).to(dev), "clip": torch.from_numpy(z[f"{sp}_clip"].astype(np.int64)).to(dev),
                 "shape": torch.from_numpy(z[f"{sp}_shape"]).to(dev)}

    def landmarks(x, shape):
        y = x @ W + b
        pose = torch.cat([torch.zeros_like(y[:, 100:103]), y[:, 100:103]], 1)
        _, lmk = flame(shape_params=shape, expression_params=y[:, :100], pose_params=pose)
        eye = (lmk[:, F_EYES[2]] + lmk[:, F_EYES[3]] - lmk[:, F_EYES[0]] - lmk[:, F_EYES[1]]).norm(dim=-1) / 2
        depth = (lmk[:, 48:68, 2] - lmk[:, F_NOSE, 2][:, None]) / eye[:, None]
        return frame2d(torch.stack([lmk[:, :68, 0], -lmk[:, :68, 1]], -1), F_EYES, F_NOSE, torch), depth, y

    net = torch.nn.Sequential(torch.nn.Linear(52 + 42, args.width), torch.nn.Tanh(), torch.nn.Linear(args.width, args.width), torch.nn.Tanh(),
                              torch.nn.Linear(args.width, len(mouth))).to(dev)
    torch.nn.init.zeros_(net[-1].weight), torch.nn.init.zeros_(net[-1].bias)

    nothing = torch.zeros(1, 52 + 42, device=dev)

    def refine(x, d):
        v = x[:, M] + net(torch.cat([x, 8 * d.flatten(1)], 1)) - net(nothing)     # a face at rest stays at rest
        v = v.clamp(0, 1) + 0.05 * (v - v.clamp(0, 1))          # the clip, with a little slope outside
        return x.index_copy(1, M, v)

    def stats(a, h):
        a, h = a - a.mean(0), h - h.mean(0)
        o = (a[:, BOTTOM, 1] - a[:, TOP, 1], h[:, BOTTOM, 1] - h[:, TOP, 1])
        w = (a[:, 6, 0] - a[:, 0, 0], h[:, 6, 0] - h[:, 0, 0])
        return [corr(a[:, :20].ravel(), h[:, :20].ravel()), np.linalg.norm(a - h, axis=-1)[:, :20].mean(), corr(*o), np.polyfit(*o, 1)[0],
                corr(*w), np.polyfit(*w, 1)[0]]

    def evaluate(on, sp="val"):
        s, rows = S[sp], []
        with torch.no_grad():
            for c in range(len(s["shape"])):
                i = (s["clip"] == c).nonzero().flatten()
                x = refine(s["x"][i], s["d"][i]).clamp(0, 1) if on else s["x"][i]
                q, *_ = landmarks(x, s["shape"][c][None].expand(len(i), -1))
                rows.append(stats(s["d"][i].cpu().numpy(), q[:, F_LIPS].cpu().numpy()))
        v = np.nanmean(rows, 0)
        return f"lips r {v[0]:.3f} err {v[1]:.4f} | opening r {v[2]:.3f} x{v[3]:.2f} | width r {v[4]:.3f} x{v[5]:.2f}"

    print("FLAME lips against real lips, val people\n  blendshapes alone", evaluate(False), flush=True)
    rng = torch.Generator(device="cpu").manual_seed(0)
    torch.manual_seed(0)
    s = S["train"]
    byclip = [(s["clip"] == c).nonzero().flatten() for c in range(len(s["shape"]))]
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    G, K = 16, 32
    dist = lambda v: torch.sqrt((v ** 2).sum(-1) + 1e-6)                # noqa: E731
    cen = lambda v: v.reshape(G, K, *v.shape[1:]) - v.reshape(G, K, *v.shape[1:]).mean(1, keepdim=True)    # noqa: E731
    for step in range(args.steps):
        cs = torch.randperm(len(byclip), generator=rng)[:G]
        i = torch.cat([byclip[c][torch.randint(len(byclip[c]), (K,), generator=rng).to(dev)] for c in cs])
        shape = s["shape"][cs.repeat_interleave(K).to(dev)]
        x, d = s["x"][i], s["d"][i]
        x1 = refine(x, d + args.noise * torch.randn_like(d))
        q, depth, y = landmarks(x1, shape)
        with torch.no_grad():
            q0, depth0, y0 = landmarks(x, shape)
            r0, *_ = landmarks(x.index_fill(1, M, 0.0), shape)          # the mouth at rest
        h = q[:, F_LIPS]
        a = r0[:, F_LIPS] + args.gain * d
        hc, ac = cen(h), cen(a)
        lips = dist(hc - ac)[..., :20].mean() + 0.5 * dist(hc - ac)[..., 20].mean() + 0.5 * dist(h - a)[:, :20].mean()
        op = lambda v: v[..., BOTTOM, 1] - v[..., TOP, 1]               # noqa: E731
        wd = lambda v: v[..., 6, 0] - v[..., 0, 0]                      # noqa: E731
        size = (op(hc) - op(ac)).abs().mean() + (wd(hc) - wd(ac)).abs().mean() + (op(h) - op(a)).abs().mean()
        amp = sum((u.std(1) - v.std(1)).abs().mean() for u, v in ((op(hc), op(ac)), (wd(hc), wd(ac))))
        keep = dist(q[:, F_KEEP] - q0[:, F_KEEP]).mean()
        out = (depth - depth0).abs().mean()
        loss = lips + 0.5 * size + 0.5 * amp + keep + out + args.lam * ((y - y0) ** 2).mean() + args.lam_x * ((x1 - x) ** 2).sum(1).mean()
        loss = loss + args.l1 * (x1 - x).abs().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 499:
            print(f"  step {step + 1:5d} loss {float(loss.detach()):.4f}  val {evaluate(True)}", flush=True)
    with torch.no_grad():
        v = S["val"]
        dx = refine(v["x"], v["d"]).clamp(0, 1) - v["x"]
        same = v["clip"][1:] == v["clip"][:-1]
        print(f"  mean |correction| {float(dx[:, M].abs().mean()):.3f}, coefficients moved "
              f"{float(((dx @ W) ** 2).mean() ** 0.5):.3f} (their size {float(((v['x'] @ W) ** 2).mean() ** 0.5):.3f}), frames {int(same.sum())}")
    with torch.no_grad():
        net[-1].bias -= net(nothing)[0]
    LipRefiner(mouth, [(l.weight.detach().cpu().numpy(), l.bias.detach().cpu().numpy()) for l in net if hasattr(l, "weight")]).save(args.out)
    print("wrote", args.out)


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
    f.add_argument("--map", default="weights/arkit_to_flame/gagavatar_synth.npz")
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--width", type=int, default=96)
    f.add_argument("--steps", type=int, default=4000)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--noise", type=float, default=0.003, help="noise on the lip points while training (eye distances)")
    f.add_argument("--gain", type=float, default=1.0, help="how far the lips should move, times the real ones (the renderer draws a little less)")
    f.add_argument("--lam", type=float, default=0.01, help="cost of changing the expression coefficients")
    f.add_argument("--l1", type=float, default=0.0, help="cost of changing many of them: every value that moves is sent")
    f.add_argument("--lam-x", type=float, default=0.01, help="cost of changing the mouth values")
    args = ap.parse_args()
    data(args) if args.cmd == "data" else fit(args)


if __name__ == "__main__":
    main()
