"""Eyes and brows that leave the mouth alone.

The map's eye and brow rows were fitted on renders, where every channel moves at once, so they also carry some mouth:
a full blink raised the avatar's lips by 3 % of the eye distance and parted them by 4.5 % (8 HDTF val people), which a
viewer sees as a twitch of the mouth at every blink. Here those rows are trained through FLAME (as in lip_fit) so that
the lips and chin stay where the mouth channels alone put them, while the eyelids, brows and nose still go where the
old map put them. The mouth rows and the blink curve do not change.

    python -m train.map.eye_fit --data outputs/map_real/lips2.npz --out weights/arkit_to_flame/gagavatar_synth_v3c.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.map.blink_eval import BL  # noqa: E402
from train.map.lip_fit import F_EYES, F_KEEP, F_LIPS, F_NOSE, frame2d  # noqa: E402

F_LIDS = [37, 38, 40, 41, 43, 44, 46, 47]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="lip_fit's data")
    ap.add_argument("--old", default="weights/arkit_to_flame/gagavatar_synth.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", nargs="+", default=["eye", "brow"], help="the channels to train, by how their names begin")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lam", type=float, default=0.01, help="cost of changing the expression coefficients")
    args = ap.parse_args()
    import torch

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.channels import ARKIT_52
    from semface.code.pose_utils import euler_to_matrix
    from semface.render._win_patches import apply_all
    from semface.render.base import add_to_sys_path
    add_to_sys_path(ROOT / "third_party" / "GAGAvatar")
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines.flame_model import FLAMEModel
    dev = args.device
    flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0).to(dev)
    old = ArkitToFlame.load(args.old)
    z = np.load(args.data)
    W0 = torch.from_numpy(old.W[:52, :103]).to(dev)
    b = torch.from_numpy(old.b[:103]).to(dev)
    upper = torch.tensor([c.startswith(tuple(args.rows)) for c in ARKIT_52], device=dev)
    S = {}
    for sp in ("train", "val"):
        # what the map's rows multiply: the codes after the blink curve
        S[sp] = {"x": torch.from_numpy(old.apply_curves(z[f"{sp}_x"])).to(dev), "shape": torch.from_numpy(z[f"{sp}_shape"]).to(dev),
                 "clip": torch.from_numpy(z[f"{sp}_clip"].astype(np.int64)).to(dev),
                 "R": torch.from_numpy(np.stack([euler_to_matrix(*p) for p in z[f"{sp}_pose"]]).astype(np.float32)).to(dev)}

    def points(y, shape, R):
        pose = torch.cat([torch.zeros_like(y[:, 100:103]), y[:, 100:103]], 1)
        _, lmk = flame(shape_params=shape, expression_params=y[:, :100], pose_params=pose)
        p = torch.einsum("bij,bnj->bni", R, lmk[:, :68])
        eye = (lmk[:, F_EYES[2]] + lmk[:, F_EYES[3]] - lmk[:, F_EYES[0]] - lmk[:, F_EYES[1]]).norm(dim=-1) / 2
        depth = (lmk[:, 48:68, 2] - lmk[:, F_NOSE, 2][:, None]) / eye[:, None]
        return frame2d(torch.stack([p[..., 0], -p[..., 1]], -1), F_EYES, F_NOSE, torch), depth

    def dist(a, c):
        return torch.sqrt(((a - c) ** 2).sum(-1) + 1e-8).mean()

    def blink_report(W, name):
        """What a full blink does: the lips' shift, the mouth's opening, and how far the lids close."""
        s = S["val"]
        n = len(s["shape"])
        x = torch.zeros(n, 52, device=dev)
        with torch.no_grad():
            q0, _ = points(x @ W + b, s["shape"], s["R"])
            x[:, BL] = 1.0
            q1, _ = points(x @ W + b, s["shape"], s["R"])
        lid = lambda q: (q[:, [41, 40, 47, 46], 1] - q[:, [37, 38, 43, 44], 1]).mean()   # noqa: E731
        gap = lambda q: (q[:, 66, 1] - q[:, 62, 1]).mean()                               # noqa: E731
        print(f"  {name:8s} full blink: lips move {float(dist(q0[:, F_LIPS], q1[:, F_LIPS])):.4f}, part by "
              f"{float(gap(q1) - gap(q0)):+.4f}; lid gap {float(lid(q0)):.3f} -> {float(lid(q1)):.3f}", flush=True)

    blink_report(W0, "before")
    rng = torch.Generator(device="cpu").manual_seed(0)
    s = S["train"]
    dW = torch.zeros_like(W0, requires_grad=True)
    opt = torch.optim.Adam([dW], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    mask = upper[:, None].float()
    for step in range(args.steps):
        i, j = (torch.randint(len(s["x"]), (384,), generator=rng).to(dev) for _ in range(2))
        x = torch.where(upper, s["x"][j], s["x"][i])            # one frame's mouth with another's eyes and brows,
        u = torch.rand(384, 3, generator=rng).to(dev)
        x[:, BL] = torch.where(u[:, :1] < 0.5, u[:, 1:2], x[:, BL])     # blinks,
        k = torch.where(upper, 0.5 + 1.5 * u[:, 2:], torch.ones_like(x))
        x = torch.clamp(x * k, 0, 1)                            # and small or strong expressions
        shape, R = s["shape"][s["clip"][i]], s["R"][s["clip"][i]]
        y0, y = x @ W0 + b, x @ (W0 + dW * mask) + b
        with torch.no_grad():
            q0, _ = points(y0, shape, R)
            qm, dm = points((x * ~upper) @ W0 + b, shape, R)    # the mouth channels alone
        q, depth = points(y, shape, R)
        loss = 2 * dist(q[:, F_LIPS], qm[:, F_LIPS]) + (depth - dm).abs().mean() \
            + dist(q[:, F_KEEP], q0[:, F_KEEP]) + 2 * dist(q[:, F_LIDS], q0[:, F_LIDS]) + args.lam * ((y - y0) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps - 1:
            print(f"  step {step:5d}  lips off by {float(dist(q[:, F_LIPS], qm[:, F_LIPS])):.4f} (before: "
                  f"{float(dist(q0[:, F_LIPS], qm[:, F_LIPS])):.4f})  eyes and brows off by {float(dist(q[:, F_KEEP], q0[:, F_KEEP])):.4f}  "
                  f"lids {float(dist(q[:, F_LIDS], q0[:, F_LIDS])):.4f}", flush=True)
    W = (W0 + dW * mask).detach()
    blink_report(W, "after")
    full = old.W.copy()
    full[:52, :103] = W.cpu().numpy()
    ArkitToFlame(full, old.b, old.n_exp, use_pose=old.use_pose, head_rotation=old.head_rotation, curve_x=old.curve_x,
                 curve_y=old.curve_y, meta={**old.meta, "eye_fit": "eye and brow rows that leave the lips alone"}).save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
