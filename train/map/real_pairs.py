"""Real-face pairs for the ARKit->FLAME map: MediaPipe's blendshapes and EMICA's FLAME parameters on the same frames.

The map in use (tools/fit_map_synth.py) was fitted on renders only: random FLAME expressions, drawn by GAGAvatar and
read back by MediaPipe. It never saw how real mouths move, and MediaPipe reads a drawn face less well than a real
one. GAGAvatar was trained on expressions measured by EMICA on real videos, so EMICA's parameters for a real frame
are exactly what its renderer expects for that face. Here both are measured on the frames of public HDTF clips.

  x = blendshapes relative to the speaker's resting face (what a sender sends), 52
  y = EMICA expression (100) and jaw pose (3), minus the speaker's own resting values (identity leaks into them)

    python -m train.map.real_pairs --split train --out outputs/map_real/train.npz --gpu 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREP = Path("/home/pasindu/semface_data/hdtf/prep")
# MediaPipe points that span what the 68-point face box spans: face oval (jaw) and eyebrows
OVAL = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]


def emica(device: str):
    from semface.render.base import add_to_sys_path
    from semface.render._win_patches import apply_all
    add_to_sys_path(ROOT / "third_party" / "GAGAvatar")
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines.emica_encoder import EmicaEncoder
    e = EmicaEncoder(device=device)
    e._init_models()
    return e


def crop224(frame: np.ndarray, lms: np.ndarray) -> np.ndarray:
    """GAGAvatar_track's EMICA input: a square around the 68-point box, 1.375x its mean side, 224 px."""
    import cv2
    h, w = frame.shape[:2]
    pts = lms[OVAL + BROWS, :2] * (w, h)
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    side = int((x1 - x0 + y1 - y0) / 2 * 1.1 * 1.25)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x, y = int(cx - side / 2), int(cy - side / 2)
    pad = max(0, -x, -y, x + side - w, y + side - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    return cv2.resize(frame[y + pad:y + pad + side, x + pad:x + pad + side], (224, 224), interpolation=cv2.INTER_AREA)


def main() -> None:
    import cv2
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="train")
    ap.add_argument("--prep", type=Path, default=PREP)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-clip", type=int, default=200)
    ap.add_argument("--neutral", type=int, default=30, help="resting frames per clip")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="k/n: only every n-th clip, from the k-th")
    ap.add_argument("--check", help="write a grid of the 224 crops here")
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    enc = emica(dev)
    ids = json.loads((args.prep / "splits.json").read_text())
    dirs = [d for d in sorted((args.prep / "clips").iterdir()) if (d / "codes.npz").is_file()]
    split_of = ids.get("identities", {})
    out = {k: [] for k in ("blend", "expression", "jaw_pose", "identity", "clip", "pose")}
    names, shown, n = [], [], 0
    k0, n0 = (int(v) for v in args.shard.split("/"))
    for d in dirs[k0::n0]:
        meta = json.loads((d / "meta.json").read_text())
        if split_of.get(f"{meta['dataset']}/{meta['identity']}") != args.split:
            continue
        if args.limit and n >= args.limit:
            break
        z = np.load(d / "codes.npz", allow_pickle=True)
        face = (z["flags"] & 1) == 0
        good = np.flatnonzero(face)
        rest = z["neutral_idx"][face[z["neutral_idx"]]]
        if len(good) < 100 or len(rest) < 5:
            continue
        rest = rest[np.linspace(0, len(rest) - 1, min(args.neutral, len(rest))).astype(int)]
        talk = good[np.linspace(0, len(good) - 1, min(args.per_clip, len(good))).astype(int)]
        want = sorted(set(rest) | set(talk))
        cap, imgs, i, k = cv2.VideoCapture(str(d / "crop512.mp4")), {}, 0, 0
        while k < len(want):
            ok = cap.grab()
            if not ok:
                break
            if i == want[k]:
                ok, f = cap.retrieve()
                # landmarks are normalised to the source frame; crop_box = (x, y, size) of the crop in it
                lm = z["landmarks"][i][:, :2].astype(np.float32) * z["src_size"]
                imgs[i] = crop224(f[..., ::-1], (lm - z["crop_box"][i][:2]) / z["crop_box"][i][2])
                k += 1
            i += 1
        cap.release()
        keys = sorted(imgs)
        exp, jaw = {}, {}
        for s in range(0, len(keys), 64):
            part = keys[s:s + 64]
            x = torch.from_numpy(np.stack([imgs[j] for j in part])).permute(0, 3, 1, 2).float().to(dev) / 255
            e = enc.expression_encoder.encode(x)["expcode"].cpu().numpy()
            j3 = enc.deca_encoder.encode(x)["jawpose"].cpu().numpy()
            for q, j in enumerate(part):
                exp[j], jaw[j] = e[q], j3[q]
        rest = [j for j in rest if j in exp]
        talk = [j for j in talk if j in exp]
        e0, j0 = np.mean([exp[j] for j in rest], 0), np.mean([jaw[j] for j in rest], 0)
        nb = z["neutral"]
        out["blend"].append(np.clip((z["raw_blend"][talk] - nb) / np.maximum(1 - nb, 1e-3), 0, 1))
        out["expression"].append(np.array([exp[j] for j in talk]) - e0)
        out["jaw_pose"].append(np.array([jaw[j] for j in talk]) - j0)
        out["pose"].append(z["raw_pose"][talk])
        out["identity"].append(np.full(len(talk), len(names)))
        out["clip"].append(np.full(len(talk), n))
        names.append(d.name)
        n += 1
        if len(shown) < 24:
            shown += [imgs[j] for j in talk[:: max(1, len(talk) // 4)]][:4]
        if n % 20 == 0:
            print(n, "clips", sum(map(len, out["blend"])), "pairs", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, names=np.array(names), **{k: np.concatenate(v).astype(np.float32) for k, v in out.items()})
    print(n, "clips,", sum(map(len, out["blend"])), "pairs ->", args.out)
    if args.check and shown:
        g = np.concatenate([np.concatenate(shown[r:r + 8], 1) for r in range(0, len(shown) // 8 * 8, 8)], 0)
        cv2.imwrite(args.check, g[..., ::-1])


if __name__ == "__main__":
    main()
