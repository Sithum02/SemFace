"""ARKit->FLAME maps scored on real videos: does the drawn face do what the real face did?

For each HDTF clip (people no map or refiner was fitted on: the val or test split), the avatar is built from the
clip's own reference photo and driven with the codes a sender would send for random frames. MediaPipe then reads the
drawn face, and both readings of the same moment are compared:

  lips   the 40 lip points, in a face frame fixed by the eyes and nose bridge (units: eye distance), relative to the
         clip's mean: correlation and mean error; also the opening (inner lips) and the mouth width
  blend  per blendshape: correlation and slope against the camera's reading

    python -m train.map.real_eval --maps now=weights/arkit_to_flame/gagavatar_synth.npz new=... --split val --clips 12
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
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87,
        14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
STABLE = [33, 133, 362, 263, 168, 6, 197, 195]   # eye corners, nose bridge
KEYS = ("jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
        "mouthRollLower", "mouthRollUpper", "mouthShrugUpper", "mouthPressLeft", "mouthLowerDownLeft", "mouthUpperUpLeft",
        "mouthFrownLeft", "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "browInnerUp", "browDownLeft", "browOuterUpLeft")
MOUTH = [k for k in KEYS if k.startswith(("jaw", "mouth"))]


def face_frame(lm: np.ndarray, w: float, h: float) -> np.ndarray:
    """All points in a frame fixed by the stable ones: origin their mean, x along the eyes, unit = eye distance."""
    p = lm[:, :2].astype(np.float64) * (w, h)
    eyes = (p[[33, 133]].mean(0), p[[362, 263]].mean(0))
    x = eyes[1] - eyes[0]
    s = np.linalg.norm(x)
    x = x / s
    R = np.array([[x[0], x[1]], [-x[1], x[0]]])
    return (p - p[STABLE].mean(0)) @ R.T / s


def lip_features(f: np.ndarray) -> np.ndarray:
    return np.array([f[14, 1] - f[13, 1], f[291, 0] - f[61, 0]])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", nargs="+", required=True, help="NAME=map.npz; NAME_raw: without the sender's smoothing, NAME_old: with the one before 11 Dec, "
                    "NAME_lip: with the sender's lip correction")
    ap.add_argument("--split", default="val")
    ap.add_argument("--prep", type=Path, default=PREP)
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--student", default="weights/refiner/student_v5.pt")
    ap.add_argument("--lip-refine", nargs="+", default=["weights/lip_refine.npz"], help="for NAME_lip, NAME_lip1, NAME_lip2, ...")
    ap.add_argument("--out", default="outputs/map_real/eval.json")
    ap.add_argument("--emica", action="store_true", help="also the ceiling: EMICA's expression and jaw of every real "
                    "frame, not through any map (eyes and the resting offset from the first map)")
    ap.add_argument("--sheet", help="write a picture: real frame | each map, a few frames per clip")
    args = ap.parse_args()
    import cv2

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.calibration import NeutralCalibration
    from semface.code.channels import ARKIT_INDEX
    from semface.render import get_renderer
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from tools.fit_map_synth import avatar_neutral
    from train.data.records import load_tracked_refs
    from semface.tracker.smoothing import smooth_blend
    maps = {s.partition("=")[0]: ArkitToFlame.load(s.partition("=")[2]) for s in args.maps}
    first = next(iter(maps.values()))
    if args.emica:
        from train.map.real_pairs import crop224, emica
        enc = emica("cuda:0")
        maps["emica"] = None
    r = get_renderer("gagavatar", fp16=True, refiner_ckpt=Path(args.student))
    r.load()
    tr = MediaPipeTracker(mode="image", smoothing=False)
    ids = json.loads((args.prep / "splits.json").read_text())["identities"]
    dirs, seen = [], set()
    for d in sorted((args.prep / "clips").iterdir()):
        if not (d / "refs_tracked.npz").is_file():
            continue
        m = json.loads((d / "meta.json").read_text())
        key = f"{m['dataset']}/{m['identity']}"
        if ids.get(key) == args.split and key not in seen:
            seen.add(key)
            dirs.append(d)
    dirs = dirs[: args.clips]
    rng = np.random.default_rng(0)
    rows = {n: {"lip_corr": [], "lip_err": [], "open": [], "open_slope": [], "width": [], "width_slope": [],
                **{k: [] for k in KEYS}, **{k + "_slope": [] for k in KEYS}} for n in maps}
    sheet = []
    for d in dirs:
        refs, _ = load_tracked_refs(d / "refs_tracked.npz")
        if not refs:
            continue
        av = r.build_from_tracked(next(iter(refs.values())))
        cal = avatar_neutral(r, tr, av)
        z = np.load(d / "codes.npz", allow_pickle=True)
        face = np.flatnonzero((z["flags"] & 1) == 0)
        idx = np.sort(rng.choice(face, min(args.frames, len(face)), replace=False))
        n = z["neutral"]
        new = smooth_blend(z["raw_blend"], z["t_ms"], (z["flags"] & 1) == 0)
        send = np.clip((new[idx] - n) / np.maximum(1 - n, 1e-3), 0, 1)              # what the sender sends
        old = np.clip((z["blend"][idx] - n) / np.maximum(1 - n, 1e-3), 0, 1)        # ... and sent before 11 Dec
        real = np.clip((z["raw_blend"][idx] - n) / np.maximum(1 - n, 1e-3), 0, 1)   # what the camera saw
        sw, sh = z["src_size"]
        if any("_lip" in n_ for n_ in maps):
            from semface.code.lip_refine import LipRefiner, lip_offsets
            lm, rp = z["landmarks"], z["raw_pose"]
            off = lip_offsets(lm, rp, z["t_ms"], (z["flags"] & 1) == 0, z["neutral_idx"], sw, sh)
            lip = {f"_lip{i or ''}": LipRefiner.load(f)(send, off[idx]) for i, f in enumerate(args.lip_refine)}
        rf = np.array([face_frame(z["landmarks"][i], sw, sh) for i in idx])
        if args.emica:
            import torch
            cap = cv2.VideoCapture(str(d / "crop512.mp4"))
            rest = z["neutral_idx"][:: max(1, len(z["neutral_idx"]) // 20)]
            need, pic, i = set(map(int, idx)) | set(map(int, rest)), {}, 0
            while need and cap.grab():
                if i in need:
                    f = cap.retrieve()[1]
                    lm = z["landmarks"][i][:, :2].astype(np.float32) * z["src_size"]
                    pic[i] = crop224(f[..., ::-1], (lm - z["crop_box"][i][:2]) / z["crop_box"][i][2])
                    need.discard(i)
                i += 1
            cap.release()
            js = sorted(pic)
            x = torch.from_numpy(np.stack([pic[j] for j in js])).permute(0, 3, 1, 2).float().cuda() / 255
            e = enc.expression_encoder.encode(x)["expcode"].cpu().numpy()
            q = enc.deca_encoder.encode(x)["jawpose"].cpu().numpy()
            ex, jw = dict(zip(js, e)), dict(zip(js, q))
            e0, j0 = np.mean([ex[j] for j in rest if j in ex], 0), np.mean([jw[j] for j in rest if j in jw], 0)
        pics = {}
        for name, m in maps.items():
            got, ok = [], []
            for k, i in enumerate(idx):
                fl = dict((m or first)(real[k] if name.endswith("_raw") else old[k] if name.endswith("_old") else lip[name[name.index("_lip"):]][k] if "_lip" in name else send[k], z["pose"][i]))
                if m is None:
                    if int(i) not in ex:
                        got.append(None)
                        continue
                    fl["expression"] = (ex[int(i)] - e0 + first.b[:100]).astype(np.float32)
                    fl["jaw_pose"] = (jw[int(i)] - j0 + first.b[100:103]).astype(np.float32)
                img = r.render_flame(av, fl)
                res = tr.process(img, 0)
                if res.code.no_face:
                    got.append(None)
                    continue
                got.append((face_frame(res.landmarks, 512, 512), cal.apply(res.code.blend)))
                ok.append(k)
                if args.sheet and k % (len(idx) // 4) == len(idx) // 8:
                    pics.setdefault(k, {})[name] = img
            a = rf[ok][:, LIPS]
            b = np.array([got[k][0] for k in ok])[:, LIPS]
            a, b = a - a.mean(0), b - b.mean(0)
            R = rows[name]
            R["lip_corr"].append(corr(a.ravel(), b.ravel()))
            R["lip_err"].append(float(np.linalg.norm(a - b, axis=-1).mean()))
            fa = np.array([lip_features(rf[k]) for k in ok])
            fb = np.array([lip_features(got[k][0]) for k in ok])
            for j, key in enumerate(("open", "width")):
                R[key].append(corr(fa[:, j], fb[:, j]))
                R[key + "_slope"].append(float(np.polyfit(fa[:, j], fb[:, j], 1)[0]))
            ba, bb = real[ok], np.array([got[k][1] for k in ok])
            for key in KEYS:
                c = ARKIT_INDEX[key]
                if ba[:, c].std() > 0.02:
                    R[key].append(corr(ba[:, c], bb[:, c]))
                    R[key + "_slope"].append(float(np.polyfit(ba[:, c], bb[:, c], 1)[0]))
        if args.sheet and pics:
            cap = cv2.VideoCapture(str(d / "crop512.mp4"))
            for k in sorted(pics)[:2]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx[k]))
                ok_, f = cap.read()
                if ok_:
                    sheet.append(np.concatenate([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)
                                                 for x in [f[..., ::-1], *(pics[k][n_] for n_ in maps if n_ in pics[k])]], 1))
        print(d.name, {n_: round(rows[n_]["lip_corr"][-1], 3) for n_ in maps}, flush=True)
    res = {n: {k: (round(float(np.nanmean(v)), 3) if v else None) for k, v in R.items()} for n, R in rows.items()}
    for n, R in res.items():
        R["mouth_mean"] = round(float(np.nanmean([R[k] for k in MOUTH if R[k] is not None])), 3)
        R["upper_mean"] = round(float(np.nanmean([R[k] for k in KEYS if k not in MOUTH and R[k] is not None])), 3)
    w = max(map(len, res))
    for n, R in res.items():
        print(f"{n:{w}s} lips corr {R['lip_corr']:.3f} err {R['lip_err']:.4f} | opening {R['open']:.3f} x{R['open_slope']:.2f} | width "
              f"{R['width']:.3f} x{R['width_slope']:.2f} | mouth blend {R['mouth_mean']:.3f} | eyes+brows {R['upper_mean']:.3f}")
    for k in KEYS:
        print(f"  {k:18s}", "  ".join(f"{n} {R[k]}/{R[k + '_slope']}" for n, R in res.items()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"mean": res, "per_clip": rows, "clips": [d.name for d in dirs]}, indent=1))
    if sheet:
        wmax = max(s.shape[1] for s in sheet)
        sheet = [s for s in sheet if s.shape[1] == wmax]
        cv2.imwrite(args.sheet, np.concatenate(sheet, 0)[..., ::-1])


if __name__ == "__main__":
    main()
