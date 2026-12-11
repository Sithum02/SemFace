"""Paper benchmark: SemFace against conventional codecs on HDTF test people (self-reenactment).

Each test person is driven by their own video. The sender's codes are the MediaPipe codes that
train/data/prepare.py tracked on the source clip (smoothed as the live tracker does, semface/tracker/smoothing.py). The
sender enrols on the clip's first seconds (reference frame + neutral calibration, tools/demo_video.py)
and sends every code through the real packet format; the receiver rebuilds the face from that one
frame. The ground truth is the clip itself: the same 250-frame crops that baselines.run_all encodes
with VVC, AV1, HEVC and H.264 (`--out outputs/paper_rd/codecs`).

SemFace draws the head in GAGAvatar's own framing on black, so its frames are not pixel-aligned with
the camera. Every method is therefore scored the same way, on measures that need no alignment or on
face-aligned crops, against the ground-truth frame:
  * identity: ArcFace cosine, each face aligned by its own five points (MediaPipe);
  * expression and pose: MediaPipe on both. AED = mean |difference| of the 52 blendshapes,
    APD = mean |difference| of yaw/pitch/roll in degrees, plus demo_video.fidelity's per-channel
    correlation over the clip;
  * lips: the 40 lip points in a face frame fixed by the eyes and nose (train/map/real_eval.py), around the clip's mean:
    correlation and mean error (in eye distances), and the correlation of the mouth's opening;
  * appearance: both frames warped to one 256x256 face crop by their own five points, then masked
    to the ground truth's face oval (the background and hair differ by design). Masked PSNR and SSIM,
    and LPIPS-Alex and DISTS on the masked crops when their torchvision weights are on disk;
  * `face_found`: the share of frames where MediaPipe finds the decoded face. A frame where it
    does not counts as a failure for AED/APD; identity and appearance then use the ground truth's
    alignment (pixel-aligned codecs only).

    python tools/paper_rd.py semface --tag v5                       # shared student (weights/refiner/student_base.pt)
    python tools/paper_rd.py semface --tag teacher --refiner teacher
    python tools/paper_rd.py semface --tag v5_b6 --blend-bits 6     # a lower-rate SemFace point
    python tools/paper_rd.py score [--every 5] [--shard 0/4]        # all codec points and SemFace tags (that part of the clips)
    python tools/paper_rd.py table                                  # summary table (markdown)

Results: <out>/scores*.jsonl (one row per method point and clip; resumable), <out>/table.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "paper_rd"
SRC = Path("D:/FYP/datasets/hdtf_test/clips")
CROP = 256
# MediaPipe face-mesh oval, in order around the face
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
             176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def crop_template() -> np.ndarray:
    """ArcFace's five-point template scaled into a 256x256 crop with room for the whole face oval."""
    from tools.compare_metrics import ARCFACE_DST
    return ((ARCFACE_DST - 56.0) * (CROP / 112.0) * 0.72 + np.array([CROP / 2, CROP / 2 + 10])).astype(np.float32)


def clips(out: Path, size: int = 512) -> list[dict]:
    from baselines.common import load_manifest
    man = load_manifest(out / "codecs" / "clips" / "manifest.json")
    return [c for c in man["clips"] if c["size"] == size]


def gt_frames(clip: dict) -> np.ndarray:
    return np.load(clip["rgb444_abs"])["frames"]


# ── SemFace: sender round trip + receiver render ─────────────────────────────

def semface(args) -> None:
    from semface.code import decode, encode
    from semface.code.bundle import SACK_WIRE_BYTES, datachannel_wire_bytes, encode_bundle_r
    from semface.code.rate import rate_report
    from semface.code.sequence import CodeArrays, load_npz
    from semface.code import static_coder as sc
    from tools.demo_video import enrol, render_all
    tables = sc.load_tables(args.tables)
    out = Path(args.out) / "semface" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rargs = SimpleNamespace(renderer="gagavatar", fp32=False, map=args.map, ref_format="jpeg", ref_quality=None,
                            refiner=None if args.refiner == "teacher" else str(Path(args.refiner).resolve()),
                            no_fidelity=False)
    if args.refiner == "teacher":
        rargs.refiner = "teacher"
    todo = [c for c in clips(Path(args.out)) if not (out / f"{c['seq']}.json").is_file()]
    print(f"SemFace '{args.tag}': {len(todo)} clips to render", flush=True)
    for c in todo[:args.limit or None]:
        t0 = time.time()
        seq, n = c["seq"], c["frames"]
        a = load_npz(SRC / seq / "codes.npz")
        pose, blend = a.pose, a.blend
        if not args.old_smoothing:          # the clips were tracked before 11 Dec, with a smoothing that blurred speech
            from semface.tracker.smoothing import smooth_blend, smooth_pose
            with np.load(SRC / seq / "codes.npz", allow_pickle=True) as z:
                pose, blend = smooth_pose(z["raw_pose"], a.t_ms, a.face), smooth_blend(z["raw_blend"], a.t_ms, a.face)
        a = CodeArrays(a.t_ms[:n], pose[:n], blend[:n], a.flags[:n], a.fps)
        best, calib = enrol(a)
        blend = calib.apply(a.blend)
        if not args.no_lips:               # the sender's lip correction (semface/code/lip_refine.py), as in a live call
            from semface.code.calibration import neutral_frames
            from semface.code.lip_refine import LipRefiner, lip_offsets
            from tools.demo_video import enrolment_window
            with np.load(SRC / seq / "codes.npz", allow_pickle=True) as z:
                off = lip_offsets(z["landmarks"][:n], z["raw_pose"][:n], a.t_ms, a.face,
                                  neutral_frames(a.pose, a.blend, enrolment_window(a)), *z["src_size"])
            blend = LipRefiner.load(args.lips)(blend, off)
        sent = CodeArrays(a.t_ms, a.pose, np.where(a.face[:, None], blend, a.blend), a.flags, a.fps)
        rep = rate_report(sent, blend_bits=args.blend_bits)
        packets = [encode(code, i, blend_bits=args.blend_bits) for i, code in enumerate(sent.codes())]
        received = [decode(p)[1] for p in packets]
        msgs = [encode_bundle_r(packets[i:i + args.bundle], tables) for i in range(0, len(packets), args.bundle)]
        dur = n / a.fps
        gt = gt_frames(c)
        ref = np.ascontiguousarray(gt[best])
        r = render_all(rargs, received, ref, str(out / f"{seq}.npy"))
        rate = {
            "frames": n, "fps": a.fps, "blend_bits": args.blend_bits, "bundle": args.bundle,
            "kbps_arith": round(rep["arithmetic_kbps"], 4),
            "kbps_payload": round(8 * sum(map(len, msgs)) / dur / 1000, 4),
            "kbps_wire": round(8 * sum(datachannel_wire_bytes(len(m)) + SACK_WIRE_BYTES for m in msgs) / dur / 1000, 4),
            "reference_bytes": r["reference_bytes"], "neutral_bytes": len(calib.to_bytes()), "tables_tag": tables.tag,
        }
        rate["kbps_total"] = round(rate["kbps_payload"] + 8 * (rate["reference_bytes"] + rate["neutral_bytes"]) / dur / 1000, 4)
        np.savez_compressed(out / f"{seq}_track.npz", pose=r["pose"], blend=r["blend"], face=r["face"], kps=r["kps"])
        (out / f"{seq}.json").write_text(json.dumps({
            "seq": seq, "tag": args.tag, "refiner": args.refiner, "ref_index": best, "rate": rate,
            "build_s": round(r["build_s"], 2), "render_ms_median": round(float(np.median(r["times"])), 2),
            "gpu": r["gpu"], "mapping_source": str(r["mapping_source"])}, indent=1))
        print(f"{seq}: ref frame {best}, motion {rate['kbps_payload']:.2f} kbps ('R', N={args.bundle}; arithmetic "
              f"{rate['kbps_arith']:.2f}), total over {dur:.0f} s {rate['kbps_total']:.2f}; "
              f"render {np.median(r['times']):.1f} ms; {time.time() - t0:.0f} s", flush=True)


# ── scoring ──────────────────────────────────────────────────────────────────

def track(frames: np.ndarray, idx: np.ndarray, landmarks: bool = False) -> dict:
    """MediaPipe (image mode) on frames[idx]: pose, blend, face, five points (+ the 478 landmarks)."""
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from tools.compare_metrics import five_points
    k = len(idx)
    res = {"pose": np.zeros((k, 6), np.float32), "blend": np.zeros((k, 52), np.float32), "face": np.zeros(k, bool),
           "kps": np.zeros((k, 5, 2), np.float32)}
    if landmarks:
        res["lms"] = np.zeros((k, 478, 2), np.float32)
    with MediaPipeTracker(mode="image", smoothing=False) as tr:
        for j, i in enumerate(idx):
            img = np.ascontiguousarray(frames[i][..., :3])
            r = tr.process(img, 0)
            if r.code.no_face:
                continue
            h, w = img.shape[:2]
            res["pose"][j], res["blend"][j], res["face"][j] = r.code.pose, r.code.blend, True
            res["kps"][j] = five_points(r.landmarks, w, h)
            if landmarks:
                res["lms"][j] = np.asarray(r.landmarks)[:, :2] * np.array([w, h], np.float32)
    return res


def aligned(img: np.ndarray, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    from tools.compare_metrics import similarity_transform
    M = similarity_transform(kps, crop_template())
    return cv2.warpAffine(np.ascontiguousarray(img[..., :3]), M, (CROP, CROP), flags=cv2.INTER_AREA, borderValue=0), M


def oval_mask(lms: np.ndarray, M: np.ndarray) -> np.ndarray:
    import cv2
    pts = lms[FACE_OVAL] @ M[:, :2].T + M[:, 2]
    m = np.zeros((CROP, CROP), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


class Scorer:
    def __init__(self, device: str) -> None:
        from baselines.metrics import MetricSuite
        from tools.compare_metrics import ArcFace, perceptual_groups
        self.arc = ArcFace()
        groups, self.skipped = perceptual_groups()
        self.suite = MetricSuite(groups, device=device, quiet=True) if groups else None
        self.groups = groups

    def score(self, gt: np.ndarray, gtt: dict, test: np.ndarray, tt: dict, idx: np.ndarray, aligned_px: bool) -> dict:
        """Metrics over frames idx (where the ground truth has a face). gtt/tt: track() of gt/test on idx."""
        from baselines.metrics import ssim_frames
        ok = gtt["face"]
        found = tt["face"] & ok
        csim, a_gt, a_te, masks = [], [], [], []
        for j in np.flatnonzero(ok):
            i = idx[j]
            kt = tt["kps"][j] if tt["face"][j] else (gtt["kps"][j] if aligned_px else None)
            if kt is None:
                csim.append(0.0)        # the face is gone: identity lost
                continue
            e = gtt.setdefault("ids", {}).get(j)
            if e is None:
                e = gtt["ids"][j] = self.arc.embed(gt[i], gtt["kps"][j])
            csim.append(float(e @ self.arc.embed(test[i], kt)))
            g, Mg = aligned(gt[i], gtt["kps"][j])
            t, _ = aligned(test[i], kt)
            m = oval_mask(gtt["lms"][j], Mg)
            a_gt.append(g * m[..., None])
            a_te.append(t * m[..., None])
            masks.append(m)
        r = {"frames": int(ok.sum()), "face_found": round(float(found.sum() / max(ok.sum(), 1)), 4),
             "csim": round(float(np.mean(csim)), 4) if csim else None}
        if found.any():
            r["aed"] = round(float(np.abs(tt["blend"][found] - gtt["blend"][found]).mean()), 4)
            r["apd"] = round(float(np.abs(tt["pose"][found, :3] - gtt["pose"][found, :3]).mean()), 3)
            from tools.demo_video import fidelity
            fid = fidelity(gtt["pose"], gtt["blend"], tt["pose"], tt["blend"], found)
            corr = [v["corr"] for k, v in fid.items() if k not in ("yaw", "pitch", "roll")]
            r["expr_corr"] = round(float(np.mean(corr)), 4) if corr else None
            r["pose_corr"] = round(float(np.mean([fid[k]["corr"] for k in ("yaw", "pitch", "roll") if k in fid])), 4)
            from train.map.real_eval import LIPS, corr as pearson, face_frame, lip_features
            fa, fb = (np.array([face_frame(q, 1, 1) for q in x["lms"][found]]) for x in (gtt, tt))
            a, b = fa[:, LIPS] - fa[:, LIPS].mean(0), fb[:, LIPS] - fb[:, LIPS].mean(0)
            r["lip_corr"] = round(pearson(a.ravel(), b.ravel()), 4)
            r["lip_err"] = round(float(np.linalg.norm(a - b, axis=-1).mean()), 5)
            r["open_corr"] = round(pearson(*(np.array([lip_features(q)[0] for q in f]) for f in (fa, fb))), 4)
        if a_gt:
            G, T, Mk = np.stack(a_gt), np.stack(a_te), np.stack(masks)
            mse = [((g.astype(np.float64) - t) ** 2)[m].mean() for g, t, m in zip(G, T, Mk)]
            r["psnr_face"] = round(float(np.mean([10 * np.log10(255 ** 2 / max(v, 1e-10)) for v in mse])), 3)
            r["ssim_face"] = round(float(ssim_frames(G, T, "cpu").mean()), 4)
            if self.suite is not None:
                if "lpips" in self.groups:
                    r["lpips_face"] = round(float(self.suite.lpips_frames(G, T).mean()), 4)
                if "dists" in self.groups:
                    r["dists_face"] = round(float(self.suite.dists_frames(G, T).mean()), 4)
        return r


def read_scores(out: Path) -> list[dict]:
    rows = []
    for p in [out / "scores.jsonl"] + sorted(out.glob("scores_[0-9]*.jsonl")):
        for line in open(p, encoding="utf-8") if p.is_file() else ():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:      # another shard may be writing this line right now
                pass
    return rows


def score(args) -> None:
    from baselines.common import find_ffmpeg, yuv420_to_rgb
    from baselines.metrics import decode_record
    out = Path(args.out)
    shard, shards = (int(x) for x in args.shard.split("/"))
    rows_path = out / ("scores.jsonl" if shards == 1 else f"scores_{shard}.jsonl")
    done = {(d["method"], d["point"], d["seq"]) for d in read_scores(out)}
    by_seq = {c["seq"]: c for c in clips(out, 512)}
    by_seq256 = {c["seq"]: c for c in clips(out, 256)}
    encs = []
    if (out / "codecs" / "run" / "encodes.jsonl").is_file():
        for line in open(out / "codecs" / "run" / "encodes.jsonl", encoding="utf-8"):
            try:
                encs.append(json.loads(line))
            except json.JSONDecodeError:      # the codec sweep may be writing this line right now
                pass
    encs = [e for e in encs if e.get("status", "ok") == "ok" and e.get("bitstream")]
    if args.max_kbps:                       # whole operating points, by their mean rate over the clips
        rates: dict = {}
        for e in encs:
            rates.setdefault((e["codec"], e["size"], e["q"]), []).append(e["kbps"])
        encs = [e for e in encs if np.mean(rates[e["codec"], e["size"], e["q"]]) <= args.max_kbps]
    tags = sorted(p.name for p in (out / "semface").iterdir()) if (out / "semface").is_dir() else []
    ffmpeg = find_ffmpeg(os.environ.get("FFMPEG"))
    scorer = Scorer(args.device)
    if scorer.skipped:
        print("not scored:", scorer.skipped, flush=True)
    gt_cache = out / "gt_track"
    gt_cache.mkdir(exist_ok=True)
    f = open(rows_path, "a", encoding="utf-8")
    for seq in sorted(by_seq)[:args.limit or None][shard::shards]:
        for size, clip in ((512, by_seq[seq]), (256, by_seq256.get(seq))):
            if clip is None:
                continue
            gt = gt_frames(clip)
            idx = np.arange(0, len(gt), args.every)
            cp = gt_cache / f"{seq}_{size}_e{args.every}.npz"
            if cp.is_file():
                gtt = dict(np.load(cp))
            else:
                gtt = track(gt, idx, landmarks=True)
                np.savez_compressed(cp, **gtt)
            jobs = []
            if size == 512:
                for tag in tags:
                    if (out / "semface" / tag / f"{seq}.json").is_file() and (f"semface/{tag}", "-", seq) not in done:
                        jobs.append(("semface", tag))
            for e in encs:
                if e["seq"] == seq and e["size"] == size and (f"{e['codec']}_{size}", str(e["q"]), seq) not in done:
                    jobs.append(("codec", e))
            for kind, j in jobs:
                t0 = time.time()
                if kind == "semface":
                    meta = json.loads((out / "semface" / j / f"{seq}.json").read_text())
                    test = np.load(out / "semface" / j / f"{seq}.npy", mmap_mode="r")
                    tt = track(test, idx, landmarks=True)
                    r = scorer.score(gt, gtt, test, tt, idx, aligned_px=False)
                    row = {"method": f"semface/{j}", "point": "-", "seq": seq, "size": 512, **meta["rate"],
                           "kbps": meta["rate"]["kbps_payload"], **r}
                else:
                    test = yuv420_to_rgb(decode_record(ffmpeg, out / "codecs" / "run", j, clip))
                    tt = track(test, idx, landmarks=True)
                    r = scorer.score(gt, gtt, test, tt, idx, aligned_px=True)
                    row = {"method": f"{j['codec']}_{size}", "point": str(j["q"]), "seq": seq, "size": size,
                           "kbps": j["kbps"], "kbps_file": j.get("kbps_file"), **r}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{seq} {row['method']} {row['point']}: {row['kbps']:.2f} kbps  csim {r.get('csim')}  "
                      f"aed {r.get('aed')}  apd {r.get('apd')}  psnr_face {r.get('psnr_face')}  "
                      f"lpips_face {r.get('lpips_face')}  found {r['face_found']}  ({time.time() - t0:.0f} s)", flush=True)


def table(args) -> None:
    """Mean over clips per method point; markdown, sorted by method then rate."""
    from collections import defaultdict
    rows = read_scores(Path(args.out))
    keys = ["kbps", "csim", "aed", "apd", "expr_corr", "lip_corr", "lip_err", "open_corr", "psnr_face", "ssim_face", "lpips_face", "dists_face", "face_found"]
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["point"])].append(r)
    lines = ["| method | point | clips | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 3)]
    order = sorted(g, key=lambda k: (k[0], -np.mean([r["kbps"] for r in g[k]])))
    for k in order:
        rs = g[k]
        vals = []
        for key in keys:
            v = [r[key] for r in rs if r.get(key) is not None]
            vals.append(f"{np.mean(v):.4g}" if v else "-")
        lines.append(f"| {k[0]} | {k[1]} | {len(rs)} | " + " | ".join(vals) + " |")
    txt = "\n".join(lines)
    (Path(args.out) / "table.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("semface", "score", "table"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--refiner", default=str(ROOT / "weights" / "refiner" / "student_base.pt"),
                    help="student checkpoint, or 'teacher' for GAGAvatar's own refiner")
    ap.add_argument("--map", default=None, help="ARKit->FLAME map (default: the app's)")
    ap.add_argument("--old-smoothing", action="store_true", help="the sender's smoothing before 11 Dec (ablation)")
    ap.add_argument("--no-lips", action="store_true", help="without the sender's lip correction (ablation)")
    ap.add_argument("--lips", default=str(ROOT / "weights" / "lip_refine.npz"), help="the lip correction's weights")
    ap.add_argument("--blend-bits", type=int, default=8)
    ap.add_argument("--bundle", type=int, default=3)
    ap.add_argument("--tables", default=None,
                    help="'R' tables for the rate (default: the app's semface/code/tables/motion_r1.npz); the paper "
                         "uses outputs/rtables/motion_hdtf.npz, fitted on the 342 public HDTF train clips")
    ap.add_argument("--every", type=int, default=5, help="score every k-th frame")
    ap.add_argument("--max-kbps", type=float, default=0, help="score only codec points up to this mean rate (0: all)")
    ap.add_argument("--shard", default="0/1", metavar="I/N", help="score only every N-th clip, from the I-th")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    args = ap.parse_args(argv)
    {"semface": semface, "score": score, "table": table}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
