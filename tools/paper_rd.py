"""Paper benchmark: SemFace against conventional codecs on HDTF test people (self-reenactment).

Each test person is driven by their own video. The sender's codes are the MediaPipe codes that
train/data/prepare.py tracked on the source clip (One-Euro smoothed, as the live tracker). The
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
  * appearance: both frames warped to one 256x256 face crop by their own five points, then masked
    to the ground truth's face oval (the background and hair differ by design). Masked PSNR and SSIM,
    and LPIPS-Alex and DISTS on the masked crops when their torchvision weights are on disk;
  * `face_found`: the share of frames where MediaPipe finds the decoded face. A frame where it
    does not counts as a failure for AED/APD; identity and appearance then use the ground truth's
    alignment (pixel-aligned codecs only).

    python tools/paper_rd.py semface --tag v5                       # shared student (weights/refiner/student_base.pt)
    python tools/paper_rd.py semface --tag teacher --refiner teacher
    python tools/paper_rd.py semface --tag v5_b6 --blend-bits 6     # a lower-rate SemFace point
    python tools/paper_rd.py rate --tables outputs/rtables/motion_hdtf.npz   # recount the rate with public-data tables
    python tools/paper_rd.py score [--every 5] [--workers 6]        # all codec points and SemFace tags
    python tools/paper_rd.py table                                  # summary table (markdown)

Results: <out>/scores.jsonl (one row per method point and clip; resumable), <out>/table.md.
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
        a = CodeArrays(a.t_ms[:n], a.pose[:n], a.blend[:n], a.flags[:n], a.fps)
        best, calib = enrol(a)
        sent = CodeArrays(a.t_ms, a.pose, np.where(a.face[:, None], calib.apply(a.blend), a.blend), a.flags, a.fps)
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
            e = self.arc.embed(gt[i], gtt["kps"][j])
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


def score(args) -> None:
    from baselines.common import find_ffmpeg, yuv420_to_rgb
    from baselines.metrics import decode_record
    out = Path(args.out)
    rows_path = out / "scores.jsonl"
    done = set()
    if rows_path.is_file():
        for line in open(rows_path, encoding="utf-8"):
            d = json.loads(line)
            done.add((d["method"], d["point"], d["seq"]))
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
    tags = sorted(p.name for p in (out / "semface").iterdir()) if (out / "semface").is_dir() else []
    ffmpeg = find_ffmpeg(os.environ.get("FFMPEG"))
    scorer = Scorer(args.device)
    if scorer.skipped:
        print("not scored:", scorer.skipped, flush=True)
    gt_cache = out / "gt_track"
    gt_cache.mkdir(exist_ok=True)
    f = open(rows_path, "a", encoding="utf-8")
    for seq in sorted(by_seq)[:args.limit or None]:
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
                    tr = dict(np.load(out / "semface" / j / f"{seq}_track.npz"))
                    tt = {k: tr[k][idx] for k in ("pose", "blend", "face", "kps")}
                    r = scorer.score(gt, gtt, test, tt, idx, aligned_px=False)
                    row = {"method": f"semface/{j}", "point": "-", "seq": seq, "size": 512, **meta["rate"],
                           "kbps": meta["rate"]["kbps_payload"], **r}
                else:
                    test = yuv420_to_rgb(decode_record(ffmpeg, out / "codecs" / "run", j, clip))
                    tt = track(test, idx)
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
    rows = [json.loads(l) for l in open(Path(args.out) / "scores.jsonl", encoding="utf-8")]
    keys = ["kbps", "csim", "aed", "apd", "expr_corr", "psnr_face", "ssim_face", "lpips_face", "dists_face", "face_found"]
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


def rate(args) -> None:
    """Recount the motion rate of every rendered SemFace clip with other 'R' tables (--tables), in place.

    'R' coding is lossless, so the decoded codes and the renders do not depend on the tables: only the
    byte counts change. The first recount keeps the original counts under rate['first_tables']."""
    from semface.code import encode
    from semface.code import static_coder as sc
    from semface.code.bundle import SACK_WIRE_BYTES, datachannel_wire_bytes, encode_bundle_r
    from semface.code.sequence import CodeArrays, load_npz
    from tools.demo_video import enrol
    tables = sc.load_tables(args.tables)
    files = sorted((Path(args.out) / "semface").glob("*/*.json"))
    for js in files:
        meta = json.loads(js.read_text())
        r = meta["rate"]
        n, bb, nb = r["frames"], r["blend_bits"], r["bundle"]
        a = load_npz(SRC / meta["seq"] / "codes.npz")
        a = CodeArrays(a.t_ms[:n], a.pose[:n], a.blend[:n], a.flags[:n], a.fps)
        _, calib = enrol(a)
        sent = CodeArrays(a.t_ms, a.pose, np.where(a.face[:, None], calib.apply(a.blend), a.blend), a.flags, a.fps)
        packets = [encode(code, i, blend_bits=bb) for i, code in enumerate(sent.codes())]
        msgs = [encode_bundle_r(packets[i:i + nb], tables) for i in range(0, len(packets), nb)]
        dur = n / r["fps"]
        r.setdefault("first_tables", {k: r.get(k) for k in ("tables_tag", "kbps_payload", "kbps_wire", "kbps_total")})
        r["kbps_payload"] = round(8 * sum(map(len, msgs)) / dur / 1000, 4)
        r["kbps_wire"] = round(8 * sum(datachannel_wire_bytes(len(m)) + SACK_WIRE_BYTES for m in msgs) / dur / 1000, 4)
        r["kbps_total"] = round(r["kbps_payload"] + 8 * (r["reference_bytes"] + r["neutral_bytes"]) / dur / 1000, 4)
        r["tables_tag"] = tables.tag
        js.write_text(json.dumps(meta, indent=1))
        print(f"{js.parent.name}/{meta['seq']}: {r['first_tables']['kbps_payload']} -> {r['kbps_payload']} kbps "
              f"(tables {tables.tag})", flush=True)
    print(f"recounted {len(files)} clips with tables tag {tables.tag}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("semface", "score", "table", "rate"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--refiner", default=str(ROOT / "weights" / "refiner" / "student_base.pt"),
                    help="student checkpoint, or 'teacher' for GAGAvatar's own refiner")
    ap.add_argument("--map", default=None, help="ARKit->FLAME map (default: the app's)")
    ap.add_argument("--blend-bits", type=int, default=8)
    ap.add_argument("--bundle", type=int, default=3)
    ap.add_argument("--tables", default=None,
                    help="'R' tables for the rate (default: the app's semface/code/tables/motion_r1.npz); the paper "
                         "uses outputs/rtables/motion_hdtf.npz, fitted on the 342 public HDTF train clips")
    ap.add_argument("--every", type=int, default=5, help="score every k-th frame")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    args = ap.parse_args(argv)
    {"semface": semface, "score": score, "table": table, "rate": rate}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
