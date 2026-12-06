"""Run the MediaPipe tracker over a video file or a webcam and save the codes.

    python tools/extract_code.py clip.mp4                      # -> outputs/codes/clip.npz + .json
    python tools/extract_code.py clip.mp4 --overlay outputs/codes/clip_overlay.mp4
    python tools/extract_code.py 0 --seconds 20 --show         # webcam 0, live window

Prints and saves (JSON) these stats:
  * tracker speed: mean / p95 inference ms and fps (tracker only), and the
    end-to-end loop fps including decoding and drawing;
  * % of frames with no face;
  * bitrate (semface.code.rate): raw packets, entropy estimate, real
    arithmetic-coded size, zlib/lzma;
  * per-channel jitter = std of the second difference over consecutive face
    frames (for the sent code and, with smoothing on, for the raw values);
  * a left/right check: do eyeBlinkLeft/Right follow the subject's left/right
    eye openness measured from the landmarks;
  * yaw/pitch/roll ranges, to check the signs (turn to your own left: yaw > 0;
    look down: pitch > 0).
Needs mediapipe + opencv (setup/tracker.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.channels import ARKIT_52, ARKIT_INDEX, POSE_FIELDS  # noqa: E402
from semface.code.rate import format_report, rate_report  # noqa: E402
from semface.code.sequence import CodeArrays, save_npz  # noqa: E402
from semface.code.semantic_code import FLAG_NO_FACE  # noqa: E402
from semface.tracker.convert import blink_lr_check, eye_openness  # noqa: E402

CHANNELS = tuple(POSE_FIELDS) + tuple(ARKIT_52)


def jitter(values: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Per-channel std of x[t+1] - 2 x[t] + x[t-1] where all three are face frames."""
    ok = face[:-2] & face[1:-1] & face[2:]
    if values.shape[0] < 3 or not ok.any():
        return np.full(values.shape[1], np.nan)
    dd = values[2:] - 2 * values[1:-1] + values[:-2]
    return dd[ok].std(axis=0)


def draw_overlay(cv2, bgr: np.ndarray, code, landmarks, panel_w: int = 300) -> np.ndarray:
    """Frame with landmarks and pose text, plus a side panel of 52 bars."""
    h, w = bgr.shape[:2]
    out = np.zeros((h, w + panel_w, 3), np.uint8)
    out[:, :w] = bgr
    if landmarks is not None:
        for x, y in (landmarks[::3, :2] * np.array([w, h])).astype(int):
            cv2.circle(out, (int(x), int(y)), 1, (0, 255, 0), -1)
    p = code.pose
    txt = ("NO FACE" if code.flags & FLAG_NO_FACE else
           f"yaw {p[0]:+6.1f} pitch {p[1]:+6.1f} roll {p[2]:+6.1f}  tx {p[3]:+.2f} ty {p[4]:+.2f} s {p[5]:+.2f}")
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    row = max(4, (h - 8) // 52)
    for i, name in enumerate(ARKIT_52):
        y = 4 + i * row
        v = float(code.blend[i])
        cv2.rectangle(out, (w + 110, y), (w + 110 + int(v * (panel_w - 120)), y + row - 2), (60, 180, 255), -1)
        if row >= 8:
            cv2.putText(out, name[:17], (w + 4, y + row - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        min(0.35, row / 30), (220, 220, 220), 1, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, or webcam index (e.g. 0)")
    ap.add_argument("--out", help="output .npz (default outputs/codes/<name>.npz)")
    ap.add_argument("--json", help="stats .json (default next to --out)")
    ap.add_argument("--overlay", help="write an overlay video (.mp4)")
    ap.add_argument("--show", action="store_true", help="show the overlay live (q quits)")
    ap.add_argument("--model", help="face_landmarker.task (default weights/mediapipe/)")
    ap.add_argument("--mode", default="video", choices=["video", "live_stream"])
    ap.add_argument("--no-smooth", action="store_true", help="turn One-Euro smoothing off")
    ap.add_argument("--mirrored", action="store_true", help="input frames are mirrored (selfie view)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0, help="webcam: stop after this long")
    ap.add_argument("--fps", type=float, default=0.0, help="override the file fps for timestamps/rates")
    ap.add_argument("--blend-bits", type=int, default=8)
    ap.add_argument("--save-landmarks", action="store_true", help="store (T, 478, 3) float16 landmarks")
    ap.add_argument("--no-arith", action="store_true", help="skip the (slow-ish) arithmetic coder")
    args = ap.parse_args(argv)

    import cv2                                                   # lazy: comes with mediapipe
    from semface.tracker.mediapipe_tracker import MediaPipeTracker

    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        print(f"cannot open {args.source}", file=sys.stderr)
        return 1
    src_fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    if is_cam and not args.fps:
        src_fps = 0.0                                            # measured below
    name = f"webcam{args.source}" if is_cam else Path(args.source).stem
    out_npz = Path(args.out) if args.out else ROOT / "outputs" / "codes" / f"{name}.npz"
    out_json = Path(args.json) if args.json else out_npz.with_suffix(".json")

    tracker = MediaPipeTracker(args.model, mode=args.mode, smoothing=not args.no_smooth,
                               mirrored_input=args.mirrored)
    writer = None
    t_list, pose, blend, flags, raw_pose, raw_blend, infer, lms, eyes = [], [], [], [], [], [], [], [], []
    t_start = time.perf_counter()
    i = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if is_cam:
                t_ms = int((time.perf_counter() - t_start) * 1000)
            else:
                t_ms = int(round(i * 1000.0 / src_fps))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = tracker.process(rgb, t_ms)
            c = res.code
            t_list.append(c.t_ms)
            pose.append(c.pose)
            blend.append(c.blend)
            flags.append(c.flags)
            raw_pose.append(res.raw_pose if res.raw_pose is not None else c.pose)
            raw_blend.append(res.raw_blend if res.raw_blend is not None else c.blend)
            infer.append(res.infer_ms)
            h, w = bgr.shape[:2]
            if res.landmarks is not None:
                eyes.append(eye_openness(res.landmarks, w, h))
                if args.save_landmarks:
                    lms.append(res.landmarks.astype(np.float16))
            else:
                eyes.append((np.nan, np.nan))
                if args.save_landmarks:
                    lms.append(np.full((478, 3), np.nan, np.float16))
            if args.overlay or args.show:
                frame = draw_overlay(cv2, bgr, c, res.landmarks)
                if args.overlay:
                    if writer is None:
                        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(args.overlay, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src_fps or 25.0, (frame.shape[1], frame.shape[0]))
                    writer.write(frame)
                if args.show:
                    cv2.imshow("SemFace tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            i += 1
            if args.max_frames and i >= args.max_frames:
                break
            if args.seconds and time.perf_counter() - t_start >= args.seconds:
                break
    finally:
        cap.release()
        tracker.close()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    wall = time.perf_counter() - t_start
    if i == 0:
        print("no frames read", file=sys.stderr)
        return 1
    if not src_fps:
        src_fps = i / wall

    arr = CodeArrays(np.array(t_list, np.int64), np.array(pose, np.float32), np.array(blend, np.float32),
                     np.array(flags, np.uint8), float(src_fps))
    face = arr.face
    extra = {"raw_pose": np.array(raw_pose, np.float32), "raw_blend": np.array(raw_blend, np.float32),
             "infer_ms": np.array(infer, np.float32)}
    if args.save_landmarks:
        extra["landmarks"] = np.stack(lms)
    save_npz(out_npz, arr, **extra)

    rep = rate_report(arr, blend_bits=args.blend_bits, arithmetic=not args.no_arith)
    vals = np.concatenate([arr.pose, arr.blend], axis=1)
    raw_vals = np.concatenate([extra["raw_pose"], extra["raw_blend"]], axis=1)
    jit = jitter(vals, face)
    jit_raw = jitter(raw_vals, face)
    inf = np.array(infer, np.float64)
    inf = inf[inf > 0] if (inf > 0).any() else inf
    eye = np.array(eyes, np.float64)
    bl = arr.blend[:, [ARKIT_INDEX["eyeBlinkLeft"], ARKIT_INDEX["eyeBlinkRight"]]]
    lr = blink_lr_check(bl[face, 0], bl[face, 1], eye[face, 0], eye[face, 1]) if face.sum() > 3 else {}
    fp = arr.pose[face]
    stats = {
        "source": args.source, "frames": i, "fps": src_fps, "wall_s": wall,
        "loop_fps": i / wall,
        "tracker_ms_mean": float(inf.mean()), "tracker_ms_p95": float(np.percentile(inf, 95)),
        "tracker_fps": float(1000.0 / inf.mean()) if inf.mean() > 0 else None,
        "no_face_pct": float(100.0 * (1 - face.mean())),
        "smoothing": not args.no_smooth, "mirrored_input": args.mirrored, "mode": args.mode,
        "rate": {k: v for k, v in rep.items() if k != "per_channel_entropy_bits"},
        "per_channel_entropy_bits": rep["per_channel_entropy_bits"],
        "jitter": dict(zip(CHANNELS, map(float, jit))),
        "jitter_raw": dict(zip(CHANNELS, map(float, jit_raw))),
        "jitter_blend_mean": float(np.nanmean(jit[6:])), "jitter_blend_raw_mean": float(np.nanmean(jit_raw[6:])),
        "lr_blink_check": lr,
        "pose_range": {f: [float(fp[:, k].min()), float(fp[:, k].max())] if len(fp) else None
                       for k, f in enumerate(POSE_FIELDS)},
        "npz": str(out_npz),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats, indent=2, allow_nan=True))

    print(f"{i} frames from {args.source} at {src_fps:.2f} fps -> {out_npz}")
    print(f"tracker {stats['tracker_ms_mean']:.1f} ms mean, {stats['tracker_ms_p95']:.1f} ms p95 "
          f"({stats['tracker_fps'] or 0:.1f} fps); whole loop {stats['loop_fps']:.1f} fps")
    print(f"no face in {stats['no_face_pct']:.1f} % of frames")
    print(format_report(rep))
    top = sorted(((v, k) for k, v in stats["jitter"].items() if k in ARKIT_52 and v == v), reverse=True)[:8]
    print("jitter (std of 2nd difference), blend mean "
          f"{stats['jitter_blend_mean']:.4f} (raw {stats['jitter_blend_raw_mean']:.4f}); worst: "
          + ", ".join(f"{k} {v:.3f}" for v, k in top))
    print("jitter pose: " + ", ".join(f"{f} {stats['jitter'][f]:.3f}" for f in POSE_FIELDS))
    if lr:
        print(f"L/R blink check: same-side corr {lr['same_side_corr']:+.2f}, crossed {lr['crossed_corr']:+.2f}, "
              f"L-R difference corr {lr['lr_difference_corr']:+.2f} (want same > crossed, difference > 0)")
    print("pose ranges: " + ", ".join(f"{k} {v[0]:+.2f}..{v[1]:+.2f}" for k, v in stats["pose_range"].items() if v))
    print(f"stats -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
