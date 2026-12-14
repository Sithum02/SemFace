"""Learn one person's real mouth, teeth and eyes from a ~2 minute video of them talking (14 Dec 2026).

Why: the personal refiner of train/refiner/personalize.py learns from GAGAvatar's own refiner drawing ONE photo
(mouth closed), so nobody ever saw the person's real teeth or the inside of their mouth: both are the teacher's
guesses. And the map from MediaPipe's 52 scores to FLAME was fitted on 32 public faces, not on this person's mouth.
A short video of the person talking fixes both:

  track    per frame (resampled to --fps): GAGAvatar_track (FLAME expression, jaw, eyes, the camera, and the aligned
           matted 512 crop, the same crop GAGAvatar was trained on), MediaPipe on the full frame (the 52 scores and
           the head pose exactly as the app sends them, calibrated on the relaxed start), and MediaPipe on the crop
           (lip and eye points: loss weights and the mouth-opening check). Picks the most neutral frontal frame of
           the start as the avatar's photo (avatar.pt), so photo and video share light, hair and camera.
  map      a personal ARKit->FLAME map: the app's map (v3c) plus a ridge step toward this person's tracked FLAME (lambda chosen
           on held-out frames; eye and brow rows can be kept).
  base     the current recipe for comparison and as the start: personalize.py on the new photo (teacher only).
  train    personal refiner v2: GAGAvatar's coarse render at each frame's tracked FLAME + camera -> the REAL crop.
           L1 / SSIM / gradient / LPIPS, extra L1 and LPIPS on the mouth and eyes, and a little distillation from
           GAGAvatar's own refiner on random expressions so that ones the video lacks stay sane.
  check    held-out frames (the last --test-frac of the video): real | current recipe | new, both through the app's
           path (MediaPipe scores -> map -> FLAME, the frame's camera) and with the tracked FLAME; PSNR / LPIPS on
           the face, mouth and eyes, ArcFace identity, mouth-opening correlation; a side-by-side video.
  all      track -> map -> base -> train -> check.

Run on a CUDA machine with GAGAvatar and its tracker (the server: tools/personal_real_run.sh does all of it and
deletes the video afterwards). The person's video and crops are private: keep OUT outside the repo, delete it from
shared machines after training; copy back only avatar.pt, refiner.pt, map.npz and the check.

    python -m train.personal.real_face all --video rec.mp4 --out /tmp/me_real --name me
    python -m train.personal.real_face check --out /tmp/me_real
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GAGA_DIR = ROOT / "third_party" / "GAGAvatar"
STUDENT = ROOT / "weights" / "refiner" / "student_base.pt"
MAP_V2 = ROOT / "weights" / "arkit_to_flame" / "gagavatar_synth_v2.npz"
# the app's default since the evening of 14 Dec (with the sender's lip correction on): the baseline and the start
MAP_V3C = ROOT / "weights" / "arkit_to_flame" / "gagavatar_synth_v3c.npz"
POOL_V2 = ROOT / "outputs" / "refiner" / "server_seed" / "flame_codes_v2.npz"

# MediaPipe mesh indices: lips (outer + inner), eyes (contours), and the points for normalising
MP_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
           78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
MP_LEYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 70, 63, 105, 66, 107]
MP_REYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 300, 293, 334, 296, 336]
MP_INNER_UP, MP_INNER_LO = 13, 14
MP_EYE_OUT = (33, 263)
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2


# ── small helpers ────────────────────────────────────────────────────────────

def _log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mouth_opening(lm: np.ndarray) -> np.ndarray:
    """(N, 478, 2) MediaPipe points -> (N,) inner-lip gap / outer eye-corner distance (NaN where missing)."""
    lm = np.asarray(lm, np.float32)
    gap = np.linalg.norm(lm[:, MP_INNER_UP] - lm[:, MP_INNER_LO], axis=-1)
    eye = np.linalg.norm(lm[:, MP_EYE_OUT[0]] - lm[:, MP_EYE_OUT[1]], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return gap / eye


def region_boxes(lm: Optional[np.ndarray], size: int = 512) -> np.ndarray:
    """(478, 2) points in pixels -> (3, 4) boxes x0, y0, x1, y1: mouth, left eye, right eye (padded). Without
    points: fixed boxes where GAGAvatar's crop puts them."""
    if lm is None or not np.isfinite(lm).all():
        return np.array([[170, 300, 342, 400], [150, 190, 250, 260], [262, 190, 362, 260]], np.float32)
    out = []
    for idx, pad in ((MP_LIPS, 0.35), (MP_LEYE, 0.25), (MP_REYE, 0.25)):
        p = lm[idx]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        w, h = x1 - x0, y1 - y0
        s = max(w, h) * pad
        out.append([x0 - s, y0 - s, x1 + s, y1 + s])
    return np.clip(np.array(out, np.float32), 0, size - 1)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def make_splits(n: int, test_frac: float, val_frac: float, seed: int = 0) -> np.ndarray:
    """The last test_frac of the frames (in time) is test; val_frac of the rest, at random, is val."""
    split = np.full(n, SPLIT_TRAIN, np.int8)
    n_test = int(round(n * test_frac))
    if n_test:
        split[n - n_test:] = SPLIT_TEST
    rest = np.flatnonzero(split == SPLIT_TRAIN)
    rng = np.random.default_rng(seed)
    split[rng.choice(rest, int(round(len(rest) * val_frac)), replace=False)] = SPLIT_VAL
    return split


def frame_times(n_src: int, src_fps: float, fps: float, start_s: float = 0.0, dur_s: float = 0.0) -> np.ndarray:
    """Source frame indices to use: --fps from start_s for dur_s seconds (0 = to the end)."""
    end = n_src / src_fps if dur_s <= 0 else min(n_src / src_fps, start_s + dur_s)
    t = np.arange(start_s, end, 1.0 / fps)
    idx = np.unique(np.clip(np.round(t * src_fps).astype(np.int64), 0, n_src - 1))
    return idx


def iter_frames(video: str, wanted: np.ndarray):
    """(index, BGR frame) for the wanted source frame indices, reading the video once in order."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    want = set(int(i) for i in wanted)
    last = int(max(wanted)) if len(wanted) else -1
    i = 0
    while i <= last:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            yield i, f
        i += 1
    cap.release()


def video_info(video: str) -> tuple[int, float, int, int]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, float(fps), w, h


def smooth_boxes(boxes: list, alpha: float = 0.03) -> np.ndarray:
    """GAGAvatar_track's build_video smoothing (exponential, alpha 0.03), with gaps filled from the last box."""
    out, prev = [], None
    first = next((b for b in boxes if b is not None), None)
    if first is None:
        raise SystemExit("no face found in the video")
    for b in boxes:
        b = prev if b is None else np.asarray(b, np.float64)
        prev = np.asarray(first, np.float64) if prev is None else alpha * b + (1 - alpha) * prev
        out.append(prev)
    return np.stack(out)


def expand_box(b: np.ndarray, scale: float = 1.65) -> np.ndarray:
    """GAGAvatar_track's expand_bbox: a square of sqrt(w h) * scale around the box centre."""
    x0, y0, x1, y1 = b
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = math.sqrt(max(1e-6, (y1 - y0) * (x1 - x0))) * scale
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2])


def crop_square(frame_rgb: np.ndarray, box: np.ndarray, size: int = 512) -> np.ndarray:
    """The box (may leave the frame: zero padding, as torchvision's crop) resized to size x size."""
    import cv2
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = frame_rgb.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame_rgb[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def load_track(out: Path) -> dict:
    z = np.load(out / "track.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def read_crop(out: Path, k: int) -> np.ndarray:
    import cv2
    img = cv2.imread(str(out / "crops" / f"{k:05d}.jpg"))
    return np.ascontiguousarray(img[..., ::-1])


# ── 1. tracking ──────────────────────────────────────────────────────────────

def make_engine(device: str):
    from semface.render.base import add_to_sys_path
    add_to_sys_path(GAGA_DIR)
    from semface.render._win_patches import apply_all
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines import CoreEngine
    try:
        from semface.render.gagavatar import FOCAL
    except ImportError:
        FOCAL = 12.0
    return CoreEngine(focal_length=FOCAL, device=device)


def cmd_track(args) -> None:
    import cv2
    import torch

    from semface.code.calibration import NeutralCalibration, neutral_frames
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    out = Path(args.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    n_src, src_fps, w, h = video_info(args.video)
    idx = frame_times(n_src, src_fps, args.fps, args.start, args.duration)
    _log(f"{args.video}: {n_src} frames {w}x{h} at {src_fps:.2f} fps -> {len(idx)} frames at {args.fps} fps")
    dev = args.device
    engine = make_engine(dev)
    t0 = time.time()

    # pass 1: the head box (VGGHead) and MediaPipe on the full frame, as the app sees it (short side 480)
    mp_full = MediaPipeTracker()                      # video mode, the app's smoothing
    n = len(idx)
    blend = np.full((n, 52), np.nan, np.float32)
    pose = np.full((n, 6), np.nan, np.float32)
    lips_app: list = [None] * n
    boxes: list = []
    scale = 480.0 / min(w, h)
    for k, (i, bgr) in enumerate(iter_frames(args.video, idx)):
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        small = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) \
            if abs(scale - 1) > 1e-3 else rgb
        res = mp_full.process(small, int(i / src_fps * 1000))
        if not res.code.no_face:
            blend[k], pose[k] = res.code.blend, res.code.pose
            lips_app[k] = getattr(mp_full, "last_lips", None)
        with torch.no_grad():
            _, bb, _ = engine.vgghead_encoder(torch.from_numpy(rgb).permute(2, 0, 1), f"f{k}", only_vgghead=True)
        boxes.append(None if bb is None else bb.cpu().numpy().astype(np.float64))
        if k % 200 == 0:
            _log(f"  pass 1: {k}/{n}")
    mp_full.close()
    sm = smooth_boxes(boxes)
    _log(f"pass 1 done ({time.time() - t0:.0f} s); faces in {sum(b is not None for b in boxes)}/{n} frames")

    # pass 2: the matted 512 crop, MediaPipe on it (lip/eye points), and EMICA + VGGHead for the FLAME fit
    mp_crop = MediaPipeTracker(mode="image", smoothing=False)
    crop_lm = np.full((n, 478, 2), np.nan, np.float32)
    base = {}
    keys = [f"rf_{k:05d}" for k in range(n)]
    from torch.utils.data import default_collate
    for k, (i, bgr) in enumerate(iter_frames(args.video, idx)):
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        crop = crop_square(rgb, expand_box(sm[k]), 512)
        t = torch.from_numpy(crop).permute(2, 0, 1).float().to(dev)
        with torch.no_grad():
            t = engine.matting_engine.forward(t / 255.0, return_type="matting", background_rgb=0.0).clamp(0, 1) * 255
        crop = t.round().byte().permute(1, 2, 0).cpu().numpy()
        cv2.imwrite(str(out / "crops" / f"{k:05d}.jpg"), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        r = mp_crop.process(crop, 0)
        if r.landmarks is not None:
            crop_lm[k] = r.landmarks[:, :2] * 512.0
        with torch.no_grad():
            em_in = engine.emica_data_engine(t, keys[k])
            if em_in is None:
                continue
            em_in = default_collate([em_in])
            em_in = {kk: (v.to(dev) if hasattr(v, "to") else v) for kk, v in em_in.items()}
            em = engine.emica_encoder(em_in)
            vgg, bb2, lm70 = engine.vgghead_encoder(t, keys[k])
            if vgg is None:
                continue
            em, vgg = engine._process_emica_vgg(em, vgg, lm70)
        base[keys[k]] = {"emica_results": em, "vgg_results": vgg, "bbox": bb2.cpu().numpy() / 512.0}
        if k % 200 == 0:
            _log(f"  pass 2: {k}/{n}")
    mp_crop.close()
    _log(f"pass 2 done ({time.time() - t0:.0f} s); EMICA+VGG on {len(base)}/{n}")

    optim = engine.track_optim(base, None, None, share_id=True)      # camera + eyes, shared shape per batch
    del engine
    torch.cuda.empty_cache()
    exp = np.full((n, 100), np.nan, np.float32)
    pcode = np.full((n, 6), np.nan, np.float32)
    eye = np.full((n, 6), np.nan, np.float32)
    tf = np.full((n, 3, 4), np.nan, np.float32)
    shapes = []
    for k, key in enumerate(keys):
        r = optim.get(key)
        if r is None:
            continue
        exp[k], pcode[k], eye[k] = r["expcode"][:100], r["posecode"][:6], r["eyecode"][:6]
        tf[k] = np.asarray(r["transform_matrix"], np.float32).reshape(3, 4)
        shapes.append(r["shapecode"])
    tracked = np.isfinite(exp).all(1)
    has_mp = np.isfinite(blend).all(1)
    has_lm = np.isfinite(crop_lm).all((1, 2))
    valid = tracked & has_mp
    t_s = idx / src_fps

    # calibration: the most neutral frames of the relaxed start, as the app's camera calibration
    start = np.flatnonzero(valid & (t_s - t_s[0] <= args.calib_s))
    if len(start) < 5:
        start = np.flatnonzero(valid)[:max(5, int(args.calib_s * args.fps))]
    pick = start[neutral_frames(pose[start], blend[start], fraction=0.5, min_frames=5)]
    lips_known = [lips_app[i] for i in pick]
    calib = NeutralCalibration.from_frames(blend[pick], lips_known if all(p is not None for p in lips_known) else None)
    blend_cal = np.where(has_mp[:, None], calib.apply(np.nan_to_num(blend)), np.nan).astype(np.float32)

    split = make_splits(n, args.test_frac, args.val_frac)
    # the photo: the most neutral, frontal, tracked frame of the first --photo-s seconds of the training part
    cand = np.flatnonzero(valid & has_lm & (split == SPLIT_TRAIN) & (t_s - t_s[0] <= args.photo_s))
    if not len(cand):
        cand = np.flatnonzero(valid & (split == SPLIT_TRAIN))
    photo = int(cand[np.argmin(neutral_score_safe(pose[cand], blend[cand]))])
    shape = np.mean(np.stack(shapes), 0).astype(np.float32) if shapes else None
    crop = read_crop(out, photo)
    avatar = {"image": np.ascontiguousarray(crop.transpose(2, 0, 1)), "shapecode": shape,
              "transform_matrix": tf[photo], "spec": f"personal/{args.name}_real",
              "source": f"frame {photo} ({t_s[photo]:.2f} s) of {Path(args.video).name}"}
    torch.save(avatar, out / "avatar.pt")
    L = next((np.asarray(p).reshape(-1, 2).shape[0] for p in lips_app if p is not None), 0)
    lips_arr = np.stack([np.full((L, 2), np.nan, np.float32) if p is None else np.asarray(p, np.float32).reshape(L, 2)
                         for p in lips_app]) if L else np.zeros((n, 0, 2), np.float32)
    np.savez_compressed(out / "track.npz", src_index=idx, t_s=t_s.astype(np.float32), expcode=exp, posecode=pcode,
                        eyecode=eye, transform=tf, shapecode=shape if shape is not None else np.zeros(300, np.float32),
                        blend_raw=blend, blend_cal=blend_cal, pose_mp=pose, neutral=calib.neutral,
                        calib_lips=np.asarray(calib.lips if calib.lips is not None else np.zeros((0, 2)), np.float32),
                        lips_app=lips_arr, crop_lm=crop_lm.astype(np.float16), split=split, valid=valid,
                        has_lm=has_lm, photo=np.int64(photo), fps=np.float32(args.fps), src_fps=np.float32(src_fps))
    info = {"video": Path(args.video).name, "frames": n, "fps": args.fps, "tracked": int(tracked.sum()),
            "mediapipe": int(has_mp.sum()), "crop_landmarks": int(has_lm.sum()), "valid": int(valid.sum()),
            "photo_frame": photo, "photo_t_s": round(float(t_s[photo]), 2),
            "splits": {s: int((split == v).sum()) for s, v in (("train", 0), ("val", 1), ("test", 2))},
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "track.json").write_text(json.dumps(info, indent=2))
    _log("track:", json.dumps(info))


def neutral_score_safe(pose: np.ndarray, blend: np.ndarray) -> np.ndarray:
    from semface.code.calibration import neutral_score
    return np.nan_to_num(neutral_score(np.nan_to_num(pose), np.nan_to_num(blend)), nan=1e9)


# ── 2. personal map ──────────────────────────────────────────────────────────

LIP_REST_QUIET, LIP_REST_RATE = 0.1, 0.01          # semface/app/codec.py SenderCodec (the app's lip correction)


def app_blend(tr: dict, lip_correction: bool = True) -> np.ndarray:
    """(N, 52) the calibrated scores as the app sends them: with the sender's lip correction (semface/code/
    lip_refine.py, the same rest-following as SenderCodec._refine_lips) when on. NaN rows -> 0."""
    X = np.nan_to_num(tr["blend_cal"]).astype(np.float32).copy()
    if not lip_correction:
        return X
    from semface.code.channels import MOUTH_ARTICULATION_IDX, MOUTH_EMOTION_IDX
    from semface.code.lip_refine import LipRefiner
    lr = LipRefiner.default()
    lips = tr.get("lips_app")
    rest = tr.get("calib_lips")
    if lr is None or lips is None or lips.ndim != 3 or lips.shape[1] == 0 or rest is None or rest.size == 0:
        _log("no lip correction (no weights or no lip points): scores without it")
        return X
    mouth = np.array([*MOUTH_ARTICULATION_IDX, *MOUTH_EMOTION_IDX])
    rest = np.asarray(rest, np.float64).reshape(lips.shape[1], 2).copy()
    ok = np.isfinite(tr["blend_cal"]).all(1)
    for k in range(len(X)):
        p = lips[k]
        if not ok[k] or not np.isfinite(p).all():
            continue
        off = p - rest
        if X[k, mouth].max() < LIP_REST_QUIET:
            rest += LIP_REST_RATE * off
        X[k] = lr(X[k], off)
    return X


def flame_landmarks(device: str):
    """GAGAvatar_track's FLAME with landmarks (68 + 2 eyes), scale 1, for map checks."""
    from semface.render.base import add_to_sys_path
    add_to_sys_path(GAGA_DIR)
    from semface.render._win_patches import apply_all
    apply_all()
    from gagavatar.libs.GAGAvatar_track.engines.flame_model import FLAMEModel
    return FLAMEModel(n_shape=300, n_exp=100, scale=1.0).to(device)


def map_targets(tr: dict) -> np.ndarray:
    """Tracked FLAME as the map's output: [expression 100 | jaw 3 | eyes 6]."""
    return np.concatenate([tr["expcode"], tr["posecode"][:, 3:6], tr["eyecode"]], 1).astype(np.float32)


def lip_metrics(flame, shape: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray, device: str) -> dict:
    """FLAME lip landmarks (48-67) of the map's output against the tracked FLAME: mouth-opening r and error, and
    the mean lip landmark error, both in units of the eye-corner distance."""
    import torch
    with torch.no_grad():
        def lm(y):
            y = torch.from_numpy(y).to(device)
            pose = torch.cat([torch.zeros_like(y[:, 100:103]), y[:, 100:103]], 1)
            s = torch.from_numpy(shape).to(device)[None].expand(len(y), -1)
            _, l = flame(shape_params=s, expression_params=y[:, :100], pose_params=pose, eye_pose_params=y[:, 103:109])
            return l[:, :68].cpu().numpy()
        a, b = lm(y_pred), lm(y_true)
    eye = np.linalg.norm(b[:, 36] - b[:, 45], axis=-1)[:, None]
    open_a = np.linalg.norm(a[:, 62] - a[:, 66], axis=-1) / eye[:, 0]
    open_b = np.linalg.norm(b[:, 62] - b[:, 66], axis=-1) / eye[:, 0]
    lip_err = (np.linalg.norm(a[:, 48:68] - b[:, 48:68], axis=-1) / eye).mean()
    return {"open_r": corr(open_a, open_b), "open_mae": float(np.mean(np.abs(open_a - open_b))),
            "lip_err": float(lip_err), "n": int(len(y_pred))}


def fit_ridge(X: np.ndarray, Y: np.ndarray, W0: np.ndarray, b0: np.ndarray, lam: float, lam_b: float,
              rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """min |X W + b - Y|^2 + lam |W - W0|^2 + lam_b |b - b0|^2 over the given rows of W (the others stay W0)."""
    n = len(X)
    Xs = X[:, rows]
    Yr = Y - X[:, ~rows] @ W0[~rows] if (~rows).any() else Y
    X1 = np.concatenate([Xs, np.ones((n, 1), np.float64)], 1)
    R = np.diag(np.concatenate([np.full(rows.sum(), lam), [lam_b]]))
    T0 = np.concatenate([W0[rows], b0[None]], 0)
    theta = np.linalg.solve(X1.T @ X1 + R, X1.T @ Yr + R @ T0)
    W = W0.copy()
    W[rows] = theta[:-1]
    return W.astype(np.float32), theta[-1].astype(np.float32)


def cmd_map(args) -> None:
    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.code.channels import ARKIT_52
    out = Path(args.out)
    tr = load_track(out)
    old = ArkitToFlame.load(args.base_map)
    if old.use_pose or old.W.shape != (52, 109):
        raise SystemExit(f"{args.base_map}: expected a 52 x 109 map without pose inputs")
    ok = tr["valid"].astype(bool)
    X = app_blend(tr, args.lip_correction).astype(np.float64)
    Y = map_targets(tr).astype(np.float64)
    if old.curve_x is not None:
        X = old.apply_curves(np.nan_to_num(X).astype(np.float32)).astype(np.float64)
    sp = tr["split"]
    tri, vai, tei = (np.flatnonzero(ok & (sp == s)) for s in (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST))
    rows = np.ones(52, bool)
    if args.keep_eyes:
        rows = np.array([not c.startswith(("eye", "brow")) for c in ARKIT_52])
    flame = flame_landmarks(args.device)
    shape = tr["shapecode"].astype(np.float32)
    W0, b0 = old.W.astype(np.float64), old.b.astype(np.float64)
    n = max(1, len(tri))
    res = {"base": {"val": lip_metrics(flame, shape, (X[vai] @ W0 + b0).astype(np.float32), Y[vai].astype(np.float32), args.device)}}
    best = None
    for lam in args.lams:
        W, b = fit_ridge(X[tri], Y[tri], W0, b0, lam * n / 1000.0, lam * n / 1000.0, rows)
        m = lip_metrics(flame, shape, (X[vai] @ W + b).astype(np.float32), Y[vai].astype(np.float32), args.device)
        res[f"lam{lam:g}"] = {"val": m}
        _log(f"  lambda {lam:g}: val open r {m['open_r']:.3f}, lip err {m['lip_err']:.4f}")
        if best is None or m["lip_err"] < best[0]:
            best = (m["lip_err"], lam, W, b)
    _, lam, W, b = best
    test = {"base": lip_metrics(flame, shape, (X[tei] @ W0 + b0).astype(np.float32), Y[tei].astype(np.float32), args.device),
            "personal": lip_metrics(flame, shape, (X[tei] @ W + b).astype(np.float32), Y[tei].astype(np.float32), args.device)}
    meta = dict(old.meta)
    meta.update({"source": f"personal map from {args.base_map.name if hasattr(args.base_map, 'name') else args.base_map}"
                 f" + ridge on {len(tri)} frames of one person (train/personal/real_face.py)", "lambda": lam,
                 "keep_eyes": bool(args.keep_eyes), "lip_correction": bool(args.lip_correction)})
    m = ArkitToFlame(W, b, 100, head_rotation=old.head_rotation, meta=meta,
                     curve_x=old.curve_x, curve_y=old.curve_y)
    m.save(out / "map.npz")
    report = {"base_map": str(args.base_map), "lip_correction": bool(args.lip_correction), "lambda": lam,
              "train": len(tri), "val": len(vai), "test": len(tei), "sweep": res, "test_metrics": test}
    (out / "map.json").write_text(json.dumps(report, indent=2))
    _log(f"map: lambda {lam:g}; test mouth-opening r {test['base']['open_r']:.3f} -> {test['personal']['open_r']:.3f}, "
         f"lip error {test['base']['lip_err']:.4f} -> {test['personal']['lip_err']:.4f} "
         f"(base {Path(args.base_map).name}, lip correction {'on' if args.lip_correction else 'off'})")


# ── rendering at a tracked frame ─────────────────────────────────────────────

class FrameRenderer:
    """GAGAvatar's coarse features of the avatar at a frame's FLAME and camera (the tracked frame's own camera, so
    the render lines up with that frame's crop), and the refiners on top."""

    def __init__(self, avatar_path: Path, device: str = "cuda", teacher: bool = True):
        import torch

        from semface.render.gagavatar import N_FLAME_VERTS, GAGAvatarConfig, GAGAvatarRenderer
        self.torch = torch
        self.r = GAGAvatarRenderer(GAGAvatarConfig(device=device, fp16=True, track_cache=None))
        self.r.load()
        av = torch.load(avatar_path, map_location="cpu", weights_only=False)
        self.avatar = self.r.build_from_tracked(av)
        self.dev = self.r.device
        self.nv = N_FLAME_VERTS
        self.xyz = self.avatar.state["gs"]["xyz"].clone()

    def features(self, exp, pose6, eye, tf):
        """(100,), (6,), (6,), (3, 4) numpy -> (1, 32, 512, 512) float32 on the GPU."""
        torch = self.torch
        st = self.avatar.state
        with torch.no_grad():
            e = torch.as_tensor(exp, dtype=torch.float32, device=self.dev)[None]
            p = torch.as_tensor(pose6, dtype=torch.float32, device=self.dev)[None].clone()
            p[:, :3] = 0.0                                          # the head turn is in the camera
            y = torch.as_tensor(eye, dtype=torch.float32, device=self.dev)[None]
            pts = self.r.flame(shape_params=st["shape"], pose_params=p, expression_params=e, eye_pose_params=y).float()
            gs = dict(st["gs"])
            xyz = self.xyz
            xyz[:, :self.nv] = pts
            gs["xyz"] = xyz
            cam = torch.as_tensor(np.asarray(tf, np.float32), device=self.dev)[None]
            return self.r._render_gaussian(gs_params=gs, cam_matrix=cam, cam_params=self.r.model.cam_params)["images"]

    def teacher(self, feat):
        return self.r.refine(feat).float().clamp(0, 1)


def frame_flame(tr: dict, k: int, mapping=None, x: Optional[np.ndarray] = None) -> tuple:
    """(exp, pose6, eye, camera) of frame k: tracked, or through `mapping` from the frame's scores as the app sends
    them (`x`, default the calibrated ones; the camera stays the tracked one, so only the face's motion differs)."""
    tf = tr["transform"][k]
    if mapping is None:
        return tr["expcode"][k], tr["posecode"][k], tr["eyecode"][k], tf
    y = mapping(np.nan_to_num(tr["blend_cal"][k]) if x is None else x)
    pose6 = np.concatenate([np.zeros(3, np.float32), y["jaw_pose"]])
    return y["expression"], pose6, y["eye_pose"], tf


# ── 3. baseline (the current recipe) ─────────────────────────────────────────

def cmd_base(args) -> None:
    """personalize.py on the new photo: the current recipe, the comparison and the start of `train`."""
    from train.refiner import personalize
    out = Path(args.out)
    if (out / "base" / "refiner.pt").is_file() and not args.force:
        _log("base: exists")
        return
    personalize.main(["--avatar", str(out / "avatar.pt"), "--name", "base", "--out-root", str(out),
                      "--student", str(args.student), "--steps", str(args.base_steps), "--no-check"])


# ── 4. personal refiner v2 ───────────────────────────────────────────────────

def _boxes_tensor(tr: dict, ks: np.ndarray):
    lm = tr["crop_lm"].astype(np.float32)
    return np.stack([region_boxes(lm[k] if tr["has_lm"][k] else None) for k in ks])


def _roi(img, boxes, size):
    """(B, 3, H, W), (B, 4) pixel boxes -> (B, 3, size[0], size[1]) crops (bilinear)."""
    from torchvision.ops import roi_align
    torch = __import__("torch")
    idx = torch.arange(len(boxes), device=img.device, dtype=img.dtype)[:, None]
    return roi_align(img, torch.cat([idx, boxes.to(img.dtype)], 1), size, spatial_scale=1.0, aligned=True)


def cmd_train(args) -> None:
    import torch

    from semface.render.fast_refiner import FastRefiner, FastRefinerConfig, load_student, save_student
    from train.refiner.losses import DistillLoss, make_lpips
    out = Path(args.out)
    tr = load_track(out)
    init = Path(args.init) if args.init else out / "base" / "refiner.pt"
    if not init.is_file():
        init = Path(args.student)
    fr = FrameRenderer(out / "avatar.pt", args.device)
    dev = fr.dev
    src = load_student(init, device="cpu")
    model = FastRefiner(FastRefinerConfig(**src.config.to_dict()))
    model.load_state_dict(src.state_dict())
    model = model.to(dev).train()
    for p in model.parameters():
        p.requires_grad_(True)
    ema = FastRefiner(model.config).to(dev).eval()
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    ok = tr["valid"].astype(bool)
    train_k = np.flatnonzero(ok & (tr["split"] == SPLIT_TRAIN))
    val_k = np.flatnonzero(ok & (tr["split"] == SPLIT_VAL))[:16]
    _log(f"train: {len(train_k)} frames, init {init}")
    crops = {int(k): torch.from_numpy(read_crop(out, int(k))).permute(2, 0, 1).contiguous() for k in train_k}
    boxes = {int(k): torch.from_numpy(b) for k, b in zip(train_k, _boxes_tensor(tr, train_k))}
    loss_fn = DistillLoss(w_l1=1.0, w_ssim=0.2, w_grad=0.5, w_lpips=args.w_lpips, perceptual=args.perceptual).to(dev)
    lp_region = make_lpips("alex")
    if lp_region is not None:
        lp_region = lp_region.to(dev)
    pool = None
    if args.w_distill > 0 and POOL_V2.is_file():
        z = np.load(POOL_V2)
        pool = np.concatenate([z["expression"][:, :100], z["jaw_pose"][:, :3], z["eye_pose"][:, :6]], 1).astype(np.float32)
        _log(f"distillation pool: {POOL_V2.name} {pool.shape}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(args.seed)
    run = out / "train_run"
    run.mkdir(exist_ok=True)
    log_rows = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / max(1, args.warmup)) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        ks = rng.choice(train_k, args.batch, replace=False)
        feats = torch.cat([fr.features(*frame_flame(tr, int(k))) for k in ks])
        target = torch.stack([crops[int(k)] for k in ks]).to(dev).float() / 255.0
        bx = torch.stack([boxes[int(k)] for k in ks]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(feats)
        pred = pred.float()
        loss, terms = loss_fn(pred, target)
        # extra weight on the mouth and the eyes: L1 and LPIPS on their crops
        mouth_p, mouth_t = _roi(pred, bx[:, 0], (96, 128)), _roi(target, bx[:, 0], (96, 128))
        eyes_p = torch.cat([_roi(pred, bx[:, 1], (64, 96)), _roi(pred, bx[:, 2], (64, 96))])
        eyes_t = torch.cat([_roi(target, bx[:, 1], (64, 96)), _roi(target, bx[:, 2], (64, 96))])
        reg = args.w_mouth * (mouth_p - mouth_t).abs().mean() + args.w_eyes * (eyes_p - eyes_t).abs().mean()
        if lp_region is not None and args.w_mouth_lpips > 0:
            reg = reg + args.w_mouth_lpips * lp_region(mouth_p.clamp(0, 1) * 2 - 1, mouth_t * 2 - 1).mean()
        loss = loss + reg
        if pool is not None and step % args.distill_every == 0:
            row = pool[rng.integers(len(pool))]
            kk = int(rng.choice(train_k))
            f2 = fr.features(row[:100], np.concatenate([np.zeros(3, np.float32), row[100:103]]), row[103:109],
                             tr["transform"][kk])
            with torch.no_grad():
                t2 = fr.teacher(f2)
            with torch.autocast("cuda", dtype=torch.float16):
                p2 = model(f2)
            l2, _ = loss_fn(p2.float(), t2)
            loss = loss + args.w_distill * l2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "loss": float(loss.detach()), "lr": lr, "s_per_step": (time.time() - t0) / step,
                   **{k: float(v.detach()) for k, v in terms.items()}, "region": float(reg.detach())}
            if len(val_k):
                row["val_psnr"], row["val_mouth_psnr"] = _val_psnr(fr, ema, tr, out, val_k)
            log_rows.append(row)
            _log("  " + " ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    save_student(out / "refiner.pt", ema, meta={"recipe": "real frames (train/personal/real_face.py)",
                                                "init": str(init), "steps": args.steps, "frames": int(len(train_k)),
                                                "w_distill": args.w_distill, "w_mouth": args.w_mouth})
    (out / "train.json").write_text(json.dumps({"init": str(init), "rows": log_rows,
                                                "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    _log(f"train: done in {(time.time() - t0) / 60:.1f} min -> {out / 'refiner.pt'}")


def _psnr(a, b) -> float:
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def _val_psnr(fr, model, tr, out, ks) -> tuple[float, float]:
    import torch
    full, mouth = [], []
    with torch.no_grad():
        for k in ks:
            f = fr.features(*frame_flame(tr, int(k)))
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(f).float().clamp(0, 1)
            t = torch.from_numpy(read_crop(out, int(k))).permute(2, 0, 1)[None].to(fr.dev).float() / 255
            b = torch.from_numpy(_boxes_tensor(tr, np.array([k]))[:, 0]).to(fr.dev)
            full.append(_psnr(p, t))
            mouth.append(_psnr(_roi(p, b, (96, 128)), _roi(t, b, (96, 128))))
    return float(np.mean(full)), float(np.mean(mouth))


# ── 5. check ─────────────────────────────────────────────────────────────────

def cmd_check(args) -> None:
    import cv2
    import torch

    from semface.code.arkit_to_flame import ArkitToFlame
    from semface.render.fast_refiner import load_student
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    from train.refiner.losses import make_lpips
    out = Path(args.out)
    tr = load_track(out)
    fr = FrameRenderer(out / "avatar.pt", args.device)
    dev = fr.dev
    ok = tr["valid"].astype(bool)
    test_k = np.flatnonzero(ok & (tr["split"] == SPLIT_TEST))
    if args.max_frames and len(test_k) > args.max_frames:
        test_k = test_k[np.linspace(0, len(test_k) - 1, args.max_frames).round().astype(int)]
    maps = {"base": ArkitToFlame.load(args.base_map)}
    X = app_blend(tr, args.lip_correction)
    if (out / "map.npz").is_file():
        maps["personal"] = ArkitToFlame.load(out / "map.npz")
    refs = {"shared": load_student(args.student, device=dev, half=True)}
    if (out / "base" / "refiner.pt").is_file():
        refs["current"] = load_student(out / "base" / "refiner.pt", device=dev, half=True)
    if (out / "refiner.pt").is_file():
        refs["new"] = load_student(out / "refiner.pt", device=dev, half=True)
    # what is compared: (refiner, map or None = tracked FLAME)
    variants = {"shared+base": ("shared", "base"), "current+base": ("current", "base"),
                "current+tracked": ("current", None), "new+tracked": ("new", None), "new+base": ("new", "base"),
                "new+personal": ("new", "personal"), "current+personal": ("current", "personal")}
    variants = {n: v for n, v in variants.items() if v[0] in refs and (v[1] is None or v[1] in maps)}
    lp = make_lpips("alex")
    lp = lp.to(dev) if lp is not None else None
    try:
        from train.refiner.identity import IdentityLoss
        ident = IdentityLoss().to(dev)
    except Exception as exc:                                        # no ArcFace model here
        _log(f"no identity check ({exc})")
        ident = None
    mp = MediaPipeTracker(mode="image", smoothing=False)
    acc = {n: {"psnr": [], "lpips": [], "mouth_psnr": [], "mouth_lpips": [], "eyes_psnr": [], "id": [], "open": []}
           for n in variants}
    real_open = []
    show = [n for n in ("current+base", "new+personal", "new+base") if n in variants][:2]
    vw = None
    if args.video_out:
        vw = cv2.VideoWriter(str(out / "check.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(tr["fps"]) if args.fps <= 0 else args.fps,
                             (256 * (1 + len(show)), 256 + 24))
    with torch.no_grad():
        for j, k in enumerate(test_k):
            k = int(k)
            real = torch.from_numpy(read_crop(out, k)).permute(2, 0, 1)[None].to(dev).float() / 255
            bx = torch.from_numpy(_boxes_tensor(tr, np.array([k]))).to(dev)[0]
            lm_real = tr["crop_lm"][k].astype(np.float32)
            real_open.append(float(mouth_opening(lm_real[None])[0]) if tr["has_lm"][k] else np.nan)
            tiles = {}
            feats = {}
            for n, (rk, mk) in variants.items():
                key = mk or "tracked"
                if key not in feats:
                    feats[key] = fr.features(*frame_flame(tr, k, None if mk is None else maps[mk], X[k]))
                pred = refs[rk](feats[key].half()).float().clamp(0, 1)
                a = acc[n]
                a["psnr"].append(_psnr(pred, real))
                mp_, mt = _roi(pred, bx[None, 0], (96, 128)), _roi(real, bx[None, 0], (96, 128))
                a["mouth_psnr"].append(_psnr(mp_, mt))
                ep = torch.cat([_roi(pred, bx[None, 1], (64, 96)), _roi(pred, bx[None, 2], (64, 96))])
                et = torch.cat([_roi(real, bx[None, 1], (64, 96)), _roi(real, bx[None, 2], (64, 96))])
                a["eyes_psnr"].append(_psnr(ep, et))
                if lp is not None:
                    a["lpips"].append(float(lp(pred * 2 - 1, real * 2 - 1).mean()))
                    a["mouth_lpips"].append(float(lp(mp_ * 2 - 1, mt * 2 - 1).mean()))
                if ident is not None:
                    a["id"].append(float((ident.embed(pred) * ident.embed(real)).sum()))
                img = (pred[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                r = mp.process(img, 0)
                a["open"].append(float(mouth_opening((r.landmarks[None, :, :2] * 512.0))[0]) if r.landmarks is not None else np.nan)
                if n in show:
                    tiles[n] = img
            if vw is not None:
                row = [cv2.resize((real[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), (256, 256))]
                row += [cv2.resize(tiles[n], (256, 256)) for n in show]
                bar = np.full((24, 256 * len(row), 3), 255, np.uint8)
                for c, lab in enumerate(["real (held out)"] + [{"current+base": "current recipe", "new+personal":
                                                               "new (map + refiner)", "new+base": "new refiner, old map"}[n]
                                                              for n in show]):
                    cv2.putText(bar, lab, (6 + 256 * c, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                vw.write(np.concatenate([bar, np.concatenate(row, 1)], 0)[..., ::-1])
    if vw is not None:
        vw.release()
    mp.close()
    real_open = np.array(real_open)
    summary = {}
    for n, a in acc.items():
        s = {k: float(np.nanmean(v)) for k, v in a.items() if v and k != "open"}
        s["mouth_open_r"] = corr(np.array(a["open"]), real_open)
        summary[n] = {k: round(v, 4) for k, v in s.items()}
    res = {"frames": int(len(test_k)), "base_map": str(args.base_map), "lip_correction": bool(args.lip_correction),
           "variants": summary,
           "note": "held-out frames (the last part of the video); render at the frame's tracked camera; "
                   "'+tracked' = the tracked FLAME, '+base'/'+personal' = the app's path (MediaPipe scores, with the "
                   "sender's lip correction if on, -> map); 'current' = personalize.py on the same photo"}
    (out / "check.json").write_text(json.dumps(res, indent=2))
    _log("check:\n" + "\n".join(f"  {n:18s} " + "  ".join(f"{k} {v}" for k, v in s.items()) for n, s in summary.items()))


# ── all ──────────────────────────────────────────────────────────────────────

def cmd_all(args) -> None:
    out = Path(args.out)
    if not (out / "track.npz").is_file() or args.force:
        cmd_track(args)
    _free()
    cmd_map(args)
    _free()
    cmd_base(args)
    _free()
    cmd_train(args)
    _free()
    cmd_check(args)


def _free() -> None:
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, video=False):
        p.add_argument("--out", required=True, help="work folder (private: crops of the person)")
        p.add_argument("--name", default="me")
        p.add_argument("--device", default="cuda")
        p.add_argument("--student", default=str(STUDENT))
        p.add_argument("--base-map", type=Path, default=MAP_V3C, help="the map the app uses now (start and baseline)")
        p.add_argument("--lip-correction", action=argparse.BooleanOptionalAction, default=True,
                       help="the scores as the app sends them, with the sender's lip correction")
        if video:
            p.add_argument("--video", required=True)
            p.add_argument("--fps", type=float, default=10.0, help="frames per second used (10 was validated)")
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--duration", type=float, default=0.0, help="seconds (0 = all)")
            p.add_argument("--calib-s", type=float, default=3.0, help="the relaxed start, for the neutral face")
            p.add_argument("--photo-s", type=float, default=6.0, help="the photo comes from the first seconds")
            p.add_argument("--test-frac", type=float, default=0.2)
            p.add_argument("--val-frac", type=float, default=0.05)

    def map_opts(p):
        p.add_argument("--lams", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
        p.add_argument("--keep-eyes", action=argparse.BooleanOptionalAction, default=True,
                       help="keep the base map's eye and brow rows (v3c's are fitted on real eyelids)")

    def train_opts(p):
        p.add_argument("--init", default="", help="refiner to start from (default: OUT/base/refiner.pt)")
        p.add_argument("--steps", type=int, default=3000)
        p.add_argument("--batch", type=int, default=4)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--warmup", type=int, default=100)
        p.add_argument("--ema", type=float, default=0.995)
        p.add_argument("--w-lpips", type=float, default=0.2)
        p.add_argument("--perceptual", default="auto")
        p.add_argument("--w-mouth", type=float, default=2.0)
        p.add_argument("--w-mouth-lpips", type=float, default=0.3)
        p.add_argument("--w-eyes", type=float, default=1.0)
        p.add_argument("--w-distill", type=float, default=0.25)
        p.add_argument("--distill-every", type=int, default=2)
        p.add_argument("--log-every", type=int, default=250)
        p.add_argument("--seed", type=int, default=0)

    def base_opts(p):
        p.add_argument("--base-steps", type=int, default=2500)
        p.add_argument("--force", action="store_true")

    def check_opts(p):
        p.add_argument("--max-frames", type=int, default=240)
        p.add_argument("--video-out", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--fps", type=float, default=0.0, help="check video fps (0 = the tracking fps)")

    p = sub.add_parser("track"); common(p, video=True)
    p = sub.add_parser("map"); common(p); map_opts(p)
    p = sub.add_parser("base"); common(p); base_opts(p)
    p = sub.add_parser("train"); common(p); train_opts(p)
    p = sub.add_parser("check"); common(p); check_opts(p)
    p = sub.add_parser("all"); common(p, video=True); map_opts(p); base_opts(p); train_opts(p)
    p.add_argument("--max-frames", type=int, default=240)
    p.add_argument("--video-out", action=argparse.BooleanOptionalAction, default=True)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    {"track": cmd_track, "map": cmd_map, "base": cmd_base, "train": cmd_train, "check": cmd_check,
     "all": cmd_all}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
