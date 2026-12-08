"""FFHQ photos as one-reference "clips", in prepare.py's layout, so the HDTF
tools work unchanged: track_refs.py tracks them, export_tracked.py exports them
by identity split (a photo is one identity; FFHQ is Flickr, mostly distinct people).

Why (8 Dec 2026): the refiner needs avatars, not videos (one reference per
person, FLAME codes are sampled), and unseen faces are limited by how many
people it has seen (v3: 256). FFHQ has 70k people. Source: the 512 px Parquet
mirror Ryan-sjtu/ffhq512-caption (54 shards of ~1,300 images, 500 MB each). The
FFHQ licence (CC BY-NC-SA 4.0, NVIDIA) applies: research use only.

    hf download Ryan-sjtu/ffhq512-caption --repo-type dataset \\
        --include "data/train-0000[0-3]-*" --local-dir ~/semface_data/ffhq512
    python -m train.data.ffhq_refs --parquet "~/semface_data/ffhq512/data/*.parquet" \\
        --out ~/semface_data/ffhq/prep
    python -m train.data.track_refs --manifest ~/semface_data/ffhq/prep/manifest.jsonl --gpu 0
    python -m train.refiner.export_tracked hdtf --manifest ~/semface_data/ffhq/prep/manifest.jsonl \\
        --split train --out ~/semface_data/refiner_tracked/ffhq_train

Filter (MediaPipe on the 512 px photo, the same tracker the call uses): exactly
one face, head within +-30 deg yaw / +-20 pitch, face at least 30 % of the image
wide, mouth not wide open (jawOpen < 0.5: the reference expression is baked into
the avatar). Resumable: photos with a meta.json are skipped.
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data import records as R  # noqa: E402

MAX_YAW, MAX_PITCH, MIN_FACE_FRAC, MAX_JAW = 30.0, 20.0, 0.30, 0.5


def iter_parquet(files: list[str]):
    """(global index, PNG/JPEG bytes) over the shards, in file order."""
    import pyarrow.parquet as pq
    n = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            for cell in batch.column(0).to_pylist():
                yield n, (cell["bytes"] if isinstance(cell, dict) else cell)
                n += 1


def check_face(tracker, rgb: np.ndarray) -> tuple[bool, str, dict]:
    """(usable, reason, stats) from MediaPipe on the photo."""
    from semface.code.channels import ARKIT_INDEX
    res = tracker.process(rgb, 0)
    if res.code.no_face:
        return False, "no face", {}
    lm = np.asarray(res.landmarks)[:, :2]
    width = float(lm[:, 0].max() - lm[:, 0].min())           # normalised to the image width
    yaw, pitch = float(res.raw_pose[0]), float(res.raw_pose[1])
    jaw = float(res.raw_blend[ARKIT_INDEX["jawOpen"]])
    stats = {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "face_frac": round(width, 3), "jaw_open": round(jaw, 3)}
    if abs(yaw) > MAX_YAW or abs(pitch) > MAX_PITCH:
        return False, "head turned", stats
    if width < MIN_FACE_FRAC:
        return False, "face too small", stats
    if jaw > MAX_JAW:
        return False, "mouth open", stats
    return True, "", stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", nargs="+", required=True, help="shard files (globs ok, ~ expanded)")
    ap.add_argument("--out", required=True, help="PREP folder (clips/, manifest.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos")
    ap.add_argument("--seed", type=int, default=R.DEFAULT_SEED)
    args = ap.parse_args(argv)
    files = sorted({f for g in args.parquet for f in glob.glob(os.path.expanduser(g))})
    if not files:
        ap.error("no parquet files")
    out = Path(os.path.expanduser(args.out))
    (out / "clips").mkdir(parents=True, exist_ok=True)

    import cv2
    from PIL import Image
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    counts: dict[str, int] = {}
    with MediaPipeTracker(mode="image", smoothing=False) as tracker:
        for i, data in iter_parquet(files):
            if args.limit and i >= args.limit:
                break
            cid = f"ffhq_{i:05d}"
            d = out / "clips" / cid
            if R.read_meta(d) is not None:
                counts["done before"] = counts.get("done before", 0) + 1
                continue
            d.mkdir(parents=True, exist_ok=True)
            rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            if rgb.shape[:2] != (512, 512):
                rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
            ok, reason, stats = check_face(tracker, np.ascontiguousarray(rgb))
            meta = {"version": R.VERSION, "id": cid, "source": f"ffhq512 #{i}", "rel": cid,
                    "clip_dir": f"clips/{cid}", "dataset": "ffhq", "identity": cid, "fps": 25, "frames": 0,
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stats": stats}
            if ok:
                cv2.imwrite(str(d / "ref_0.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                meta.update(status="ok", reason="", refs=[{"file": "ref_0.png", "frame": 0}])
            else:
                meta.update(status="skipped", reason=reason)
            R.write_meta(d, meta)
            key = "ok" if ok else reason
            counts[key] = counts.get(key, 0) + 1
            if (i + 1) % 500 == 0:
                print(f"{i + 1} photos: {counts}", flush=True)
    rows = R.build_manifest(out, seed=args.seed)
    n_ok = sum(r.get("status") == "ok" for r in rows)
    print(f"done: {counts}; manifest {len(rows)} rows, {n_ok} usable -> {out / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
