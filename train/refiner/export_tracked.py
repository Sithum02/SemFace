"""Tracked references for the refiner, as one small .pt per avatar: the
folder that `train.refiner.train --refs-from-tracked DIR` (and Kaggle) reads.
No tracker, renderer or GPU is needed here.

Two sources:

  hdtf    the GAGAvatar_track results of train.data.track_refs
          (clips/<id>/refs_tracked.npz), chosen by identity split, so no
          person is in two folders:

    python -m train.refiner.export_tracked hdtf --manifest PREP/manifest.jsonl --split train \
        --per-identity 2 --out ~/semface_data/refiner_tracked/train
    python -m train.refiner.export_tracked hdtf --manifest PREP/manifest.jsonl --split val \
        --per-identity 1 --out ~/semface_data/refiner_tracked/val

  public  the laptop's tracking cache (outputs/refiner/tracked), only faces
          from public example sets (LivePortrait, FOMM, extra_refs), renamed
          so no local path leaves the laptop. The user's own clip and anything
          of unknown origin are skipped. The refiner's four evaluation
          hold-outs (README, v2) go to their own folder, never to --out:

    python -m train.refiner.export_tracked public --out outputs/refiner/tracked_public \
        --holdout-out outputs/refiner/tracked_public_holdout

Each file holds what GAGAvatarRenderer.build_from_tracked() needs: 'image'
(uint8 3x512x512), 'shapecode', 'transform_matrix', and 'spec' (a neutral
name).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data import records as R  # noqa: E402

KEEP = ("image", "shapecode", "transform_matrix")

# public example sets: spec pattern -> neutral prefix (the captured tail keeps the
# set's own sub-folders, e.g. driving/d3.mp4#0)
PUBLIC_SOURCES = (
    (re.compile(r"LivePortrait[^/]*/assets/examples/(.+)$"), "liveportrait/"),
    (re.compile(r"FOMM/img/(.+)$"), "fomm/"),
    (re.compile(r"outputs/refiner/extra_refs/(.+)$"), "extra_refs/"),
)
PRIVATE_MARKERS = ("06.12.2026", "WIN_")
# the refiner's evaluation hold-outs since v2 (train/refiner/README.md)
HOLDOUTS = ("liveportrait/source/s5.jpg", "liveportrait/driving/d30.jpg",
            "liveportrait/driving/d19.mp4#136", "liveportrait/source/s20.mp4#135")


def compact(tracked: dict, spec: str, **extra) -> dict:
    """The fields build_from_tracked() needs; the image as uint8 0..255."""
    out = {k: np.asarray(tracked[k]) for k in KEEP}
    img = out["image"]
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        img = np.clip(img * (255.0 if img.max() <= 1.5 else 1.0), 0, 255).round().astype(np.uint8)
    if img.shape != (3, 512, 512):
        raise ValueError(f"{spec}: image shape {img.shape}, expected (3, 512, 512)")
    out["image"] = img
    out["shapecode"] = out["shapecode"].astype(np.float32)
    out["transform_matrix"] = out["transform_matrix"].astype(np.float32)
    out["spec"] = spec
    out.update(extra)
    return out


def _save(obj: dict, path: Path) -> None:
    import torch
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def public_name(spec: str) -> Optional[str]:
    """A local reference path -> its neutral public name, or None if it is
    not from a known public set (or looks like the user's own recording)."""
    s = spec.replace("\\", "/")
    if any(m in s for m in PRIVATE_MARKERS):
        return None
    for pat, prefix in PUBLIC_SOURCES:
        m = pat.search(s)
        if m:
            return prefix + m.group(1)
    return None


def export_public(src: Path, out: Path, holdout_out: Optional[Path] = None,
                  holdouts: Iterable[str] = HOLDOUTS, echo=print) -> dict:
    import torch
    holdouts = set(holdouts)
    out.mkdir(parents=True, exist_ok=True)
    if holdout_out is not None:
        holdout_out.mkdir(parents=True, exist_ok=True)
    stats = {"train": [], "holdout": [], "skipped": 0}
    for f in sorted(src.glob("*.pt")):
        tracked = torch.load(f, map_location="cpu", weights_only=False)
        name = public_name(str(tracked.get("spec", "")))
        if name is None:
            stats["skipped"] += 1                     # never print the spec: it may be a private path
            continue
        if name in holdouts:
            stats["holdout"].append(name)
            if holdout_out is not None:
                _save(compact(tracked, name), holdout_out / f.name)
            continue
        _save(compact(tracked, name), out / f.name)  # the file name is a content hash, no path
        stats["train"].append(name)
    echo(f"public: {len(stats['train'])} training avatars -> {out}")
    echo(f"        {len(stats['holdout'])} hold-outs" + (f" -> {holdout_out}" if holdout_out else " (not written)"))
    echo(f"        {stats['skipped']} skipped (the user's own clip, or not from a known public set)")
    return stats


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def export_hdtf(manifest: Path, split: str, out: Path, per_identity: int = 1,
                max_identities: int = 0, seed: int = 0, echo=print) -> dict:
    """Up to per_identity references per person of that split, spread over
    the person's clips (the first reference of each clip, then the second, ...)."""
    rows = R.load_manifest(manifest, split=split)
    by_id: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["identity_key"]].append(r)
    keys = sorted(by_id)
    if max_identities and len(keys) > max_identities:
        idx = np.random.default_rng(seed).choice(len(keys), max_identities, replace=False)
        keys = [keys[i] for i in sorted(idx)]
    out.mkdir(parents=True, exist_ok=True)
    stats = {"identities": 0, "avatars": 0, "untracked_clips": 0, "no_refs": []}
    for key in keys:
        per_clip = []
        for r in sorted(by_id[key], key=lambda r: r["id"]):
            path = Path(r["dir"]) / R.TRACKED_NAME
            if not path.is_file():
                stats["untracked_clips"] += 1
                continue
            tracked, _failed = R.load_tracked_refs(path)
            per_clip.append([(r["id"], name, tracked[name], r.get("dataset") or "hdtf") for name in sorted(tracked)])
        chosen = []
        depth = 0
        while len(chosen) < per_identity and any(depth < len(c) for c in per_clip):
            for c in per_clip:
                if depth < len(c) and len(chosen) < per_identity:
                    chosen.append(c[depth])
            depth += 1
        if not chosen:
            stats["no_refs"].append(key)
            continue
        stats["identities"] += 1
        for clip_id, name, tracked, dataset in chosen:
            spec = f"{dataset}/{clip_id}/{name}"                       # hdtf/..., ffhq/... (train/data/ffhq_refs.py)
            _save(compact(tracked, spec, identity=key), out / f"{_safe(clip_id)}__{_safe(name)}.pt")
            stats["avatars"] += 1
    echo(f"hdtf {split}: {stats['avatars']} avatars of {stats['identities']} identities -> {out}")
    if stats["untracked_clips"]:
        echo(f"        {stats['untracked_clips']} clips have no {R.TRACKED_NAME} yet (run train.data.track_refs)")
    if stats["no_refs"]:
        echo(f"        {len(stats['no_refs'])} identities had no tracked reference")
    return stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)
    h = sub.add_parser("hdtf", help="from train.data.track_refs results")
    h.add_argument("--manifest", required=True, help="PREP/manifest.jsonl")
    h.add_argument("--split", choices=R.SPLITS, default="train")
    h.add_argument("--per-identity", type=int, default=1, help="references per person (from different clips first)")
    h.add_argument("--max-identities", type=int, default=0, help="seeded random subset of people (0 = all)")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--out", required=True)
    p = sub.add_parser("public", help="from the laptop's refiner tracking cache, public faces only")
    p.add_argument("--src", default=str(ROOT / "outputs" / "refiner" / "tracked"))
    p.add_argument("--out", required=True)
    p.add_argument("--holdout-out", default=None, help="write the evaluation hold-outs here (never to --out)")
    args = ap.parse_args(argv)
    if args.source == "hdtf":
        export_hdtf(Path(args.manifest), args.split, Path(args.out).expanduser(), args.per_identity,
                    args.max_identities, args.seed)
    else:
        export_public(Path(args.src), Path(args.out),
                      Path(args.holdout_out) if args.holdout_out else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
