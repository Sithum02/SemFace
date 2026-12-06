"""Clip records: identities, identity-level splits, meta.json, the manifest,
and loaders for training code.

Layout of a prepared dataset (paths in the manifest are relative to it, so
the folder can move between the server, the laptop and Kaggle):

    PREP/
      clips/<clip_id>/
        codes.npz          SemanticCode sequence at 25 fps (semface/code/sequence.py format)
                           + raw_pose, raw_blend, landmarks (T,478,3) f16, matrix (T,4,4),
                           crop_box (T,3) x0,y0,side in source px, neutral (52,), ...
        crop512.mp4        stable head crop, H.264 CRF 18 (crop256.mp4: same, 256 px)
        audio16k.wav       16 kHz mono, sample-aligned with frame 0
        ref_0.png ...      most neutral frontal frames, wider crop, for GAGAvatar_track
        refs_tracked.npz   (track_refs.py) GAGAvatar_track result per reference
        meta.json          written last: its presence means the clip is complete
      manifest.jsonl       one row per clip (meta + split), rebuilt from the meta.json files
      splits.json          identity -> split, with counts
      prepare.log

Splits are by identity, never by clip, so no person is in two splits. Each
identity's split comes from a seeded hash of its name: adding or losing
clips (dead YouTube links) never moves another identity to another split.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

META_NAME = "meta.json"
VERSION = 1
SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = (0.9, 0.05, 0.05)
DEFAULT_SEED = 2026

# HDTF file names as written by baselines/datasets/get_hdtf.py and hdtf_download.py:
# <subset>_<video>_<interval index>, e.g. WRA_AdamKinzinger0_0, RD_Radio11_1.
HDTF_RE = re.compile(r"^(RD|WDA|WRA)_(.+)_(\d+)$")


# ── identities ───────────────────────────────────────────────────────────────

def parse_hdtf(stem: str) -> Optional[dict]:
    """HDTF clip name -> subset, video, clip index and identity, or None.

    Identity rule (the same as get_hdtf.load_subset): WDA/WRA video names are
    person + optional digit (CarolynMaloney1, CarolynMaloney2 are one person),
    so the digits are dropped; RD names (Radio1, Radio2 ...) say nothing about
    the person, so each RD video is its own identity. Caveat: one radio host
    may appear in several RD videos; merge them with --identity-map if found."""
    m = HDTF_RE.match(stem)
    if not m:
        return None
    subset, video, idx = m.group(1), m.group(2), int(m.group(3))
    identity = video if subset == "RD" else re.sub(r"\d+$", "", video)
    return {"dataset": "hdtf", "subset": subset, "video": video, "clip_index": idx, "identity": identity}


def identity_for(rel_path: str, mode: str = "auto") -> dict:
    """Clip path relative to its source folder -> {"dataset", "identity", ...}.

    auto: HDTF names first; else the first folder of the relative path
          (VoxCeleb2 id00012/..., MEAD M003/...); else the file stem.
    hdtf / dir / stem force one rule."""
    parts = Path(rel_path).with_suffix("").parts
    stem = parts[-1]
    if mode in ("auto", "hdtf"):
        h = parse_hdtf(stem)
        if h is not None:
            return h
        if mode == "hdtf":
            raise ValueError(f"{rel_path!r} is not an HDTF clip name (<RD|WDA|WRA>_<video>_<n>)")
    if mode in ("auto", "dir") and len(parts) >= 2:
        return {"dataset": "generic", "identity": parts[0]}
    if mode == "dir":
        raise ValueError(f"{rel_path!r} has no folder to take the identity from")
    return {"dataset": "generic", "identity": stem}


def identity_key(dataset: str, identity: str) -> str:
    return f"{dataset}/{identity}"


# ── splits ───────────────────────────────────────────────────────────────────

def split_of(key: str, seed: int = DEFAULT_SEED, ratios: Iterable[float] = DEFAULT_RATIOS) -> str:
    """Deterministic split for one identity key (seeded hash, uniform in [0, 1))."""
    r = np.asarray(list(ratios), np.float64)
    r = r / r.sum()
    u = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") / 2.0 ** 64
    return SPLITS[min(int(np.searchsorted(np.cumsum(r), u, side="right")), len(SPLITS) - 1)]


def assign_splits(keys: Iterable[str], seed: int = DEFAULT_SEED, ratios: Iterable[float] = DEFAULT_RATIOS,
                  force_test: Iterable[str] = ()) -> dict[str, str]:
    """identity key -> split. Keys in force_test (full "dataset/identity" keys,
    or bare identities matching any dataset) always go to test: use it for the
    baseline evaluation clips so they are never trained on."""
    forced = set(force_test)
    ratios = list(ratios)
    out = {}
    for k in sorted(set(keys)):
        bare = k.split("/", 1)[-1]
        out[k] = "test" if (k in forced or bare in forced) else split_of(k, seed, ratios)
    return out


def read_force_test(path: str | Path) -> list[str]:
    """Identities to force into test: get_hdtf.py's selection.json (a list of
    clips with "identity"; becomes hdtf/<identity>), or a text file with one
    identity key per line."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("clips", [])
        return sorted({identity_key("hdtf", r["identity"]) for r in rows if "identity" in r})
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


# ── files: atomic writes, meta.json, completeness ────────────────────────────

def atomic_write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def clean_partial(clip_dir: str | Path) -> int:
    """Delete leftovers of an interrupted run (.tmp-* files). Returns the count."""
    n = 0
    for p in Path(clip_dir).glob(".tmp-*"):
        p.unlink(missing_ok=True)
        n += 1
    return n


def read_meta(clip_dir: str | Path) -> Optional[dict]:
    p = Path(clip_dir) / META_NAME
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_meta(clip_dir: str | Path, meta: dict) -> Path:
    return atomic_write_text(Path(clip_dir) / META_NAME, json.dumps(meta, indent=1, allow_nan=False))


def is_complete(clip_dir: str | Path, *, accept: Iterable[str] = ("ok", "skipped")) -> bool:
    """True if meta.json exists with an accepted status and, for "ok", every
    file it lists exists with the recorded size."""
    meta = read_meta(clip_dir)
    if not meta or meta.get("version") != VERSION or meta.get("status") not in set(accept):
        return False
    if meta["status"] != "ok":
        return True
    d = Path(clip_dir)
    for name, size in meta.get("bytes", {}).items():
        p = d / name
        if not p.is_file() or p.stat().st_size != size:
            return False
    return True


# ── manifest ─────────────────────────────────────────────────────────────────

def iter_metas(out_dir: str | Path) -> list[dict]:
    clips = Path(out_dir) / "clips"
    metas = []
    if clips.is_dir():
        for d in sorted(p for p in clips.iterdir() if p.is_dir()):
            m = read_meta(d)
            if m is not None:
                metas.append(m)
    return metas


def build_manifest(out_dir: str | Path, *, seed: int = DEFAULT_SEED, ratios: Iterable[float] = DEFAULT_RATIOS,
                   force_test: Iterable[str] = (), identity_map: Optional[dict] = None) -> list[dict]:
    """Rebuild manifest.jsonl and splits.json from every clips/*/meta.json.

    identity_map overrides identities by clip id or by old identity (to merge
    people found to be the same). Skipped and failed clips are listed too, with
    their reason, but get no split."""
    out_dir = Path(out_dir)
    ratios = list(ratios)
    identity_map = identity_map or {}
    rows = []
    for m in iter_metas(out_dir):
        row = dict(m)
        ident = identity_map.get(m["id"], identity_map.get(m.get("identity"), m.get("identity")))
        row["identity"] = ident
        row["identity_key"] = identity_key(m.get("dataset", "generic"), ident)
        rows.append(row)
    keys = [r["identity_key"] for r in rows if r.get("status") == "ok"]
    split = assign_splits(keys, seed, ratios, force_test)
    counts = {s: {"identities": 0, "clips": 0, "hours": 0.0} for s in SPLITS}
    for k, s in split.items():
        counts[s]["identities"] += 1
    for r in rows:
        r["split"] = split.get(r["identity_key"]) if r.get("status") == "ok" else None
        if r["split"]:
            counts[r["split"]]["clips"] += 1
            counts[r["split"]]["hours"] += r.get("frames", 0) / r.get("fps", 25) / 3600.0
    for c in counts.values():
        c["hours"] = round(c["hours"], 3)
    atomic_write_text(out_dir / "manifest.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    status = {s: sum(r.get("status") == s for r in rows) for s in ("ok", "skipped", "failed")}
    atomic_write_text(out_dir / "splits.json", json.dumps(
        {"seed": seed, "ratios": ratios, "forced_test": sorted(set(force_test)), "status": status,
         "counts": counts, "identities": split}, indent=1))
    return rows


def load_manifest(path: str | Path, *, status: Optional[str] = "ok", split: Optional[str] = None) -> list[dict]:
    """Manifest rows, filtered; adds "dir" = the clip folder as an absolute path."""
    path = Path(path)
    root = path.parent
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if status is not None and r.get("status") != status:
            continue
        if split is not None and r.get("split") != split:
            continue
        r["dir"] = str((root / r["clip_dir"]).resolve())
        rows.append(r)
    return rows


# ── GAGAvatar_track results (track_refs.py) ──────────────────────────────────

TRACKED_NAME = "refs_tracked.npz"
_SEP = "__"


def save_tracked_refs(path: str | Path, tracked: dict[str, dict[str, Any]], failed: Iterable[str] = ()) -> Path:
    """{ref name: tracked dict} -> one .npz (no pickle). Each tracked dict is
    what GAGAvatarRenderer.build_from_tracked() takes: 'image' (uint8 3x512x512,
    matted crop), 'shapecode' (300), 'transform_matrix' (3x4), plus expcode,
    posecode, eyecode, bbox."""
    path = Path(path)
    arrays: dict[str, np.ndarray] = {"refs": np.array(sorted(tracked), dtype=str),
                                     "failed": np.array(sorted(set(failed)), dtype=str)}
    for name, d in tracked.items():
        for k, v in d.items():
            arrays[f"{name}{_SEP}{k}"] = np.asarray(v)
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_tracked_refs(path: str | Path) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    """-> ({ref name: tracked dict}, [failed ref names]). Pass a tracked dict to
    GAGAvatarRenderer.build_from_tracked() to build that avatar without the tracker."""
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path, allow_pickle=False) as z:
        failed = [str(x) for x in z["failed"]]
        for name in (str(x) for x in z["refs"]):
            out[name] = {k.split(_SEP, 1)[1]: z[k] for k in z.files if k.startswith(name + _SEP)}
    return out, failed


__all__ = ["META_NAME", "VERSION", "SPLITS", "parse_hdtf", "identity_for", "identity_key", "split_of",
           "assign_splits", "read_force_test", "atomic_write_text", "clean_partial", "read_meta", "write_meta",
           "is_complete", "iter_metas", "build_manifest", "load_manifest", "TRACKED_NAME", "save_tracked_refs",
           "load_tracked_refs"]
