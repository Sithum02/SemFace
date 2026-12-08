"""Use an HDTF download made by someone else (clips named the way HDTF's
annotations name them, <video>_<n>.mp4) as prepare.py's source, without
copying or changing it: one symlink per clip, renamed to
<RD|WDA|WRA>_<video>_<n>.mp4, the subset taken from HDTF's own annotation
lists. The subset matters: it sets the identity rule (records.parse_hdtf).

    python -m train.data.link_hdtf --src /mnt/pasindu_drive/hdtf_raw \
        --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/raw

Then run prepare.py with --src ~/semface_data/hdtf/raw as usual. Cleaning up
later (server_training.md step 12) deletes the links, never the source files.
Re-running is safe: existing links are kept.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.datasets.get_hdtf import SUBSETS, _read, _stem, load_subset  # noqa: E402

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov"}


def subset_of_clips(hdtf_dir: Path) -> dict[str, str]:
    """HDTF clip name (<video>_<n>) -> its subset, from the annotation files.
    Clips without a crop box (load_subset drops them; 14 of them in the 7 Dec
    download) still get their subset from the interval list: prepare.py finds
    the face itself."""
    out: dict[str, str] = {}
    for sub in SUBSETS:
        for c in load_subset(hdtf_dir, sub):
            out[c["clip"]] = sub
        for r in _read(hdtf_dir / f"{sub}_annotion_time.txt"):
            vid = _stem(r[0])
            for idx in range(len(r) - 1):                 # same numbering as load_subset
                out.setdefault(f"{vid}_{idx}", sub)
    return out


def link_clips(src: Path, out: Path, subsets: dict[str, str], echo=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stats = {"linked": 0, "existing": 0, "unknown": []}
    for f in sorted(src.iterdir()):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXTS:
            continue
        sub = subsets.get(f.stem)
        if sub is None:
            stats["unknown"].append(f.name)
            continue
        dest = out / f"{sub}_{f.stem}{f.suffix.lower()}"
        if dest.exists() or dest.is_symlink():
            stats["existing"] += 1
            continue
        os.symlink(f.resolve(), dest)
        stats["linked"] += 1
    echo(f"{stats['linked']} linked, {stats['existing']} already there -> {out}")
    if stats["unknown"]:
        echo(f"{len(stats['unknown'])} files are not HDTF clip names, skipped: "
             + ", ".join(stats["unknown"][:10]) + (" ..." if len(stats["unknown"]) > 10 else ""))
    return stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the existing download (read only)")
    ap.add_argument("--hdtf-dir", required=True, help="HDTF_dataset folder of the HDTF repo (the annotation lists)")
    ap.add_argument("--out", required=True, help="folder for the renamed links (prepare.py --src)")
    args = ap.parse_args(argv)
    subsets = subset_of_clips(Path(args.hdtf_dir))
    if not subsets:
        raise SystemExit(f"no HDTF annotations found in {args.hdtf_dir}")
    link_clips(Path(args.src).expanduser(), Path(args.out).expanduser(), subsets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
