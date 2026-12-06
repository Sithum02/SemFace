"""Download every annotated HDTF clip for training (yt-dlp), resumable.

baselines/datasets/get_hdtf.py picks only 15 test + 10 spare clips, 12 s
each, for the codec baselines. Training needs all of HDTF (15.8 h), so this
script reuses its annotation parser (load_subset) and lists every annotated
interval of every video:

    python -m train.data.hdtf_download --hdtf-dir third_party/HDTF/HDTF_dataset --out ~/semface_data/hdtf/raw
        -> writes hdtf_all.json and download_all.sh (the commands), downloads nothing
    python -m train.data.hdtf_download --hdtf-dir ... --out ... --run --jobs 3
        -> runs yt-dlp itself, skips files already there, logs failures to failed.txt

File names are <subset>_<video>_<interval>.mp4 (WRA_AdamKinzinger0_0.mp4),
the same as get_hdtf.py's, so prepare.py derives the identity from them.
Each file is just the annotated interval: --download-sections with
--force-keyframes-at-cuts (exact cuts, so no frames from neighbouring shots,
which may show another person). Default height 720: the 512 head crop of an
HDTF face is about 500 px wide at 720p, so 1080p adds disk, not detail.
Needs yt-dlp and ffmpeg (+ffprobe) on PATH.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.datasets.get_hdtf import SUBSETS, _hms, load_subset  # noqa: E402


def all_clips(hdtf_dir: Path, subsets: list[str]) -> list[dict]:
    clips = []
    for sub in subsets:
        for c in load_subset(hdtf_dir, sub):
            if c["end"] <= c["start"]:
                continue
            c = dict(c)
            c["name"] = f"{sub}_{c['clip']}"
            clips.append(c)
    return sorted(clips, key=lambda c: c["name"])


def ytdlp_args(c: dict, out_dir: Path, max_height: int) -> list[str]:
    ref = c.get("ref_height")
    h = min(ref, max_height) if ref in (720, 1080) else max_height      # a few annotations say 0 or 700
    fmt = f"bv*[height<={h}]+ba/b[height<={h}]"
    return ["yt-dlp", "-f", fmt, "--merge-output-format", "mp4",
            "--download-sections", f"*{_hms(c['start'])}-{_hms(c['end'])}", "--force-keyframes-at-cuts",
            "--no-playlist", "--no-progress", "--retries", "3",
            "-o", str(out_dir / f"{c['name']}.%(ext)s"), c["url"]]


def run_one(c: dict, out_dir: Path, max_height: int) -> tuple[str, bool, str]:
    target = out_dir / f"{c['name']}.mp4"
    if target.is_file() and target.stat().st_size > 0:
        return c["name"], True, "exists"
    p = subprocess.run(ytdlp_args(c, out_dir, max_height), capture_output=True, text=True)
    ok = p.returncode == 0 and target.is_file()
    lines = (p.stderr or p.stdout or "").strip().splitlines()
    return c["name"], ok, "" if ok else (lines[-1] if lines else f"exit code {p.returncode}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdtf-dir", required=True, help="the HDTF_dataset folder of github.com/MRzzm/HDTF")
    ap.add_argument("--out", required=True, help="folder for the clips")
    ap.add_argument("--subsets", default=",".join(SUBSETS))
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--limit", type=int, default=0, help="only the first K clips (a trial)")
    ap.add_argument("--run", action="store_true", help="run yt-dlp now (otherwise only write the commands)")
    ap.add_argument("--jobs", type=int, default=3, help="parallel downloads (YouTube throttles many)")
    a = ap.parse_args(argv)

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    clips = all_clips(Path(a.hdtf_dir).expanduser(), a.subsets.split(","))
    if not clips:
        raise SystemExit(f"no annotations in {a.hdtf_dir} (expected RD_/WDA_/WRA_*.txt)")
    if a.limit:
        clips = clips[:a.limit]
    hours = sum(c["end"] - c["start"] for c in clips) / 3600
    ids = {c["identity"] for c in clips}
    (out / "hdtf_all.json").write_text(json.dumps(clips, indent=1), encoding="utf-8")
    lines = ["#!/usr/bin/env bash", "# Every annotated HDTF clip. Needs yt-dlp and ffmpeg on PATH. Skips existing files.",
             "set -u", f"cd {shlex.quote(str(out))}"]
    for c in clips:
        cmd = " ".join(shlex.quote(x) for x in ytdlp_args(c, Path("."), a.max_height))
        lines.append(f"[ -s {shlex.quote(c['name'] + '.mp4')} ] || {cmd} || echo FAILED {c['name']} >> failed.txt")
    (out / "download_all.sh").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(clips)} clips, {hours:.2f} h, {len(ids)} identities -> {out / 'download_all.sh'}")
    if not a.run:
        return 0

    if not shutil.which("yt-dlp") or not shutil.which("ffmpeg"):
        raise SystemExit("yt-dlp and ffmpeg must be on PATH (setup/server_training.md step 9)")
    failed = []
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, c, out, a.max_height) for c in clips]
        for i, f in enumerate(as_completed(futs), 1):
            name, ok, msg = f.result()
            print(f"[{i}/{len(clips)}] {name}: {'ok' if ok else 'FAILED ' + msg}", flush=True)
            if not ok:
                failed.append(f"{name}\t{msg}")
    (out / "failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""), encoding="utf-8")
    print(f"done: {len(clips) - len(failed)} ok, {len(failed)} failed (see {out / 'failed.txt'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
