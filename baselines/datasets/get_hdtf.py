"""Pick HDTF test clips and write the yt-dlp commands to fetch them (it does NOT download).

Input: the annotation files from the official repo (github.com/MRzzm/HDTF, folder
HDTF_dataset/): {RD,WDA,WRA}_video_url.txt, _annotion_time.txt, _crop_wh.txt,
_resolution.txt. Formats (from the HDTF README):
  video_url       "<video> <youtube url>"
  annotion_time   "<video>.mp4 mm:ss-mm:ss [mm:ss-mm:ss ...]"   (one interval per clip)
  crop_wh         "<video>_<clip>.mp4 <x> <w> <y> <h>"          (window at the resolution below)
  resolution      "<video>.mp4 <height>"                        (720 or 1080)

Selection (deterministic, seed 2026): one clip per identity (video name without the
trailing digits), first annotated interval at least --offset + --seconds long,
spread evenly over the three HDTF subsets (RD, WDA, WRA),
plus --spares extra clips in case some YouTube videos are gone.

Outputs in --out:
  selection.json   chosen clips (url, section, crop box, resolution)
  boxes.json       crop windows for baselines/prepare_clips.py --boxes-json
  download.sh / download.ps1   yt-dlp commands (the user runs them)

  python baselines/datasets/get_hdtf.py --hdtf-dir third_party/HDTF/HDTF_dataset --out data/hdtf
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SUBSETS = ["RD", "WDA", "WRA"]


def _mmss(t: str) -> int:
    parts = [int(p) for p in t.strip().split(":")]
    s = 0
    for p in parts:
        s = s * 60 + p
    return s


def _hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _stem(name: str) -> str:
    return name[:-4] if name.endswith(".mp4") else name


def _read(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [ln.split() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]


def load_subset(d: Path, sub: str) -> list[dict]:
    """All annotated clips of one subset with url, interval, crop box and resolution."""
    urls = {_stem(r[0]): r[1] for r in _read(d / f"{sub}_video_url.txt") if len(r) >= 2}
    res = {_stem(r[0]): int(r[1]) for r in _read(d / f"{sub}_resolution.txt") if len(r) >= 2}
    crops = {_stem(r[0]): [int(float(v)) for v in r[1:5]] for r in _read(d / f"{sub}_crop_wh.txt") if len(r) >= 5}
    clips = []
    for r in _read(d / f"{sub}_annotion_time.txt"):
        vid = _stem(r[0])
        for idx, span in enumerate(r[1:]):
            if "-" not in span:
                continue
            a, b = span.split("-", 1)
            name = f"{vid}_{idx}"
            if vid not in urls or name not in crops:
                continue
            x, w, y, h = crops[name]                      # README order: min_width width min_height height
            clips.append({"subset": sub, "video": vid, "clip": name, "url": urls[vid],
                          "start": _mmss(a), "end": _mmss(b), "ref_height": res.get(vid, 720),
                          "box": [x, y, w, h],
                          # WDA/WRA names are person + index (AdamKinzinger0, ...1); RD names are not
                          "identity": vid if sub == "RD" else re.sub(r"\d+$", "", vid)})
    return clips


def select(clips: list[dict], n: int, spares: int, need: float, seed: int) -> list[dict]:
    """One clip per identity, round-robin over subsets, seeded shuffle."""
    rng = random.Random(seed)
    pools = {s: [] for s in SUBSETS}
    seen: set[str] = set()
    # only clips long enough and with a standard annotated resolution (a few lines say 0 or 700)
    by_sub = {s: [c for c in clips if c["subset"] == s and c["end"] - c["start"] >= need
                  and c["ref_height"] in (720, 1080)] for s in SUBSETS}
    for s in SUBSETS:
        cand = sorted(by_sub[s], key=lambda c: c["clip"])
        rng.shuffle(cand)
        for c in cand:
            if c["identity"] not in seen and c["clip"].endswith("_0"):
                pools[s].append(c)
                seen.add(c["identity"])
    picked: list[dict] = []
    while len(picked) < n + spares and any(pools.values()):
        for s in SUBSETS:
            if pools[s] and len(picked) < n + spares:
                picked.append(pools[s].pop(0))
    for i, c in enumerate(picked):
        c["role"] = "test" if i < n else "spare"
    return picked


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdtf-dir", required=True, help="folder with the HDTF_dataset/*.txt annotation files")
    ap.add_argument("--out", default="data/hdtf")
    ap.add_argument("--n", type=int, default=15, help="test clips")
    ap.add_argument("--spares", type=int, default=10, help="extra clips in case some videos are unavailable")
    ap.add_argument("--seconds", type=float, default=12.0, help="seconds to fetch per clip (250 frames = 10 s)")
    ap.add_argument("--offset", type=float, default=2.0, help="skip this many seconds after the clip start")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)

    d = Path(a.hdtf_dir)
    clips = [c for s in SUBSETS for c in load_subset(d, s)]
    if not clips:
        raise SystemExit(f"no annotations found in {d} (expected RD_/WDA_/WRA_*.txt)")
    sel = select(clips, a.n, a.spares, a.offset + a.seconds, a.seed)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    boxes, sh, ps = {}, ["#!/usr/bin/env bash", "# HDTF test clips - run from the repo root. Needs yt-dlp and ffmpeg on PATH.",
                         "set -u", f"mkdir -p {out.as_posix()}/raw"], \
        ["# HDTF test clips - run from the repo root in PowerShell. Needs yt-dlp and ffmpeg on PATH.",
         f"New-Item -ItemType Directory -Force {out.as_posix()}/raw | Out-Null"]
    for c in sel:
        seq = f"{c['subset']}_{c['clip']}"
        c["seq"] = seq
        t0 = c["start"] + a.offset
        c["section"] = [t0, t0 + a.seconds]
        boxes[seq] = {"box": c["box"], "ref_height": c["ref_height"], "start_s": 0.0, "role": c["role"]}
        fmt = f"bv*[height<={c['ref_height']}]+ba/b[height<={c['ref_height']}]"
        sect = f"*{_hms(t0)}-{_hms(t0 + a.seconds)}"
        dest = f"{out.as_posix()}/raw/{seq}.%(ext)s"
        common = (f'-f "{fmt}" --merge-output-format mp4 --download-sections "{sect}" '
                  f'--force-keyframes-at-cuts -o "{dest}" "{c["url"]}"')
        tag = "" if c["role"] == "test" else "  # spare"
        sh.append(f"yt-dlp {common} || echo 'FAILED {seq}'{tag}")
        ps.append(f"yt-dlp {common}; if (-not $?) {{ Write-Host 'FAILED {seq}' }}{tag}")
    (out / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    (out / "boxes.json").write_text(json.dumps(boxes, indent=2), encoding="utf-8")
    (out / "download.sh").write_text("\n".join(sh) + "\n", encoding="utf-8", newline="\n")
    (out / "download.ps1").write_text("\n".join(ps) + "\n", encoding="utf-8")
    n_test = sum(c["role"] == "test" for c in sel)
    counts = ", ".join(f"{s}: {sum(c['subset'] == s for c in sel)}" for s in SUBSETS)
    print(f"{len(clips)} annotated clips; picked {n_test} test + {len(sel) - n_test} spare ({counts})")
    print(f"wrote {out / 'selection.json'}, {out / 'boxes.json'}, {out / 'download.sh'}, {out / 'download.ps1'}")


if __name__ == "__main__":
    main()
