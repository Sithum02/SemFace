"""A video that shows the result: the original | a pixel codec at SemFace's own rate | SemFace, for several people.

Uses what tools/paper_rd.py made (the `semface` renders and the codec sweep). HDTF test people only: public figures.

    python tools/compare_video.py --tag main --out outputs/demo/compare_hdtf.mp4
    python tools/compare_video.py --codecs vvc x265 --seconds 6 --seqs RD_Radio11_0 WRA_RobPortman_0
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paper_grid import NAMES  # noqa: E402
from tools.paper_rd import OUT, clips, gt_frames  # noqa: E402

SEQS = ["RD_Radio11_0", "WRA_RobPortman_0", "WDA_BettyMcCollum_0", "WDA_JoeManchin_0"]
BAR, GAP, TILE = 64, 8, 512


def nearest(out: Path, seq: str, codec: str, kbps: float) -> dict | None:
    """The encode of this clip whose rate is closest to `kbps`, over both sizes."""
    best = None
    for line in open(out / "codecs" / "run" / "encodes.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e["seq"] == seq and e["codec"] == codec and e.get("status", "ok") == "ok" and e.get("bitstream"):
            d = abs(np.log(max(e["kbps"], 1e-3) / kbps))
            if best is None or d < best[0]:
                best = (d, e)
    return best and best[1]


def decode(out: Path, e: dict) -> np.ndarray:
    import cv2
    from baselines.common import find_ffmpeg, yuv420_to_rgb
    from baselines.metrics import decode_record
    clip = next(c for c in clips(out, e["size"]) if c["seq"] == e["seq"])
    rgb = yuv420_to_rgb(decode_record(find_ffmpeg(os.environ.get("FFMPEG")), out / "codecs" / "run", e, clip))
    if e["size"] != TILE:
        rgb = np.stack([cv2.resize(f, (TILE, TILE), interpolation=cv2.INTER_CUBIC) for f in rgb])
    return rgb


def bar(text: str, sub: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (TILE, BAR), (18, 18, 20))
    d = ImageDraw.Draw(img)
    big, small = (ImageFont.truetype("arial.ttf", s) for s in (26, 19))
    d.text((TILE / 2, 20), text, font=big, fill=(245, 245, 245), anchor="mm")
    d.text((TILE / 2, 47), sub, font=small, fill=(170, 170, 175), anchor="mm")
    return np.asarray(img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--codecs", nargs="+", default=["vvc"])
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "demo" / "compare_hdtf.mp4")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--size", type=int, default=0, help="scale the video to this width")
    args = ap.parse_args()
    by_seq = {c["seq"]: c for c in clips(OUT)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = 2 + len(args.codecs)
    w, h = cols * TILE + (cols - 1) * GAP, TILE + BAR
    scale = ["-vf", f"scale={args.size}:-2:flags=lanczos"] if args.size else []
    from baselines.common import find_ffmpeg
    ff = subprocess.Popen([find_ffmpeg(os.environ.get("FFMPEG")), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w}x{h}", "-r", "25", "-i", "-", *scale, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", str(args.crf), "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    for seq in args.seqs:
        meta = json.loads((OUT / "semface" / args.tag / f"{seq}.json").read_text())
        kbps = meta["rate"]["kbps_payload"]
        tiles = [(gt_frames(by_seq[seq]), bar("Original", "camera"))]
        for codec in args.codecs:
            e = nearest(OUT, seq, codec, kbps)
            tiles.append((decode(OUT, e), bar(NAMES.get(codec, codec), f"{e['kbps']:.1f} kbps")))
        tiles.append((np.load(OUT / "semface" / args.tag / f"{seq}.npy", mmap_mode="r"),
                      bar("SemFace", f"{kbps:.1f} kbps + one photo")))
        n = int(args.seconds * 25)
        for i in range(min(n, *(len(t) for t, _ in tiles))):
            frame = np.full((h, w, 3), 18, np.uint8)
            for c, (t, b) in enumerate(tiles):
                x = c * (TILE + GAP)
                frame[:BAR, x:x + TILE] = b
                frame[BAR:, x:x + TILE] = t[i][..., :3]
            ff.stdin.write(frame.tobytes())
        print(seq, [f"{k:.1f}" for k in (kbps,)], flush=True)
    ff.stdin.close()
    sys.exit(ff.wait())


if __name__ == "__main__":
    main()
