"""Paper figure F3: one frame per public HDTF test person, ground truth next to each codec at SemFace's
own rate and next to SemFace's renders. Uses what tools/paper_rd.py made (`semface` and the codec sweep).

    python tools/paper_grid.py                                    # default people, VVC + x265, tags v5 + teacher
    python tools/paper_grid.py --seqs WRA_RobPortman_0 RD_Radio11_0 --codecs vvc svtav1 --tags v5

For each person the frame is the scored frame (every 5th) where the ground truth's jawOpen is largest, so
the mouth, the hardest part at low rate, is in view. Each codec is shown at the point whose rate is closest
to SemFace's motion payload on that clip (256² encodes reach the lowest rates). The reference frame and the
rate (kbps) are printed under every tile. HDTF test people are public figures; no private face is used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paper_rd import OUT, clips, gt_frames  # noqa: E402

DEFAULT_SEQS = ["WRA_RobPortman_0", "WDA_BettyMcCollum_0", "RD_Radio11_0", "WDA_JoeManchin_0"]
NAMES = {"vvc": "VVC", "x265": "HEVC (x265)", "x264": "H.264", "svtav1": "AV1 (SVT)", "aom_rt": "AV1 (libaom rt)"}


def pick_frame(out: Path, seq: str, every: int) -> int:
    from semface.code.channels import ARKIT_INDEX
    gt = np.load(out / "gt_track" / f"{seq}_512_e{every}.npz")
    jaw = np.where(gt["face"], gt["blend"][:, ARKIT_INDEX["jawOpen"]], -1)
    return int(np.arange(0, 10**6, every)[int(np.argmax(jaw))])


def codec_frame(out: Path, seq: str, codec: str, target_kbps: float, size: int, frame: int):
    from baselines.common import find_ffmpeg, yuv420_to_rgb
    from baselines.metrics import decode_record
    encs = []
    for line in open(out / "codecs" / "run" / "encodes.jsonl", encoding="utf-8"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("seq") == seq and e.get("codec") == codec and e.get("size") == size and e.get("status", "ok") == "ok" \
                and e.get("bitstream"):
            encs.append(e)
    if not encs:
        return None, None
    e = min(encs, key=lambda e: abs(np.log(max(e["kbps"], 1e-3) / target_kbps)))
    clip = next(c for c in clips(out, size) if c["seq"] == seq)
    rgb = yuv420_to_rgb(decode_record(find_ffmpeg(os.environ.get("FFMPEG")), out / "codecs" / "run", e, clip))
    return rgb[frame], e["kbps"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_SEQS)
    ap.add_argument("--codecs", nargs="+", default=["vvc", "x265"])
    ap.add_argument("--codec-size", type=int, default=256)
    ap.add_argument("--tags", nargs="+", default=["v5", "teacher"])
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--fig", default="D:/FYP/paper/figures/F3_grid")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.out)
    seqs = [s for s in args.seqs if (out / "semface" / args.tags[0] / f"{s}.json").is_file()
            and (out / "gt_track" / f"{s}_512_e{args.every}.npz").is_file()]
    if not seqs:
        sys.exit("no person has both a SemFace render and a scored ground truth yet")
    cols = ["Ground truth"] + [NAMES.get(c, c) for c in args.codecs] + \
           [{"v5": "SemFace (student)", "teacher": "SemFace (teacher refiner)"}.get(t, f"SemFace ({t})") for t in args.tags]
    fig, axes = plt.subplots(len(seqs), len(cols), figsize=(1.55 * len(cols), 1.75 * len(seqs)), squeeze=False)
    for r, seq in enumerate(seqs):
        f = pick_frame(out, seq, args.every)
        gt = gt_frames(next(c for c in clips(out, 512) if c["seq"] == seq))[f]
        meta = json.loads((out / "semface" / args.tags[0] / f"{seq}.json").read_text())
        target = meta["rate"]["kbps_payload"]
        tiles = [(gt, f"frame {f}")]
        for c in args.codecs:
            img, kbps = codec_frame(out, seq, c, target, args.codec_size, f)
            tiles.append((img, f"{kbps:.1f} kbps" if kbps is not None else "not encoded yet"))
        for t in args.tags:
            p = out / "semface" / t / f"{seq}.npy"
            if p.is_file():
                m = json.loads((out / "semface" / t / f"{seq}.json").read_text())["rate"]
                tiles.append((np.load(p, mmap_mode="r")[f], f"{m['kbps_payload']:.1f} kbps"))
            else:
                tiles.append((None, "not rendered yet"))
        for c, (img, label) in enumerate(tiles):
            ax = axes[r][c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if img is not None:
                ax.imshow(np.asarray(img)[..., :3], interpolation="lanczos")
            ax.set_xlabel(label, fontsize=6.5, color="#191919", labelpad=2)
            if r == 0:
                ax.set_title(cols[c], fontsize=7, color="#191919")
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.fig}.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print("wrote", args.fig, "for", ", ".join(seqs))


if __name__ == "__main__":
    main()
