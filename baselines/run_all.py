"""One command, end to end: prepare clips -> encode -> metrics -> BD-rate -> plots.

  # full protocol (server): HDTF test clips, 256 and 512, 5 codecs, all metrics + FVD
  python -m baselines.run_all --inputs data/hdtf/clips --boxes-json data/hdtf/boxes.json \
      --out outputs/baselines/hdtf_v1 --jobs 32 --fvd

  # quick smoke test (laptop): 50 frames, 256 only, x264 + VVC, 2 points each
  python -m baselines.run_all --inputs some_video.mp4 --out outputs/baselines/smoke --quick

Re-running is safe: finished encodes and metrics are reused (use --force to redo).
Outputs: <out>/clips/manifest.json, <out>/run/{encodes.jsonl, metrics.csv, fvd.csv,
bdrate_summary.csv, bdrate.md, plots/*.png}.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines import bdrate, encode, metrics, plot_rd, prepare_clips
from baselines.common import DEFAULT_OUT, log


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", help="videos/folders/globs; omit to reuse <out>/clips/manifest.json")
    ap.add_argument("--boxes-json")
    ap.add_argument("--box", help="crop window x,y,w,h for all inputs")
    ap.add_argument("--out", default=str(DEFAULT_OUT / "default"))
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--codecs", nargs="+", default=encode.DEFAULT_CODECS)
    ap.add_argument("--qps", nargs="*", help="sweep overrides, e.g. vvc=37,42,47,52")
    ap.add_argument("--anchor", default="vvc")
    ap.add_argument("--metrics", nargs="+", default=metrics.DEFAULT_GROUPS)
    ap.add_argument("--fvd", action="store_true")
    ap.add_argument("--fvd-model", default="i3d", choices=["i3d", "videomae"])
    ap.add_argument("--ref", default="yuv420", choices=["yuv420", "rgb444"])
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--quick", action="store_true", help="smoke test: 50 frames, 256 only, x264+vvc, 2 points")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    if a.quick:
        a.frames, a.sizes = min(a.frames, 50), [256]
        os.environ.setdefault("VVENC_PRESET", "medium")     # the default 'slower' is too slow for a smoke test
        if a.codecs == encode.DEFAULT_CODECS:
            a.codecs = ["x264", "vvc"]
    out = Path(a.out).resolve()
    clips_dir, run_dir = out / "clips", out / "run"
    ff = ["--ffmpeg", a.ffmpeg] if a.ffmpeg else []

    if a.inputs:
        log("== 1/5 prepare clips")
        args = ["--inputs", *a.inputs, "--out", str(clips_dir), "--sizes", *map(str, a.sizes),
                "--frames", str(a.frames), *ff]
        if a.boxes_json:
            args += ["--boxes-json", a.boxes_json]
        if a.box:
            args += ["--box", a.box]
        prepare_clips.main(args)
    elif not (clips_dir / "manifest.json").is_file():
        raise SystemExit(f"no --inputs and no {clips_dir / 'manifest.json'}")

    log("== 2/5 encode")
    args = ["--manifest", str(clips_dir / "manifest.json"), "--run", str(run_dir), "--codecs", *a.codecs,
            "--sizes", *map(str, a.sizes), "--frames", str(a.frames), *ff]
    if a.qps:
        args += ["--qps", *a.qps]
    if a.quick:
        args += ["--max-points", "2"]
    if a.jobs:
        args += ["--jobs", str(a.jobs)]
    if a.force:
        args += ["--force"]
    encode.main(args)

    log("== 3/5 metrics")
    args = ["--run", str(run_dir), "--metrics", *a.metrics, "--ref", a.ref, "--device", a.device, *ff]
    if a.fvd:
        args += ["--fvd", "--fvd-model", a.fvd_model]
    if a.force:
        args += ["--force"]
    metrics.main(args)

    log("== 4/5 BD-rate")
    keys = [k for g in a.metrics if g in metrics.GROUPS for k in metrics.GROUPS[g]]
    bd_metrics = [m for m in ["dists", "lpips_alex", "psnr_y", "psnr_rgb", "ssim_y", "csim"] if m in keys]
    args = ["--csv", str(run_dir / "metrics.csv"), "--anchor", a.anchor, "--metrics", *bd_metrics,
            "--out", str(run_dir / "bdrate")]
    if (run_dir / "fvd.csv").is_file():
        args += ["--fvd-csv", str(run_dir / "fvd.csv")]
    if a.anchor in a.codecs and len(a.codecs) > 1:
        bdrate.main(args)
    else:
        log(f"BD-rate skipped: anchor '{a.anchor}' not among the codecs")

    log("== 5/5 plots")
    args = ["--csv", str(run_dir / "metrics.csv"), "--out", str(run_dir / "plots"), "--metrics", *bd_metrics]
    if (run_dir / "fvd.csv").is_file():
        args += ["--fvd-csv", str(run_dir / "fvd.csv")]
    plot_rd.main(args)
    log(f"all done -> {run_dir}")


if __name__ == "__main__":
    main()
