"""Rate-distortion curves: kbps (log x) vs each metric, one PNG per size x metric,
plus one overview grid per size. Curves are averaged over clips per rate point
(mean kbps, mean metric at each QP/CRF); `--per-clip` draws one figure per clip.

Extra results (e.g. SemFace) can be overlaid with --extra-csv; they need the
columns clip, size, codec, kbps, the metric columns, and q (or point) to say
which rows belong to the same rate point.

  python -m baselines.plot_rd --csv outputs/baselines/run1/metrics.csv --out outputs/baselines/run1/plots
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.bdrate import lower_is_better
from baselines.common import log, read_csv

# Fixed categorical palette (validated 8-slot order) and a fixed codec -> slot map,
# so a codec keeps its colour in every figure. Markers give a second, non-colour cue.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
CANONICAL = ["vvc", "svtav1", "aom_rt", "x265", "x264", "semface", "vvc_qpa", "aom_good"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DEFAULT_METRICS = ["dists", "lpips_alex", "psnr_y", "psnr_rgb", "ssim_y", "csim"]
NICE = {"dists": "DISTS", "lpips_alex": "LPIPS (alex)", "psnr_y": "PSNR-Y (dB)", "psnr_rgb": "PSNR-RGB (dB)",
        "psnr_yuv": "PSNR-YUV 6:1:1 (dB)", "ssim_y": "SSIM-Y", "ssim_rgb": "SSIM-RGB", "csim": "ArcFace CSIM",
        "fvd_i3d": "FVD (I3D)", "fvd_videomae": "FVD (VideoMAE)"}


def style_map(codecs: list[str]) -> dict[str, tuple[str, str]]:
    order = [c for c in CANONICAL if c in codecs] + sorted(c for c in codecs if c not in CANONICAL)
    slots: dict[str, int] = {}
    free = iter(i for i in range(len(PALETTE)) if i >= len(CANONICAL) or CANONICAL[i] not in codecs)
    for c in order:
        if c in CANONICAL and CANONICAL.index(c) < len(PALETTE):
            slots[c] = CANONICAL.index(c)
        else:
            slots[c] = next(free, len(slots) % len(PALETTE))
    return {c: (PALETTE[i], MARKERS[i]) for c, i in slots.items()}


def mean_curves(rows: list[dict], metric: str) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """codec -> (kbps, metric) averaged over clips per rate point, sorted by kbps."""
    by: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    labels: dict[str, str] = {}
    clips_per_codec: dict[str, set] = defaultdict(set)
    for r in rows:
        v = r.get(metric)
        if v is None or (isinstance(v, float) and not math.isfinite(v)) or r.get("kbps") is None:
            continue
        pt = r.get("q", r.get("point", id(r)))
        by[r["codec"]][pt].append((float(r["kbps"]), float(v), r.get("clip")))
        labels[r["codec"]] = str(r.get("codec_label") or r["codec"])
        clips_per_codec[r["codec"]].add(r.get("clip"))
    out = {}
    for codec, pts in by.items():
        n_clips = len(clips_per_codec[codec])
        xs, ys = [], []
        for vals in pts.values():
            if len({c for _, _, c in vals}) < n_clips:      # average only over complete points
                continue
            xs.append(np.mean([k for k, _, _ in vals]))
            ys.append(np.mean([m for _, m, _ in vals]))
        if xs:
            o = np.argsort(xs)
            out[codec] = (np.array(xs)[o], np.array(ys)[o], labels[codec])
    return out


def _axes_style(ax, metric: str) -> None:
    ax.set_xscale("log")
    ax.grid(True, which="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("bitrate (kbps, log scale)", color=TEXT, fontsize=10)
    better = "lower is better" if lower_is_better(metric) else "higher is better"
    ax.set_ylabel(f"{NICE.get(metric, metric)}  ({better})", color=TEXT, fontsize=10)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _order(codec: str) -> tuple:
    return (CANONICAL.index(codec) if codec in CANONICAL else len(CANONICAL), codec)


def draw(ax, curves: dict, styles: dict) -> None:
    for codec in sorted(curves, key=_order):                  # legend in a fixed order
        x, y, label = curves[codec]
        color, marker = styles[codec]
        ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=7,
                markeredgecolor="white", markeredgewidth=1.2, label=label)


def plot_set(rows: list[dict], metrics: list[str], out_dir: Path, tag: str, title: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = style_map(sorted({r["codec"] for r in rows}))
    written = []
    present = [m for m in metrics if any(r.get(m) is not None for r in rows)]
    for m in present:
        curves = mean_curves(rows, m)
        if not curves:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
        draw(ax, curves, styles)
        _axes_style(ax, m)
        ax.set_title(f"{title}: {NICE.get(m, m)}", color=TEXT, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
        fig.tight_layout()
        p = out_dir / f"rd_{tag}_{m}.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    if len(present) > 1:                          # overview grid (small multiples)
        n = len(present)
        cols = 3 if n > 4 else 2
        rws = math.ceil(n / cols)
        fig, axes = plt.subplots(rws, cols, figsize=(5.2 * cols, 3.9 * rws), dpi=120, squeeze=False)
        for ax, m in zip(axes.flat, present):
            draw(ax, mean_curves(rows, m), styles)
            _axes_style(ax, m)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        h, lab = axes.flat[0].get_legend_handles_labels()
        fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), frameon=False, fontsize=9)
        p = out_dir / f"rd_{tag}_overview.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        written.append(p)
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--extra-csv", nargs="*", default=[], help="e.g. SemFace results with the same columns")
    ap.add_argument("--fvd-csv", nargs="*", default=[])
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--out", required=True, help="folder for the PNGs")
    ap.add_argument("--per-clip", action="store_true", help="also one figure set per clip")
    a = ap.parse_args(argv)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        log("SKIP plots: matplotlib is not installed (pip install matplotlib)")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for p in a.csv + a.extra_csv for r in read_csv(p)
            if str(r.get("status", "ok")).startswith(("ok", "warn"))]
    written: list[Path] = []
    for size in sorted({r["size"] for r in rows}):
        rs = [r for r in rows if r["size"] == size]
        n = len({r["clip"] for r in rs})
        written += plot_set(rs, a.metrics, out, f"{size}", f"{size}x{size}, mean of {n} clips")
        if a.per_clip:
            for clip in sorted({r["clip"] for r in rs}):
                written += plot_set([r for r in rs if r["clip"] == clip], a.metrics, out, f"{clip}", clip)
    fv = [r for p in a.fvd_csv for r in read_csv(p)]
    for size in sorted({r["size"] for r in fv}):
        rs = [dict(r, clip="ALL") for r in fv if r["size"] == size]
        fm = sorted({k for r in rs for k in r if k.startswith("fvd")})
        written += plot_set(rs, fm, out, f"{size}_fvd", f"{size}x{size}, set-level FVD")
    log(f"wrote {len(written)} plots to {out}")


if __name__ == "__main__":
    main()
