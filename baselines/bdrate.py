"""Bjøntegaard delta rate (BD-rate) with PCHIP interpolation.

BD-rate = average % bitrate difference of a TEST curve vs an ANCHOR curve at
equal quality, over the quality range where both curves exist. Negative = the
test codec needs fewer bits. log10(rate) is interpolated as a function of quality
with piecewise-cubic Hermite (PCHIP, as in the JVET CTC spreadsheets) and
integrated exactly; `method="cubic"` gives the original VCEG-M33 polynomial fit.

Metrics where lower is better (LPIPS, DISTS, FVD) are negated first, so the same
formula applies. JVET reports one BD-rate per sequence and averages over sequences;
`bd_table` does the same (FVD is set level, so it has one curve per codec).

Library use (SemFace compares against the same anchor with the same code):
    from baselines.bdrate import bd_rate, bd_table
    bd = bd_rate(vvc_kbps, vvc_dists, semface_kbps, semface_dists, lower_is_better=True)

CLI:
    python -m baselines.bdrate --csv outputs/baselines/run1/metrics.csv --anchor vvc \
        [--extra-csv semface_results.csv] [--fvd-csv outputs/baselines/run1/fvd.csv]
    python -m baselines.bdrate --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.common import log, read_csv, write_csv

# Columns where a smaller value means better quality.
LOWER_IS_BETTER_PREFIXES = ("lpips", "dists", "fvd", "akd", "aed", "lse_d")
DEFAULT_METRICS = ["dists", "lpips_alex", "psnr_y", "psnr_rgb", "ssim_y", "csim"]


def lower_is_better(metric: str) -> bool:
    return metric.lower().startswith(LOWER_IS_BETTER_PREFIXES)


def _curve(rates: Sequence[float], quality: Sequence[float], lower: bool) -> tuple[np.ndarray, np.ndarray, bool]:
    """Clean one RD curve: finite points, rate > 0, sorted by (signed) quality,
    duplicate qualities averaged. Returns (quality, log10 rate, rate-monotonic flag)."""
    r = np.asarray(rates, float)
    q = np.asarray(quality, float)
    ok = np.isfinite(r) & np.isfinite(q) & (r > 0)
    r, q = r[ok], q[ok]
    if lower:
        q = -q
    lr = np.log10(r)
    # quality should rise with rate; record if it does not (noisy perceptual metrics)
    by_rate = np.argsort(lr)
    monotonic = bool(np.all(np.diff(q[by_rate]) > 0))
    order = np.argsort(q)
    q, lr = q[order], lr[order]
    uq, inv = np.unique(q, return_inverse=True)
    if len(uq) < len(q):
        lr = np.bincount(inv, weights=lr) / np.bincount(inv)
        q = uq
    return q, lr, monotonic


def _integral(x: np.ndarray, y: np.ndarray, lo: float, hi: float, method: str) -> float:
    if method == "pchip":
        from scipy.interpolate import PchipInterpolator
        return float(PchipInterpolator(x, y).integrate(lo, hi))
    if method == "cubic":
        deg = min(3, len(x) - 1)
        p = np.polyint(np.polyfit(x, y, deg))
        return float(np.polyval(p, hi) - np.polyval(p, lo))
    raise ValueError(method)


def bd_rate_detail(anchor_rate: Sequence[float], anchor_q: Sequence[float], test_rate: Sequence[float],
                   test_q: Sequence[float], lower_is_better: bool = False, method: str = "pchip") -> dict:
    """BD-rate (%) plus diagnostics: overlap of the quality ranges (fraction of the
    anchor's range), number of points, and whether each curve is monotonic."""
    qa, la, ma = _curve(anchor_rate, anchor_q, lower_is_better)
    qt, lt, mt = _curve(test_rate, test_q, lower_is_better)
    res = {"bd_rate": math.nan, "overlap": 0.0, "n_anchor": len(qa), "n_test": len(qt),
           "monotonic": ma and mt, "note": ""}
    if len(qa) < 2 or len(qt) < 2:
        res["note"] = "fewer than 2 points"
        return res
    lo, hi = max(qa[0], qt[0]), min(qa[-1], qt[-1])
    if hi <= lo:
        res["note"] = "no quality overlap"
        return res
    res["overlap"] = float((hi - lo) / max(qa[-1] - qa[0], 1e-12))
    diff = (_integral(qt, lt, lo, hi, method) - _integral(qa, la, lo, hi, method)) / (hi - lo)
    res["bd_rate"] = float((10 ** diff - 1) * 100)
    return res


def bd_rate(anchor_rate: Sequence[float], anchor_q: Sequence[float], test_rate: Sequence[float],
            test_q: Sequence[float], lower_is_better: bool = False, method: str = "pchip") -> float:
    """BD-rate in percent (negative = test saves bits). NaN if the curves do not overlap."""
    return bd_rate_detail(anchor_rate, anchor_q, test_rate, test_q, lower_is_better, method)["bd_rate"]


def bd_quality(anchor_rate: Sequence[float], anchor_q: Sequence[float], test_rate: Sequence[float],
               test_q: Sequence[float], method: str = "pchip") -> float:
    """BD-quality (e.g. BD-PSNR): mean quality difference test - anchor at equal rate."""
    def curve(r, q):
        r, q = np.asarray(r, float), np.asarray(q, float)
        ok = np.isfinite(r) & np.isfinite(q) & (r > 0)
        lr, q = np.log10(r[ok]), q[ok]
        o = np.argsort(lr)
        return lr[o], q[o]
    la, qa = curve(anchor_rate, anchor_q)
    lt, qt = curve(test_rate, test_q)
    if len(la) < 2 or len(lt) < 2:
        return math.nan
    lo, hi = max(la[0], lt[0]), min(la[-1], lt[-1])
    if hi <= lo:
        return math.nan
    return (_integral(lt, qt, lo, hi, method) - _integral(la, qa, lo, hi, method)) / (hi - lo)


# ------------------------------------------------------------------ tables

def bd_table(rows: Iterable[dict], anchor: str, metrics: Sequence[str], rate_key: str = "kbps",
             group_keys: Sequence[str] = ("size",), clip_key: str = "clip", method: str = "pchip",
             min_overlap: float = 0.0) -> tuple[list[dict], list[dict]]:
    """Per-clip BD-rates of every codec vs `anchor`, and their per-group averages.

    rows: dicts with clip, codec, size, rate_key and metric columns (as in metrics.csv).
    Returns (per_clip_rows, summary_rows)."""
    curves: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = tuple(r.get(k) for k in group_keys) + (r.get(clip_key, "ALL"),)
        curves[key][r["codec"]].append(r)
    per_clip = []
    for key, by_codec in sorted(curves.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if anchor not in by_codec:
            continue
        a = by_codec[anchor]
        for codec, t in sorted(by_codec.items()):
            if codec == anchor:
                continue
            out = {**dict(zip(group_keys, key[:-1])), clip_key: key[-1], "codec": codec, "anchor": anchor}
            for m in metrics:
                if not any(m in x and x[m] is not None for x in a) or not any(m in x and x[m] is not None for x in t):
                    continue
                d = bd_rate_detail([x[rate_key] for x in a], [_f(x.get(m)) for x in a],
                                   [x[rate_key] for x in t], [_f(x.get(m)) for x in t],
                                   lower_is_better(m), method)
                bd = d["bd_rate"] if d["overlap"] >= min_overlap else math.nan
                out[f"bd_{m}"] = bd
                out[f"overlap_{m}"] = d["overlap"]
            per_clip.append(out)
    summary = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_clip:
        groups[tuple(r.get(k) for k in group_keys) + (r["codec"],)].append(r)
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        s = {**dict(zip(group_keys, key[:-1])), "codec": key[-1], "anchor": anchor, "n_clips": len(rs)}
        for m in metrics:
            vals = [r[f"bd_{m}"] for r in rs if f"bd_{m}" in r and np.isfinite(r[f"bd_{m}"])]
            if f"bd_{m}" in {k for r in rs for k in r}:
                s[f"bd_{m}"] = float(np.mean(vals)) if vals else math.nan
                s[f"n_{m}"] = len(vals)
        summary.append(s)
    return per_clip, summary


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def format_summary(summary: list[dict], metrics: Sequence[str]) -> str:
    """Markdown table of the averaged BD-rates."""
    cols = [m for m in metrics if any(f"bd_{m}" in s for s in summary)]
    head = "| size | codec | clips | " + " | ".join(f"BD-rate {m}" for m in cols) + " |"
    lines = [head, "|" + "---|" * (3 + len(cols))]
    for s in summary:
        cells = []
        for m in cols:
            v = s.get(f"bd_{m}", math.nan)
            cells.append("n/a" if not np.isfinite(v) else f"{v:+.1f} % ({s.get(f'n_{m}', 0)})")
        lines.append(f"| {s.get('size', '')} | {s['codec']} | {s['n_clips']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------- selftest

def selftest() -> None:
    a_r = np.array([10.0, 20, 40, 80])
    a_q = np.array([30.0, 33, 36, 39])
    for method in ("pchip", "cubic"):
        assert abs(bd_rate(a_r, a_q, a_r * 0.5, a_q, method=method) + 50) < 1e-6
        assert abs(bd_rate(a_r, a_q, a_r * 1.25, a_q, method=method) - 25) < 1e-6
        # lower-is-better metric: half the bits at the same LPIPS -> -50 %
        lp = np.array([0.5, 0.4, 0.3, 0.2])
        assert abs(bd_rate(a_r, lp, a_r * 0.5, lp, lower_is_better=True, method=method) + 50) < 1e-6
    # a test curve 1 dB better at every rate saves bits; BD-PSNR = +1 dB
    assert bd_rate(a_r, a_q, a_r, a_q + 1) < 0
    assert abs(bd_quality(a_r, a_q, a_r, a_q + 1) - 1) < 1e-9
    # no overlap -> NaN
    assert math.isnan(bd_rate(a_r, a_q, a_r, a_q + 100))
    # table on two clips
    rows = []
    for clip in ("c1", "c2"):
        for r, q in zip(a_r, a_q):
            rows.append({"clip": clip, "size": 256, "codec": "vvc", "kbps": r, "psnr_y": q, "dists": 0.5 - q / 100})
            rows.append({"clip": clip, "size": 256, "codec": "x", "kbps": r * 0.8, "psnr_y": q, "dists": 0.5 - q / 100})
    _, summ = bd_table(rows, "vvc", ["psnr_y", "dists"])
    assert abs(summ[0]["bd_psnr_y"] + 20) < 1e-6 and abs(summ[0]["bd_dists"] + 20) < 1e-6
    print("bdrate selftest OK (pchip and cubic: -50 %, +25 %, lower-is-better, BD-PSNR, no-overlap, table)")


# ---------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[], help="metrics.csv file(s) (baselines)")
    ap.add_argument("--extra-csv", nargs="*", default=[], help="more results, e.g. SemFace (same columns)")
    ap.add_argument("--fvd-csv", nargs="*", default=[], help="set-level fvd.csv file(s)")
    ap.add_argument("--anchor", default="vvc")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--rate", default="kbps", help="rate column (kbps = payload; kbps_file = file size)")
    ap.add_argument("--method", default="pchip", choices=["pchip", "cubic"])
    ap.add_argument("--min-overlap", type=float, default=0.0, help="NaN if the quality overlap is below this fraction")
    ap.add_argument("--out", help="output prefix (writes <out>_per_clip.csv, <out>_summary.csv, <out>.md)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return
    rows = [r for p in a.csv + a.extra_csv for r in read_csv(p)
            if str(r.get("status", "ok")).startswith(("ok", "warn"))]
    md = []
    per_clip, summary = [], []
    if rows:
        per_clip, summary = bd_table(rows, a.anchor, a.metrics, a.rate, method=a.method, min_overlap=a.min_overlap)
        md.append(f"BD-rate vs {a.anchor} ({a.method}, rate = {a.rate}; mean over clips, "
                  f"(n) = clips with overlapping curves; negative = fewer bits)\n")
        md.append(format_summary(summary, a.metrics))
    fvd_rows = [r for p in a.fvd_csv for r in read_csv(p)]
    if fvd_rows:
        fm = sorted({k for r in fvd_rows for k in r if k.startswith("fvd")})
        for r in fvd_rows:
            r["clip"] = "ALL"
        _, fs = bd_table(fvd_rows, a.anchor, fm, "kbps", method=a.method, min_overlap=a.min_overlap)
        md.append(f"\nSet-level FVD BD-rate vs {a.anchor}\n")
        md.append(format_summary(fs, fm))
        summary += fs
    if not md:
        raise SystemExit("no rows: pass --csv and/or --fvd-csv")
    text = "\n".join(md)
    print(text)
    if a.out:
        out = Path(a.out)
        write_csv(f"{out}_per_clip.csv", per_clip, ["size", "clip", "codec", "anchor"])
        write_csv(f"{out}_summary.csv", summary, ["size", "codec", "anchor", "n_clips"])
        out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
        log(f"wrote {out}_summary.csv, {out}_per_clip.csv, {out.with_suffix('.md')}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    main()
