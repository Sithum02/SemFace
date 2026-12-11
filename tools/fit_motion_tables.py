"""Fit the frozen probability tables of the 'R' motion bundles and report
bits per code, 'Q' against 'R', on held-out codes.

    python tools/fit_motion_tables.py                       # fit + report, writes outputs/rtables/motion_fit.npz
    python tools/fit_motion_tables.py --no-write            # report only (tables from the fit)
    python tools/fit_motion_tables.py --eval-only           # report with the default shipped tables
    python tools/fit_motion_tables.py --eval-only --tables semface/code/tables/motion_r1.npz   # or other tables

Training data: outputs/codes/*.npz (tools/extract_code.py output), each
neutral-calibrated as the app does (semface/code/calibration.py), turned into
'S' packets with the app's flag rules, and cut at 70 %: the first part
trains, the rest is held out. Extra held-out clips (other people) can be
added with --test (default: the outputs/data_smoke/clips/*/codes.npz there are).
Only the fitted tables are written (--out, by default outputs/rtables/motion_fit.npz, never the shipped
files). To ship a fit, copy it to semface/code/tables/motion_rN.npz (a new N: every motion_r*.npz there is
decoded by tag) and point static_coder.DEFAULT_TABLES at it. The default tables, motion_r2.npz, are fitted
on the 342 public HDTF train clips (server ~/semface_data/hdtf/rtables_run.sh, 10 Dec).

The counts come from the encoder's own code path (bundle.count_bundle_r) over
bundles of 3 at every phase, so each training frame is seen once as an intra
code, once as a first delta and once as a second-order delta.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from semface.code import bundle as B  # noqa: E402
from semface.code import packet  # noqa: E402
from semface.code import static_coder as sc  # noqa: E402
from semface.code.calibration import NeutralCalibration, neutral_frames  # noqa: E402
from semface.code.semantic_code import FLAG_KEYFRAME, FLAG_NO_FACE, SemanticCode  # noqa: E402
from semface.code.sequence import load_npz  # noqa: E402

NO_FACE_REPEAT_MS = 1000          # as SenderCodec


def clip_packets(path: str, calibrate: bool = True) -> list[bytes]:
    """A code file -> the 'S' packets the app would send for it."""
    a = load_npz(path)
    face = a.face
    cal = None
    if calibrate and face.any():
        cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, face)])
    out, seq, need_key, last_nf = [], 0, True, None
    for t, p, b, f in zip(a.t_ms, a.pose, a.blend, face):
        t = int(t) & 0xFFFFFFFF
        if not f:
            need_key = True
            if last_nf is not None and B._diff32(t, last_nf) < NO_FACE_REPEAT_MS:
                continue
            last_nf = t
            code = SemanticCode.empty(t)
        else:
            last_nf = None
            code = SemanticCode(t, p, cal.apply(b) if cal is not None else b,
                                flags=FLAG_KEYFRAME if need_key else 0)
            need_key = False
        out.append(packet.encode(code, seq))
        seq = (seq + 1) & 0xFFFF
    return out


def cut(pkts: list[bytes], n: int) -> list[list[bytes]]:
    """The packet groups the app's Bundler would form (its flush rules)."""
    b = B.Bundler(n, fmt="Q")
    groups = []
    for p in pkts:
        groups += [B.split_message(m) for m in b.add(p)]
    last = b.flush()
    if last is not None:
        groups.append(B.split_message(last))
    return groups


def fit(train_streams: list[list[bytes]], **kw) -> sc.MotionTables:
    counts = sc.CountTables()
    for pkts in train_streams:
        for phase in range(3):
            for g in cut(pkts[phase:], 3):
                B.count_bundle_r(g, counts)
    return sc.fit_tables(counts, **kw)


def measure(pkts: list[bytes], n: int, fmt: str, tables=None) -> dict:
    """Bits per code (whole messages: bundle header + body) for one stream."""
    total = msgs = 0
    for g in cut(pkts, n):
        m = B.pack_packets(g, fmt, tables=tables)
        got = B.decode_bundle_r(m, tables) if m[:1] == b"R" else B.split_message(m)
        if got != g:
            raise AssertionError(f"{fmt} N={n}: round trip failed")
        total += len(m)
        msgs += 1
    return {"bits_per_code": 8 * total / len(pkts), "bytes_per_msg": total / msgs, "msgs": msgs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="*", default=sorted(glob.glob(str(ROOT / "outputs/codes/*.npz"))))
    ap.add_argument("--test", nargs="*", default=sorted(glob.glob(str(ROOT / "outputs/data_smoke/clips/*/codes.npz"))))
    ap.add_argument("--split", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=30.0)
    ap.add_argument("--beta-ctx", type=float, default=10.0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rtables" / "motion_fit.npz"))
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="use the shipped tables, fit nothing")
    ap.add_argument("--tables", default=None, help="--eval-only: evaluate these tables instead of the shipped ones")
    ap.add_argument("--json", default=None, help="also write the report here")
    args = ap.parse_args()

    if not args.train:
        print("no training clips (outputs/codes/*.npz)")
        return 1
    train, held = [], {}
    for path in args.train:
        pk = clip_packets(path)
        k = int(len(pk) * args.split)
        train.append(pk[:k])
        held[f"{Path(path).stem[:12]} (last {100 - round(100 * args.split)} %)"] = pk[k:]
    for path in args.test:
        held[f"{Path(path).parent.name} (other person)"] = clip_packets(path)
    n_train = sum(map(len, train))

    if args.eval_only:
        tables = sc.load_tables(args.tables)
    else:
        info = (f"fitted by tools/fit_motion_tables.py on {n_train} calibrated webcam codes "
                f"(first {round(100 * args.split)} % of {len(train)} clips); beta {args.beta}, "
                f"beta_ctx {args.beta_ctx}")
        tables = fit(train, beta=args.beta, beta_ctx=args.beta_ctx, info=info)
        if not args.no_write:
            path = tables.save(args.out)
            print(f"wrote {path} ({path.stat().st_size} B, tag {tables.tag})")
    print(f"tables: tag {tables.tag}; {tables.info}")

    report = {"tag": tables.tag, "train_codes": n_train, "clips": {}}
    print(f"\nbits per code, whole messages (bundle header included); 'Q' at N=1 is the 74 B 'S' packet")
    print(f"{'held-out clip':32s} {'codes':>5s} | " + " | ".join(f"N={n}: Q / R" for n in (1, 2, 3, 5)))
    sums = {}
    for name, pk in held.items():
        row, rep = [], {}
        for n in (1, 2, 3, 5):
            q = measure(pk, n, "Q")
            r = measure(pk, n, "R", tables)
            rep[n] = {"Q": q, "R": r}
            row.append(f"{q['bits_per_code']:5.0f} / {r['bits_per_code']:4.0f}")
            for f, m in (("Q", q), ("R", r)):
                s = sums.setdefault((n, f), [0.0, 0])
                s[0] += m["bits_per_code"] * len(pk)
                s[1] += len(pk)
        report["clips"][name] = {"codes": len(pk), **{str(k): v for k, v in rep.items()}}
        print(f"{name:32s} {len(pk):5d} | " + " | ".join(row))
    allrow = [f"{sums[(n, 'Q')][0] / sums[(n, 'Q')][1]:5.0f} / {sums[(n, 'R')][0] / sums[(n, 'R')][1]:4.0f}"
              for n in (1, 2, 3, 5)]
    print(f"{'all held-out (code-weighted)':32s} {sums[(1, 'Q')][1]:5d} | " + " | ".join(allrow))
    report["all"] = {str(n): {f: sums[(n, f)][0] / sums[(n, f)][1] for f in ("Q", "R")} for n in (1, 2, 3, 5)}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
