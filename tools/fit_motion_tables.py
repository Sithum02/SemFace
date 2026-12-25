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

Layout 3 (--layout 3, idea A; static_coder.py): the mid/side pairs, the channel order and each channel's
partner are chosen on the training codes first (tools/decorrelation_coding.py: a pair or a partner is kept
only if it lowers the training bits), then counted as above. --pose-div sets the coarser pose steps.
--workers counts and measures clips in parallel processes.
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


def _count_stream(job) -> dict:
    pkts, meta = job
    counts = sc.CountTables(meta)
    for phase in range(3):
        for g in cut(pkts[phase:], 3):
            B.count_bundle_r(g, counts)
    return counts.arrays()


def fit(train_streams: list[list[bytes]], meta: dict | None = None, workers: int = 1, **kw) -> sc.MotionTables:
    counts = sc.CountTables(meta)
    jobs = [(pk, meta) for pk in train_streams]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for arrays in pool.imap_unordered(_count_stream, jobs, chunksize=4):
                counts.add_arrays(arrays)
    else:
        for job in jobs:
            counts.add_arrays(_count_stream(job))
    return sc.fit_tables(counts, **kw)


def blend_runs(streams: list[list[bytes]]) -> list[np.ndarray]:
    """Runs of consecutive 8-bit face packets -> (n, 52) int arrays of their blend values."""
    runs = []
    for pkts in streams:
        cur = []
        for p in pkts:
            _seq, _t, fbyte, _n, body = B._split_packet(p)
            if fbyte & 1 or B._bits_of(fbyte) != 8:
                if len(cur) >= 3:
                    runs.append(np.array(cur, np.int64))
                cur = []
                continue
            cur.append(B._body_ints(body, 8)[1])
        if len(cur) >= 3:
            runs.append(np.array(cur, np.int64))
    return runs


def choose_layout3(train_streams: list[list[bytes]], pose_div: list[int]) -> dict:
    """Mid/side pairs, channel order and partners, chosen on the training codes (idea A)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from decorrelation_coding import choose_pairs, choose_partners, mid_side, split
    runs = blend_runs(train_streams)
    pairs = choose_pairs(runs)
    fitp = choose_partners(*split([mid_side(q, pairs) for q in runs]))
    partner = [-1 if fitp["partners"][c] is None else int(fitp["partners"][c]) for c in range(52)]
    return {"layout": 3, "pose_div": list(pose_div), "ms_pairs": [[int(a), int(b)] for a, b in pairs],
            "order": [int(c) for c in fitp["order"]], "partner": partner}


def measure(pkts: list[bytes], n: int, fmt: str, tables=None) -> dict:
    """Bits per code (whole messages: bundle header + body) for one stream, and the pose error the tables add
    (layout 3: in packet steps, 0.01 deg for the angles)."""
    total = msgs = 0
    err = []
    for g in cut(pkts, n):
        m = B.pack_packets(g, fmt, tables=tables)
        is_r = m[:1] == b"R"
        got = B.decode_bundle_r(m, tables) if is_r else B.split_message(m)
        want = B.r_received(g, tables) if is_r else g
        if got != want:
            raise AssertionError(f"{fmt} N={n}: round trip failed")
        for a, b in zip(g, got):
            if len(a) > packet.HEADER_SIZE:
                err.append(np.abs(np.frombuffer(a, "<i2", 6, packet.HEADER_SIZE).astype(int)
                                  - np.frombuffer(b, "<i2", 6, packet.HEADER_SIZE).astype(int)))
        total += len(m)
        msgs += 1
    e = np.array(err) if err else np.zeros((1, 6))
    return {"bits_per_code": 8 * total / len(pkts), "bytes_per_msg": total / msgs, "msgs": msgs,
            "pose_err_mean": e.mean(0).round(3).tolist(), "pose_err_max": e.max(0).tolist()}


def _measure_clip(job) -> tuple[str, int, dict]:
    name, pk, ns, tables_path = job
    tables = sc.MotionTables.load(tables_path) if tables_path else sc.load_tables()
    return name, len(pk), {n: {"Q": measure(pk, n, "Q"), "R": measure(pk, n, "R", tables)} for n in ns}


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
    ap.add_argument("--layout", type=int, default=2, choices=sc.LAYOUTS)
    ap.add_argument("--pose-div", default="1,1,1,1,1,1", help="layout 3: pose steps in packet steps, 6 values")
    ap.add_argument("--meta-from", default=None, help="layout 3: take pairs/order/partners from these tables")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ns", default="1,2,3,5", help="bundle sizes to report")
    args = ap.parse_args()
    ns = [int(v) for v in args.ns.split(",")]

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
        info = (f"fitted by tools/fit_motion_tables.py on {n_train} calibrated codes "
                f"(first {round(100 * args.split)} % of {len(train)} clips); beta {args.beta}, "
                f"beta_ctx {args.beta_ctx}")
        meta = None
        if args.layout == 3:
            pose_div = [int(v) for v in args.pose_div.split(",")]
            if args.meta_from:
                meta = dict(sc.layout_meta(sc.MotionTables.load(args.meta_from)), pose_div=pose_div)
            else:
                meta = choose_layout3(train, pose_div)
            print(f"layout 3: {len(meta['ms_pairs'])} mid/side pairs, "
                  f"{sum(j >= 0 for j in meta['partner'])} channels with a partner, pose steps x{pose_div}", flush=True)
            info += f"; layout 3, pose steps x{pose_div}"
        tables = fit(train, meta, args.workers, beta=args.beta, beta_ctx=args.beta_ctx, info=info)
        if not args.no_write:
            path = tables.save(args.out)
            print(f"wrote {path} ({path.stat().st_size} B, tag {tables.tag})")
    print(f"tables: tag {tables.tag}; {tables.info}")

    report = {"tag": tables.tag, "layout": tables.layout, "pose_div": tables.pose_div, "train_codes": n_train,
              "clips": {}}
    print(f"\nbits per code, whole messages (bundle header included); 'Q' at N=1 is the 74 B 'S' packet")
    print(f"{'held-out clip':32s} {'codes':>5s} | " + " | ".join(f"N={n}: Q / R" for n in ns))
    import tempfile
    tpath = str(tables.save(Path(tempfile.mkdtemp()) / "motion_eval.npz"))
    jobs = [(name, pk, ns, tpath) for name, pk in held.items()]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.map(_measure_clip, jobs, chunksize=1)
    else:
        results = [_measure_clip(j) for j in jobs]
    sums, errs = {}, []
    for name, n_codes, rep in results:
        row = []
        for n in ns:
            q, r = rep[n]["Q"], rep[n]["R"]
            row.append(f"{q['bits_per_code']:5.0f} / {r['bits_per_code']:4.0f}")
            for f, m in (("Q", q), ("R", r)):
                s = sums.setdefault((n, f), [0.0, 0])
                s[0] += m["bits_per_code"] * n_codes
                s[1] += n_codes
        errs.append((n_codes, rep[ns[0]]["R"]["pose_err_mean"], rep[ns[0]]["R"]["pose_err_max"]))
        report["clips"][name] = {"codes": n_codes, **{str(k): v for k, v in rep.items()}}
        print(f"{name:32s} {n_codes:5d} | " + " | ".join(row))
    allrow = [f"{sums[(n, 'Q')][0] / sums[(n, 'Q')][1]:5.0f} / {sums[(n, 'R')][0] / sums[(n, 'R')][1]:4.0f}"
              for n in ns]
    print(f"{'all held-out (code-weighted)':32s} {sums[(ns[0], 'Q')][1]:5d} | " + " | ".join(allrow))
    report["all"] = {str(n): {f: sums[(n, f)][0] / sums[(n, f)][1] for f in ("Q", "R")} for n in ns}
    others = [(k, v) for k, v in report["clips"].items() if k.endswith("(other person)")]
    if others:
        tot = sum(v["codes"] for _, v in others)
        report["other_people"] = {str(n): {f: sum(v[str(n)][f]["bits_per_code"] * v["codes"] for _, v in others) / tot
                                           for f in ("Q", "R")} for n in ns}
        print("other people only (code-weighted): " + " | ".join(
            f"N={n}: {report['other_people'][str(n)]['Q']:.1f} / {report['other_people'][str(n)]['R']:.1f}" for n in ns))
    w = np.array([e[0] for e in errs], float)
    report["pose_err_mean"] = (np.array([e[1] for e in errs]) * w[:, None]).sum(0).__truediv__(w.sum()).round(3).tolist()
    report["pose_err_max"] = np.array([e[2] for e in errs]).max(0).tolist()
    print(f"pose error the tables add (packet steps): mean {report['pose_err_mean']}, max {report['pose_err_max']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
