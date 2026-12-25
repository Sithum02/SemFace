"""Idea A, second form: decorrelate the 52 scores *losslessly*, keeping today's 8-bit values exactly.

The plain KLT (tools/transform_coding.py) costs 72 % more bits at equal error: after calibration most
scores are exactly 0 most of the time, which scalar coding gets almost free, and a rotation of all 52
channels turns those zeros into small non-zero coefficients. These schemes decorrelate without that:

    S0     today: every channel coded on its own (intra, then the change, table picked by its last value)
    MS     mid/side on left/right pairs (FLAC's stereo trick): m = R + floor((L-R)/2), s = L - R. Integer and
           reversible. A pair is switched on only if it saves bits on the training people
    LP     inter-channel linear prediction: each channel, in a fixed order, minus the rounded prediction
           from up to K channels already coded in the same frame (a causal, integer form of the KLT:
           the same decorrelation, and zeros predicted from zeros stay zeros)
    LPctx  LP, with the residual's table also picked by the size of the prediction
    and MS+LP, MS+LPctx.

All are lossless on the 8-bit symbols, so the error is the same as today's (max 1/510); only the bits
change. Rates are cross-entropies on held-out people under frozen tables fitted on the training people.
The pose is measured too (the coder's second-order prediction), at today's steps and coarser ones, and
without tx/ty/s (GAGAvatar ignores them).

    python tools/decorrelation_coding.py --train "<hdtf>/train/*.npz" --test "<hdtf>/test_dirs/*/codes.npz"
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.transform_coding import BUNDLE, CTX_EDGES, Tables  # noqa: E402

K_PRED = 4
PRED_EDGES = np.array([1, 3])                 # |rounded prediction| bins: 0, 1-2, 3+


def load_runs(paths) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """-> (blend runs, pose runs): consecutive face frames, scores neutral-calibrated as the app sends them."""
    from semface.code.calibration import NeutralCalibration, neutral_frames
    from semface.code.sequence import load_npz
    blends, poses = [], []
    for p in sorted({q for g in paths for q in glob.glob(g)}):
        a = load_npz(p)
        face = np.asarray(a.face, bool)
        if not face.any():
            continue
        cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, face)])
        blend, pose = cal.apply(a.blend), np.asarray(a.pose, np.float64)
        start = None
        for i, f in enumerate(np.append(face, False)):
            if f and start is None:
                start = i
            elif not f and start is not None:
                if i - start >= BUNDLE:
                    blends.append(blend[start:i])
                    poses.append(pose[start:i])
                start = None
    return blends, poses


def split(qruns: list[np.ndarray]):
    """Bundles of 3 at phase 0: (intra rows, delta rows, the previous code of each delta row)."""
    intra, delta, prev = [], [], []
    for q in qruns:
        pos = np.arange(len(q)) % BUNDLE
        intra.append(q[pos == 0])
        k = np.flatnonzero(pos != 0)
        delta.append(q[k] - q[k - 1])
        prev.append(q[k - 1])
    return np.concatenate(intra), np.concatenate(delta), np.concatenate(prev)


def own_ctx(prev: np.ndarray) -> np.ndarray:
    return np.searchsorted(CTX_EDGES, np.abs(prev), side="right")


# ── mid/side ─────────────────────────────────────────────────────────────────

def lr_pairs() -> list[tuple[int, int]]:
    from semface.code.channels import ARKIT_INDEX
    pairs = []
    for name, i in ARKIT_INDEX.items():
        if name.endswith("Left"):
            other = name[:-4] + "Right"
            if "LookIn" in name:                              # gaze: in-left moves with out-right
                other = name.replace("LookInLeft", "LookOutRight")
            elif "LookOut" in name:
                other = name.replace("LookOutLeft", "LookInRight")
            if other in ARKIT_INDEX:
                pairs.append((i, ARKIT_INDEX[other]))
    return pairs


def mid_side(q: np.ndarray, pairs) -> np.ndarray:
    q = q.copy()
    for a, b in pairs:
        s = q[:, a] - q[:, b]
        q[:, a], q[:, b] = q[:, b] + np.floor_divide(s, 2), s
    return q


def bits_of(intra, delta, ctx, tables=None, n_ctx=len(CTX_EDGES) + 1):
    """(train tables or the given ones) -> (tables, total bits)."""
    if tables is None:
        tables = Tables(intra, delta, ctx, n_ctx)
    return tables, tables.bits(intra, delta, ctx)


def choose_pairs(train_q) -> list[tuple[int, int]]:
    """Keep a left/right pair in mid/side only if it lowers the training bits of its two channels."""
    keep = []
    for a, b in lr_pairs():
        cols = [a, b]
        i0, d0, p0 = split([q[:, cols] for q in train_q])
        plain = bits_of(i0, d0, own_ctx(p0))[1]
        i1, d1, p1 = split([mid_side(q[:, cols], [(0, 1)]) for q in train_q])
        ms = bits_of(i1, d1, own_ctx(p1))[1]
        if ms < plain:
            keep.append((a, b))
    return keep


# ── inter-channel linear prediction ──────────────────────────────────────────

class Predictor:
    """Fixed channel order; each channel predicted from up to K earlier ones (least squares on training
    symbols). Separate predictors for intra rows (with an intercept) and delta rows."""

    def __init__(self, intra: np.ndarray, delta: np.ndarray, k: int = K_PRED):
        self.order = list(np.argsort(-delta.var(0)))
        self.intra = self._fit(intra.astype(np.float64), k, intercept=True)
        self.delta = self._fit(delta.astype(np.float64), k, intercept=False)

    def _fit(self, X, k, intercept):
        C = np.corrcoef(X, rowvar=False)
        C = np.nan_to_num(C)
        fits = {}
        for pos, c in enumerate(self.order):
            earlier = self.order[:pos]
            if not earlier:
                fits[c] = ([], np.zeros(0), 0.0)
                continue
            preds = sorted(earlier, key=lambda j: -abs(C[c, j]))[:k]
            A = X[:, preds]
            if intercept:
                A = np.column_stack([A, np.ones(len(A))])
            coef, *_ = np.linalg.lstsq(A, X[:, c], rcond=None)
            fits[c] = (preds, coef[:len(preds)], float(coef[-1]) if intercept else 0.0)
        return fits

    @staticmethod
    def residual(X: np.ndarray, fits) -> tuple[np.ndarray, np.ndarray]:
        """-> (residuals, rounded predictions). The decoder rebuilds the channels in order, so the
        predictions use the true earlier symbols: exact and reversible."""
        R, P = X.copy(), np.zeros_like(X)
        for c, (preds, coef, b) in fits.items():
            if len(preds):
                p = np.rint(X[:, preds] @ coef + b).astype(np.int64)
                P[:, c] = p
                R[:, c] = X[:, c] - p
        return R, P


# ── inter-channel context (conditioning instead of subtracting) ─────────────

XC_EDGES = np.array([-2, 0, 1, 3])            # partner's current symbol: <-2, -2..-1, 0, 1..2, 3+
XC_INTRA_EDGES = np.array([1, 8, 32])         # partner's current intra value: 0, 1-7, 8-31, 32+


def xc_bin(v: np.ndarray, intra: bool) -> np.ndarray:
    return np.searchsorted(XC_INTRA_EDGES if intra else XC_EDGES, v, side="right")


def choose_partners(intra: np.ndarray, delta: np.ndarray, prev: np.ndarray, candidates: int = 8) -> dict:
    """For each channel, in order of activity, the earlier channel whose current symbol, used as extra
    context, saves the most training bits (or none). The decoder has it: same frame, coded before."""
    order = list(np.argsort(-delta.var(0)))
    C = np.nan_to_num(np.corrcoef(delta.astype(np.float64), rowvar=False))
    own = own_ctx(prev)
    partners = {}
    for pos, c in enumerate(order):
        base_tab = Tables(intra[:, [c]], delta[:, [c]], own[:, [c]])
        best, best_bits = None, base_tab.bits(intra[:, [c]], delta[:, [c]], own[:, [c]])
        for j in sorted(order[:pos], key=lambda j: -abs(C[c, j]))[:candidates]:
            ctx_d = own[:, [c]] * 5 + xc_bin(delta[:, [j]], False)
            t = Tables(intra[:, [c]], delta[:, [c]], ctx_d, 25)
            bits = t.bits(intra[:, [c]], delta[:, [c]], ctx_d) - base_tab._bits(base_tab.intra[0], intra[:, c])
            # intra: one table per partner bin
            bi = xc_bin(intra[:, j], True)
            for b in range(4):
                sel = bi == b
                bits += Tables._bits(Tables._fit(intra[sel, c]), intra[sel, c]) if sel.any() else 0.0
            if bits < best_bits:
                best, best_bits = j, bits
        partners[c] = best
    return {"order": order, "partners": partners}


def xc_bits(fit: dict, tr, te) -> float:
    """Bits of the test symbols with each channel's tables conditioned on its partner (fitted on train)."""
    (ti, td, tp), (ei, ed, ep) = tr, te
    total = 0.0
    for c, j in fit["partners"].items():
        if j is None:
            t = Tables(ti[:, [c]], td[:, [c]], own_ctx(tp[:, [c]]))
            total += t.bits(ei[:, [c]], ed[:, [c]], own_ctx(ep[:, [c]]))
            continue
        tctx = own_ctx(tp[:, [c]]) * 5 + xc_bin(td[:, [j]], False)
        ectx = own_ctx(ep[:, [c]]) * 5 + xc_bin(ed[:, [j]], False)
        t = Tables(ti[:, [c]], td[:, [c]], tctx, 25)
        total += t.bits(ei[:, [c]], ed[:, [c]], ectx) - Tables._bits(t.intra[0], ei[:, c])
        tb, eb = xc_bin(ti[:, j], True), xc_bin(ei[:, j], True)
        for b in range(4):
            tab = Tables._fit(ti[tb == b, c]) if (tb == b).any() else Tables._fit(ti[:, c])
            total += Tables._bits(tab, ei[eb == b, c])
    return total


def evaluate_xc(train_q, test_q, ms_pairs) -> tuple[float, int]:
    def prep(qruns):
        return split([mid_side(q, ms_pairs) for q in qruns] if ms_pairs else qruns)
    tr, te = prep(train_q), prep(test_q)
    fit = choose_partners(*tr)
    used = sum(j is not None for j in fit["partners"].values())
    return xc_bits(fit, tr, te) / sum(len(q) for q in test_q), used


# ── + the channel's own previous change (motion is smooth) ──────────────────

T_EDGES = np.array([-2, 0, 1, 3])             # previous change: <-2, -2..-1, 0, 1..2, 3+ ; plus "none" (first change)


def split_t(qruns):
    """split() plus, for every delta row, the channel's previous change in the bundle (or None: first change)."""
    intra, delta, prev, pdelta, has = [], [], [], [], []
    for q in qruns:
        pos = np.arange(len(q)) % BUNDLE
        intra.append(q[pos == 0])
        k = np.flatnonzero(pos != 0)
        d = q[k] - q[k - 1]
        delta.append(d)
        prev.append(q[k - 1])
        second = pos[k] == 2
        pd = np.zeros_like(d)
        pd[second] = q[k[second] - 1] - q[k[second] - 2]
        pdelta.append(pd)
        has.append(np.repeat(second[:, None], q.shape[1], 1))
    return (np.concatenate(intra), np.concatenate(delta), np.concatenate(prev), np.concatenate(pdelta),
            np.concatenate(has))


def evaluate_xct(train_q, test_q, ms_pairs, mode: str) -> float:
    """Partner context (as XC) and the channel's previous change: as a further context ("ctx"), or subtracted as
    a prediction for the second change ("pred": d2 - d1, the blend form of the pose's 2a - b)."""
    def prep(qruns):
        return split_t([mid_side(q, ms_pairs) for q in qruns] if ms_pairs else qruns)
    ti, td, tp, tpd, th = prep(train_q)
    ei, ed, ep, epd, eh = prep(test_q)
    fit = choose_partners(ti, td, tp)
    if mode == "pred":
        td, ed = np.where(th, td - tpd, td), np.where(eh, ed - epd, ed)
    nt = len(T_EDGES) + 2

    def tbin(pd, has):
        return np.where(has, np.searchsorted(T_EDGES, pd, side="right") + 1, 0)
    total = 0.0
    for c, j in fit["partners"].items():
        tc, ec = own_ctx(tp[:, [c]]), own_ctx(ep[:, [c]])
        n_ctx = len(CTX_EDGES) + 1
        if j is not None:
            tc, ec = tc * 5 + xc_bin(td[:, [j]], False), ec * 5 + xc_bin(ed[:, [j]], False)
            n_ctx *= 5
        if mode == "ctx":
            tc, ec = tc * nt + tbin(tpd[:, [c]], th[:, [c]]), ec * nt + tbin(epd[:, [c]], eh[:, [c]])
            n_ctx *= nt
        t = Tables(ti[:, [c]], td[:, [c]], tc, n_ctx)
        total += t.bits(ei[:, [c]], ed[:, [c]], ec)
        if j is not None:                                   # intra conditioned on the partner, as XC
            total -= Tables._bits(t.intra[0], ei[:, c])
            tb, eb = xc_bin(ti[:, j], True), xc_bin(ei[:, j], True)
            for b in range(4):
                tab = Tables._fit(ti[tb == b, c]) if (tb == b).any() else Tables._fit(ti[:, c])
                total += Tables._bits(tab, ei[eb == b, c])
    return total / sum(len(q) for q in test_q)


def evaluate(train_q, test_q, ms_pairs, lp: bool, lp_ctx: bool) -> float:
    """Bits per frame of the scores on the test people."""
    def prep(qruns):
        qruns = [mid_side(q, ms_pairs) for q in qruns] if ms_pairs else qruns
        return split(qruns)

    ti, td, tp = prep(train_q)
    ei, ed, ep = prep(test_q)
    tctx, ectx = own_ctx(tp), own_ctx(ep)
    n_ctx = len(CTX_EDGES) + 1
    if lp:
        pred = Predictor(ti, td)
        ti, _ = Predictor.residual(ti, pred.intra)
        td, tpred = Predictor.residual(td, pred.delta)
        ei, _ = Predictor.residual(ei, pred.intra)
        ed, epred = Predictor.residual(ed, pred.delta)
        if lp_ctx:
            nb = len(PRED_EDGES) + 1
            tctx = tctx * nb + np.searchsorted(PRED_EDGES, np.abs(tpred), side="right")
            ectx = ectx * nb + np.searchsorted(PRED_EDGES, np.abs(epred), side="right")
            n_ctx *= nb
    tables = Tables(ti, td, tctx, n_ctx)
    frames = sum(len(q) for q in test_q)
    return tables.bits(ei, ed, ectx) / frames


# ── pose ─────────────────────────────────────────────────────────────────────

def pose_bits(train_p, test_p, steps: np.ndarray, channels=range(6)) -> float:
    """Bits per frame of the pose: intra, first delta, then the error of the linear prediction 2a - b."""
    def syms(runs):
        out = {0: [], 1: [], 2: []}
        for r in runs:
            q = np.rint(r[:, list(channels)] / steps[list(channels)]).astype(np.int64)
            pos = np.arange(len(q)) % BUNDLE
            out[0].append(q[pos == 0])
            k1 = np.flatnonzero(pos == 1)
            out[1].append(q[k1] - q[k1 - 1])
            k2 = np.flatnonzero(pos == 2)
            out[2].append(q[k2] - (2 * q[k2 - 1] - q[k2 - 2]))
        return {k: np.concatenate(v) for k, v in out.items()}

    tr, te = syms(train_p), syms(test_p)
    total = 0.0
    for k in (0, 1, 2):
        for d in range(tr[k].shape[1]):
            t = Tables._fit(tr[k][:, d])
            total += Tables._bits(t, te[k][:, d])
    return total / sum(len(r) for r in test_p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "transform_coding" / "lossless.json"))
    args = ap.parse_args(argv)
    from semface.code.packet import POSE_STEPS

    train_b, train_p = load_runs(args.train)
    test_b, test_p = load_runs(args.test)
    res = {"frames": {"train": int(sum(map(len, train_b))), "test": int(sum(map(len, test_b)))}}
    for bits_name, levels in (("8bit", 255), ("6bit", 63)):
        tq = [np.rint(b * levels).astype(np.int64) for b in train_b]
        eq = [np.rint(b * levels).astype(np.int64) for b in test_b]
        pairs = choose_pairs(tq)
        r = {"ms_pairs": len(pairs)}
        for name, ms, lp, ctx in (("S0", False, False, False), ("MS", True, False, False), ("LP", False, True, False),
                                  ("LPctx", False, True, True)):
            r[name] = round(evaluate(tq, eq, pairs if ms else [], lp, ctx), 2)
            print(f"{bits_name} {name}: {r[name]} bits/frame ({100 * (1 - r[name] / r['S0']):.1f} % saved)", flush=True)
        for name, ms in (("XC", False), ("MS+XC", True)):
            bits, used = evaluate_xc(tq, eq, pairs if ms else [])
            r[name], r[name + "_partners"] = round(bits, 2), used
            print(f"{bits_name} {name}: {r[name]} bits/frame ({100 * (1 - r[name] / r['S0']):.1f} % saved; "
                  f"{used} channels with a partner)", flush=True)
        for name, mode in (("MS+XC+Tctx", "ctx"), ("MS+XC+Tpred", "pred")):
            r[name] = round(evaluate_xct(tq, eq, pairs, mode), 2)
            print(f"{bits_name} {name}: {r[name]} bits/frame ({100 * (1 - r[name] / r['S0']):.1f} % saved)", flush=True)
        res[bits_name] = r
    steps = np.asarray(POSE_STEPS, np.float64)
    coarse = steps * np.array([10, 10, 10, 8, 8, 8])
    res["pose"] = {"today": round(pose_bits(train_p, test_p, steps), 2),
                   "angles_only_today_steps": round(pose_bits(train_p, test_p, steps, range(3)), 2),
                   "coarser_x10_angles_x8_position": round(pose_bits(train_p, test_p, coarse), 2),
                   "angles_only_0.1deg": round(pose_bits(train_p, test_p, coarse, range(3)), 2)}
    print("pose bits/frame:", json.dumps(res["pose"]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
