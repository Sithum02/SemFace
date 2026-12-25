"""Idea A: transform coding of the 52 expression scores before entropy coding.

Today each score is quantised on its own (8 bits: step 1/255) and coded with frozen tables (intra for the
first code of a 3-code bundle, the change from the previous code for the other two, the change's table
picked by the previous value). The scores are strongly correlated (left/right pairs, mouth channels that
move together), so a Karhunen-Loeve transform (KLT, the eigenvectors of their covariance) first should
pack the same information into fewer, independent coefficients. With uniform quantisation and entropy
coding, low-variance coefficients quantise to zero and cost almost nothing: the classic reverse
water-filling of rate-distortion theory.

Both schemes are measured the same way: the cross-entropy, on held-out people, of their integer symbols
under frozen tables fitted on the training people (what an arithmetic coder with those tables spends,
within ~1 %), with the same bundle structure (intra, then deltas) and the same context rule. Distortion
is the mean squared error of the reconstructed scores (clipped to 0..1), so points are compared at equal
distortion: the 8-bit and 6-bit scalar schemes' own MSE.

    python tools/transform_coding.py --train <hdtf>/train/*.npz --test <hdtf>/test_dirs/*/codes.npz \
        --out outputs/transform_coding
Writes summary.json (rate-distortion points, KLT spectrum, the matched-distortion comparison) and
klt.npz (mean, basis, eigenvalues). CPU only.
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

BUNDLE = 3
CTX_EDGES = np.array([1, 8, 32, 128])        # |previous symbol| bins: 0, 1-7, 8-31, 32-127, 128+ (as static_coder)
SMOOTH = 0.05                                # add-this pseudo-count to every symbol in a table's support
ESC_BITS_PER_OCTAVE = 2.0                    # escape: Exp-Golomb-like cost beyond the support


def calibrated_runs(path: str, min_len: int = BUNDLE) -> list[np.ndarray]:
    """A code file -> its face runs (consecutive face frames) of neutral-calibrated scores, as the app sends."""
    from semface.code.calibration import NeutralCalibration, neutral_frames
    from semface.code.sequence import load_npz
    a = load_npz(path)
    face = np.asarray(a.face, bool)
    if not face.any():
        return []
    cal = NeutralCalibration.from_frames(a.blend[neutral_frames(a.pose, a.blend, face)])
    blend = cal.apply(a.blend)
    runs, start = [], None
    for i, f in enumerate(np.append(face, False)):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                runs.append(blend[start:i])
            start = None
    return runs


def symbols(runs: list[np.ndarray], to_int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """-> (intra symbols (n_i, D), delta symbols (n_d, D), delta contexts (n_d, D), quantised runs).
    Bundles of 3 at phase 0 of every run: code 0 intra, codes 1-2 the change from the code before."""
    intra, delta, ctx, qruns = [], [], [], []
    for r in runs:
        q = to_int(r)                                       # (T, D) integers
        qruns.append(q)
        pos = np.arange(len(q)) % BUNDLE
        intra.append(q[pos == 0])
        k = np.flatnonzero(pos != 0)
        delta.append(q[k] - q[k - 1])
        ctx.append(np.searchsorted(CTX_EDGES, np.abs(q[k - 1]), side="right"))
    return np.concatenate(intra), np.concatenate(delta), np.concatenate(ctx), qruns


class Tables:
    """Frozen per-dimension (and per-context, for deltas) symbol distributions."""

    def __init__(self, intra: np.ndarray, delta: np.ndarray, ctx: np.ndarray, n_ctx: int = len(CTX_EDGES) + 1):
        self.intra = [self._fit(intra[:, d]) for d in range(intra.shape[1])]
        self.delta = [[self._fit(delta[ctx[:, d] == c, d]) for c in range(n_ctx)] for d in range(delta.shape[1])]

    @staticmethod
    def _fit(v: np.ndarray) -> tuple[int, int, np.ndarray]:
        if v.size == 0:
            return 0, 0, np.array([1.0])
        lo, hi = int(v.min()), int(v.max())
        counts = np.bincount(v - lo, minlength=hi - lo + 1).astype(np.float64) + SMOOTH
        p = counts / (counts.sum() + 1.0)                   # 1 pseudo-count left for the escape
        return lo, hi, p

    @staticmethod
    def _bits(table, v: np.ndarray) -> float:
        lo, hi, p = table
        if v.size == 0:
            return 0.0
        inside = (v >= lo) & (v <= hi)
        bits = -np.log2(p[v[inside] - lo]).sum()
        esc_p = max(1e-12, 1.0 - p.sum())
        out = v[~inside]
        if out.size:
            dist = np.maximum(np.maximum(lo - out, out - hi), 1)
            bits += out.size * -np.log2(esc_p) + (ESC_BITS_PER_OCTAVE * np.log2(dist + 1) + 1).sum()
        return float(bits)

    def bits(self, intra: np.ndarray, delta: np.ndarray, ctx: np.ndarray) -> float:
        total = sum(self._bits(self.intra[d], intra[:, d]) for d in range(intra.shape[1]))
        for d in range(delta.shape[1]):
            for c, t in enumerate(self.delta[d]):
                total += self._bits(t, delta[ctx[:, d] == c, d])
        return total


class Scalar:
    """Today's scheme: every score on its own, step `step` (1/255 = 8 bits)."""

    def __init__(self, step: float):
        self.step = step

    def to_int(self, x):
        return np.rint(x / self.step).astype(np.int64)

    def recon(self, q):
        return np.clip(q * self.step, 0.0, 1.0)


class KLT:
    """Karhunen-Loeve transform fitted on the training scores, then a uniform step on every coefficient
    (the basis is orthonormal, so the step sets the error the same way in both domains)."""

    def __init__(self, mean: np.ndarray, basis: np.ndarray, step: float, keep: int | None = None):
        self.mean, self.basis, self.step = mean, basis, step
        self.keep = basis.shape[1] if keep is None else keep

    def to_int(self, x):
        y = (x - self.mean) @ self.basis[:, :self.keep]
        return np.rint(y / self.step).astype(np.int64)

    def recon(self, q):
        return np.clip(self.mean + (q * self.step) @ self.basis[:, :self.keep].T, 0.0, 1.0)


def evaluate(scheme, train_runs, test_runs) -> dict:
    ti, td, tc, _ = symbols(train_runs, scheme.to_int)
    tables = Tables(ti, td, tc)
    ei, ed, ec, qruns = symbols(test_runs, scheme.to_int)
    frames = sum(len(r) for r in test_runs)
    bits = tables.bits(ei, ed, ec) / frames
    err = np.concatenate([scheme.recon(q) - r for q, r in zip(qruns, test_runs)])
    mse = float(np.mean(err ** 2))
    return {"bits_per_frame": round(bits, 2), "bytes_per_frame": round(bits / 8, 2), "mse": mse,
            "psnr_db": round(10 * np.log10(1.0 / max(mse, 1e-20)), 2), "max_abs_err": round(float(np.abs(err).max()), 4)}


def matched_step(make, target_mse: float, train_runs, lo=1e-4, hi=0.2, iters=18) -> float:
    """The KLT step whose test MSE equals `target_mse` (bisection on a log scale; MSE grows with the step)."""
    sample = train_runs[: max(1, len(train_runs) // 4)]
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        err = np.concatenate([make(mid).recon(make(mid).to_int(r)) - r for r in sample])
        if float(np.mean(err ** 2)) > target_mse:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "transform_coding"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def load(paths):
        runs = []
        for p in sorted({q for g in paths for q in glob.glob(g)}):
            runs += calibrated_runs(p)
        return runs

    train, test = load(args.train), load(args.test)
    print(f"train {len(train)} runs / {sum(map(len, train))} frames; test {len(test)} runs / {sum(map(len, test))} frames",
          flush=True)
    X = np.concatenate(train).astype(np.float64)
    mean = X.mean(0)
    cov = np.cov(X - mean, rowvar=False)
    eig, basis = np.linalg.eigh(cov)
    order = np.argsort(eig)[::-1]
    eig, basis = eig[order], basis[:, order]
    np.savez(out / "klt.npz", mean=mean.astype(np.float32), basis=basis.astype(np.float32), eig=eig.astype(np.float32))
    energy = np.cumsum(eig) / eig.sum()
    spectrum = {"components_for_90pct": int(np.searchsorted(energy, 0.90) + 1),
                "components_for_99pct": int(np.searchsorted(energy, 0.99) + 1),
                "components_for_99_9pct": int(np.searchsorted(energy, 0.999) + 1),
                "eig_top10": [round(float(e), 6) for e in eig[:10]],
                "coding_gain_db": round(float(10 * np.log10(np.mean(np.diag(cov)) / np.exp(np.mean(np.log(np.maximum(eig, 1e-12)))))), 2)}
    print("spectrum:", json.dumps(spectrum), flush=True)

    summary = {"spectrum": spectrum, "scalar": {}, "klt_matched": {}, "rd": {"scalar": [], "klt": []}}
    for name, step in (("8bit", 1 / 255), ("6bit", 1 / 63)):
        s = evaluate(Scalar(step), train, test)
        summary["scalar"][name] = s
        kstep = matched_step(lambda st: KLT(mean, basis, st), s["mse"], train)
        k = evaluate(KLT(mean, basis, kstep), train, test)
        k["step"] = round(kstep, 6)
        k["saving_pct"] = round(100 * (1 - k["bits_per_frame"] / s["bits_per_frame"]), 1)
        summary["klt_matched"][name] = k
        print(f"{name}: scalar {s}\n      klt   {k}", flush=True)
    for step in np.geomspace(1 / 1023, 1 / 15, 9):
        summary["rd"]["scalar"].append({"step": float(step), **evaluate(Scalar(step), train, test)})
        summary["rd"]["klt"].append({"step": float(step), **evaluate(KLT(mean, basis, step), train, test)})
        print(f"step {step:.5f}: scalar {summary['rd']['scalar'][-1]['bits_per_frame']} b  klt "
              f"{summary['rd']['klt'][-1]['bits_per_frame']} b  (psnr {summary['rd']['scalar'][-1]['psnr_db']} / "
              f"{summary['rd']['klt'][-1]['psnr_db']} dB)", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
