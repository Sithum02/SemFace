"""How much does Natural motion smooth a bad network? (no GPU, no renderer)

    python tools/eval_natural_motion.py --codes "outputs/codes_public/*.npz"

Real recorded motion (tracker codes of public clips) is sent at its own frame
rate in bundles of 3, through the bad-network simulator (20 % of the messages
lost, a 0.3-0.6 s stall every 2.5-5 s, then a burst), into a receiver that
draws at 60 fps 120 ms behind the sender (its jitter buffer). The same
arrivals are drawn twice: as received (Natural motion off) and through
NaturalMotion (on). Per frame we compare the head angle drawn with the one
before it and with the truth:

  jump p99 / max   frame-to-frame head rotation (deg): what makes video look broken
  jerky frames     frames whose step is > 3 deg more than the true motion's step
  frozen           share of frames drawn unchanged while the true head moved > 0.5 deg
  error            mean |drawn - truth| head angle (deg): what smoothing costs in accuracy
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

from semface.app.motion import NaturalMotion, NetworkSimulator  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402

DRAW_FPS = 60
DELAY_S = 0.12
BUNDLE = 3


def load(path: str) -> list:
    d = np.load(path)
    t = d["t_ms"].astype(np.int64)
    t = t - t[0]
    return [SemanticCode(int(t[i]), d["pose"][i], d["blend"][i], flags=int(d["flags"][i]))
            for i in range(len(t))]


def simulate(codes: list, seed: int, bad: bool) -> dict:
    """Arrival time of every code that arrives (s), through the simulator."""
    clock = [0.0]
    sim = NetworkSimulator(seed=seed, clock=lambda: clock[0]) if bad else None
    arrive = {}
    send_times = [c.t_ms / 1000.0 for c in codes]
    end = send_times[-1] + 1.0
    i, t = 0, 0.0
    while t < end:
        clock[0] = t
        out = []
        if i < len(codes) and send_times[min(len(codes) - 1, i + BUNDLE - 1)] <= t:
            msg = list(range(i, min(len(codes), i + BUNDLE)))
            i += BUNDLE
            out += sim.push(msg) if sim else [msg]
        if sim:
            out += sim.poll()
        for msg in out:
            for k in msg:
                arrive[k] = t + 0.04                      # + one-way latency
        t += 0.005
    return arrive


def draw(codes: list, arrive: dict, natural: bool, seed: int) -> tuple:
    nm = NaturalMotion(seed=seed) if natural else None
    t_end = codes[-1].t_ms / 1000.0
    drawn, truth = [], []
    current, drawn_code = None, None
    for k in range(int(t_end * DRAW_FPS)):
        now = k / DRAW_FPS + DELAY_S
        playhead = now - DELAY_S
        ahead = playhead + (nm.lag_ms / 1000 if nm else 0.0)
        # the newest code that has arrived and is due
        due = [j for j, a in arrive.items() if a <= now and codes[j].t_ms / 1000.0 <= ahead]
        fresh = False
        if due:
            j = max(due)
            if current is None or j > current:
                current, fresh = j, True
        tgt = codes[current] if current is not None else None
        if nm is not None:
            shown = nm.update(tgt, now, fresh=fresh, raw=tgt)
        else:
            shown = tgt if tgt is not None and not tgt.no_face else drawn_code
        if shown is None:
            continue
        drawn_code = shown
        ti = min(len(codes) - 1, int(np.searchsorted([c.t_ms for c in codes], playhead * 1000)))
        drawn.append(np.asarray(shown.pose[:3], np.float64))
        truth.append(np.asarray(codes[ti].pose[:3], np.float64))
    return np.array(drawn), np.array(truth)


def metrics(drawn: np.ndarray, truth: np.ndarray) -> dict:
    step = np.linalg.norm(np.diff(drawn, axis=0), axis=1)
    tstep = np.linalg.norm(np.diff(truth, axis=0), axis=1)
    return {"jump_p99": float(np.percentile(step, 99)), "jump_max": float(step.max()),
            "jerky_frames": int(np.sum(step > tstep + 3.0)),
            "frozen_pct": float(100 * np.mean((step < 1e-6) & (tstep > 0.5))),
            "error_deg": float(np.mean(np.linalg.norm(drawn - truth, axis=1)))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", default="outputs/codes_public/*.npz")
    ap.add_argument("--seeds", type=int, default=5, help="network realisations per clip")
    ap.add_argument("--out", default="outputs/natural_motion_eval.json")
    a = ap.parse_args(argv)
    files = sorted(glob.glob(a.codes))
    if not files:
        raise SystemExit(f"no codes in {a.codes}")
    rows = {}
    for cond in ("good network", "bad network"):
        for natural in (False, True):
            ms = []
            for f in files:
                codes = load(f)
                for seed in range(a.seeds):
                    arrive = simulate(codes, seed, bad=(cond == "bad network"))
                    ms.append(metrics(*draw(codes, arrive, natural, seed)))
            name = f"{cond}, natural motion {'on' if natural else 'off'}"
            rows[name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            rows[name]["jump_max"] = float(np.max([m["jump_max"] for m in ms]))
    print(f"{len(files)} clips x {a.seeds} network seeds, drawn at {DRAW_FPS} fps\n")
    print(f"{'':38} {'jump p99':>10} {'jump max':>10} {'jerky':>7} {'frozen':>8} {'error':>8}")
    for name, r in rows.items():
        print(f"{name:38} {r['jump_p99']:6.2f} deg {r['jump_max']:6.2f} deg {r['jerky_frames']:7.1f} "
              f"{r['frozen_pct']:7.1f}% {r['error_deg']:4.2f} deg")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
