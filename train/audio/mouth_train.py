"""Train SemFace's audio -> mouth model (semface/server/mouth_net.py) on HDTF train, select on HDTF val.

Targets are what a sender's webcam would send for the same frames: the tracked (One-Euro smoothed) blendshapes
relative to the clip's neutral face, clip((b - n) / (1 - n), 0, 1), on the 22 MOUTH_ARTICULATION channels at 25 fps.
Frames without a face are left out of the loss. Every training sample is one streaming window exactly as the relay's
driver builds it (mouth_net.py: 1.6 s before a 0.4 s chunk, the chunk, 0.2 s after); a quarter of them have a
shorter past and some a shorter future, silenced, as at the start and end of a clause. The encoder is frozen; the
head learns a weighted mix of its layers. Loss: L1 on per-channel z-scores plus L1 on their frame-to-frame change.

    python -m train.audio.mouth_train          # the installed v2: mHuBERT-147, sped-up copies 1.15x/1.3x, dropout 0.3

Writes <out>/best.pt (best val score), <out>/last.pt, <out>/log.jsonl. L1 regression is damped (it predicts a
cautious middle where people differ in amplitude), so then fit a per-channel output gain on the val people and test:
    python -m train.audio.mouth_train calibrate --ckpt <out>/best.pt --out <out>/best_cal.pt
    python -m train.audio.mouth_eval --drivers a2m --a2m <out>/best_cal.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.server import mouth_net as mn  # noqa: E402
from train.audio.mouth_eval import GROUPS, PREP, pearson, sent_mouth, test_clips  # noqa: E402


def calibrated_targets(z) -> np.ndarray:
    """(T, 22) webcam-code mouth: smoothed blendshapes relative to the clip's neutral face."""
    return sent_mouth(z)


def face_mask(z) -> np.ndarray:
    from semface.code import FLAG_NO_FACE
    ok = (z["flags"] & FLAG_NO_FACE) == 0
    return ok & np.isfinite(z["blend"]).all(1)


def _stretched(args):
    """(int16 audio played `speed` times faster, pitch kept, as the relay's speed-up does; source frame per frame)."""
    w, speed, n = args
    from semface.server.audio import _stretch
    y = _stretch(w.astype(np.float32) / 32768.0, speed)
    src = np.minimum(np.round(np.arange(min(int(n / speed), len(y) // mn.FRAME)) * speed).astype(int), n - 1)
    return np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16), src


class Clips:
    """All clips of a split in memory: int16 audio at 16 kHz, (T, 22) targets, (T,) mask. With `speeds`, each clip
    also comes sped up (phase vocoder, as the relay's catch-up plays translated speech), its frames mapped onto the
    faster timeline; `speed[i]` says which."""

    def __init__(self, clip_dirs: list[Path], speeds: tuple[float, ...] = (1.0,), workers: int = 8):
        import soundfile as sf
        self.names, self.audio, self.y, self.mask, self.speed = [], [], [], [], []
        for c in clip_dirs:
            z = np.load(c / "codes.npz", allow_pickle=True)
            w, sr = sf.read(str(c / "audio16k.wav"), dtype="int16")
            if sr != mn.SR:
                raise ValueError(f"{c}: audio at {sr} Hz")
            w = w if w.ndim == 1 else w[:, 0]
            n = min(len(z["blend"]), len(w) // mn.FRAME)
            if n < mn.CHUNK_FRAMES:
                continue
            self.names.append(c.name)
            self.audio.append(w)
            self.y.append(calibrated_targets(z)[:n])
            self.mask.append(face_mask(z)[:n])
            self.speed.append(1.0)
        base = len(self.names)
        for sp in (s for s in speeds if s != 1.0):
            from multiprocessing import Pool
            with Pool(workers) as pool:
                done = pool.map(_stretched, [(self.audio[i], sp, len(self.y[i])) for i in range(base)])
            for i, (w, src) in enumerate(done):
                self.names.append(f"{self.names[i]}@{sp:g}")
                self.audio.append(w)
                self.y.append(self.y[i][src])
                self.mask.append(self.mask[i][src])
                self.speed.append(sp)
        self.speed = np.array(self.speed)
        self.frames = np.array([len(y) for y in self.y])

    def window(self, i: int, f: int, left: int = mn.LEFT, right: int = mn.RIGHT) -> np.ndarray:
        """The streaming window for the chunk starting at frame f of clip i, with `left`/`right` samples of real
        audio around it (the rest silence)."""
        w = np.zeros(mn.WINDOW, np.float32)
        s = f * mn.FRAME
        a, b = s - left, s + mn.CHUNK + right
        lo, hi = max(a, 0), min(b, len(self.audio[i]))
        off = mn.LEFT - left
        w[off + lo - a:off + hi - a] = self.audio[i][lo:hi].astype(np.float32) / 32768.0
        return w


def channel_stats(train: Clips) -> tuple[np.ndarray, np.ndarray]:
    y = np.concatenate([y[m] for y, m in zip(train.y, train.mask)])
    return y.mean(0).astype(np.float32), np.maximum(y.std(0), 0.02).astype(np.float32)


def batch(clips: Clips, rng: np.random.Generator, n: int, p_short_left=0.25, p_short_right=0.15, p_noise=0.3):
    weights = np.maximum(clips.frames - mn.CHUNK_FRAMES, 1).astype(np.float64)
    ci = rng.choice(len(clips.frames), n, p=weights / weights.sum())
    xs, ys, ms = [], [], []
    for i in ci:
        f = int(rng.integers(0, clips.frames[i] - mn.CHUNK_FRAMES + 1))
        left = int(rng.integers(0, mn.LEFT + 1)) if rng.random() < p_short_left else mn.LEFT
        right = int(rng.integers(0, mn.RIGHT + 1)) if rng.random() < p_short_right else mn.RIGHT
        w = clips.window(i, f, left, right)
        if rng.random() < p_noise:  # a little background noise, 20-45 dB below the speech
            rms = float(np.sqrt(np.mean(w ** 2))) + 1e-6
            w = w + rng.standard_normal(w.size).astype(np.float32) * rms * 10 ** (-rng.uniform(20, 45) / 20)
        w *= 10 ** (rng.uniform(-10, 6) / 20)
        xs.append(w)
        ys.append(clips.y[i][f:f + mn.CHUNK_FRAMES])
        ms.append(clips.mask[i][f:f + mn.CHUNK_FRAMES])
    return np.stack(xs), np.stack(ys), np.stack(ms)


def predict_clip(net, clips: Clips, i: int, device: str, bs: int = 64, raw: bool = False) -> np.ndarray:
    """Every chunk of a clip with full context, as one long clause streamed through the relay: (T, 22)."""
    import torch
    n = clips.frames[i]
    starts = list(range(0, n, mn.CHUNK_FRAMES))
    out = np.zeros((len(starts) * mn.CHUNK_FRAMES, mn.N_OUT), np.float32)
    for k in range(0, len(starts), bs):
        x = np.stack([clips.window(i, f, right=min(mn.RIGHT, max(0, (n - f) * mn.FRAME - mn.CHUNK)))
                      for f in starts[k:k + bs]])
        with torch.no_grad():
            p = net.predict(torch.from_numpy(x).to(device), raw=raw).float().cpu().numpy()
        out[k * mn.CHUNK_FRAMES:(k + len(p)) * mn.CHUNK_FRAMES] = p.reshape(-1, mn.N_OUT)
    return out[:n]


def evaluate(net, clips: Clips, device: str, speed: float = 1.0) -> dict:
    from semface.code.channels import MOUTH_ARTICULATION
    idx = {c: i for i, c in enumerate(MOUTH_ARTICULATION)}
    per = []
    for i in np.flatnonzero(clips.speed == speed):
        p, g, m = predict_clip(net, clips, i, device), clips.y[i], clips.mask[i]
        p, g = p[m], g[m]
        r = {"mae": float(np.abs(p - g).mean())}
        for name, chans in GROUPS.items():
            rs = [pearson(p[:, idx[c]], g[:, idx[c]]) for c in chans if g[:, idx[c]].std() > 0.01]
            r[name] = float(np.nanmean(rs)) if rs and not np.all(np.isnan(rs)) else float("nan")
        per.append(r)
    res = {k: float(np.nanmean([r[k] for r in per])) for k in per[0]}
    res["score"] = float(np.nanmean([res[k] for k in GROUPS]))
    return res


def calibrate(argv: list[str]) -> None:
    """Output calibration on the val people: per channel, pivot = median of the raw predictions, gain = the
    least-squares slope cov / var (default) or the spread ratio std(target) / std(prediction), kept in
    [1, max_gain]; channels that barely move (target std < 0.01) keep 1. On HDTF test (10 Dec) slope gave the
    lowest error (RMSE 0.0552 -> 0.0540, jaw spread 0.78 -> 0.91 x the target's); std matching overshoots (1.29 x)."""
    ap = argparse.ArgumentParser(description=calibrate.__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-gain", type=float, default=10.0)
    ap.add_argument("--strength", type=float, default=1.0, help="1 = full match; 0.5 = halfway in log gain")
    ap.add_argument("--mode", choices=("std", "slope"), default="slope",
                    help="slope: least-squares slope cov/var, the gain that minimises the squared error (= r x the "
                         "std ratio); std: match the spread (variance matching)")
    args = ap.parse_args(argv)
    import torch
    from semface.code.channels import MOUTH_ARTICULATION
    net = mn.load_net(args.ckpt, args.device)
    val = Clips(test_clips(Path(args.prep), "val"))
    P = np.concatenate([predict_clip(net, val, i, args.device, raw=True)[val.mask[i]] for i in range(len(val.names))])
    G = np.concatenate([val.y[i][val.mask[i]] for i in range(len(val.names))])
    pivot = np.median(P, 0)
    if args.mode == "std":
        raw_gain = G.std(0) / np.maximum(P.std(0), 1e-4)
    else:
        raw_gain = ((P - P.mean(0)) * (G - G.mean(0))).mean(0) / np.maximum(P.var(0), 1e-8)
    gain = np.where(G.std(0) >= 0.01, np.clip(raw_gain, 1.0, args.max_gain), 1.0)
    gain = gain ** args.strength
    net.pivot.copy_(torch.from_numpy(pivot.astype(np.float32)))
    net.gain.copy_(torch.from_numpy(gain.astype(np.float32)))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    extra = {k: v for k, v in ck.items() if k not in ("encoder", "hparams", "head", "channels", "geometry")}
    extra["calibration"] = {"from": str(args.ckpt), "mode": args.mode, "strength": args.strength, "max_gain": args.max_gain,
                            "gain": {c: round(float(g), 3) for c, g in zip(MOUTH_ARTICULATION, gain)}}
    mn.save_net(net, args.out, **extra)
    for c, g, gs, ps in zip(MOUTH_ARTICULATION, gain, G.std(0), P.std(0)):
        print(f"{c:20s} target std {gs:.3f}  raw pred std {ps:.3f}  gain {g:.2f}", flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        return calibrate(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--encoder", default="utter-project/mHuBERT-147")
    ap.add_argument("--prep", default=str(PREP))
    ap.add_argument("--out", default="outputs/audio/a2m/mhubert_v2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--speeds", type=float, nargs="*", default=[1.0, 1.15, 1.3],
                    help="training copies played this much faster (e.g. 1 1.15 1.3); validation scores each, and the "
                         "checkpoint is selected on their mean")
    ap.add_argument("--vel", type=float, default=0.5, help="weight of the frame-to-frame change loss")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="clips per split (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prep = Path(args.prep)
    t0 = time.time()
    speeds = tuple(sorted(set([1.0, *args.speeds])))
    train = Clips(test_clips(prep, "train")[:args.limit or None], speeds)
    val = Clips(test_clips(prep, "val")[:args.limit or None], speeds)
    print(f"train {len(train.names)} clips / {train.frames.sum() / mn.FPS / 3600:.1f} h, val {len(val.names)} clips / "
          f"{val.frames.sum() / mn.FPS / 3600:.2f} h, loaded in {time.time() - t0:.0f} s", flush=True)
    mean, std = channel_stats(train)  # (the sped-up copies repeat the same frames: same statistics)

    net = mn.build_net(args.encoder, width=args.width, blocks=args.blocks, dropout=args.dropout).to(args.device)
    net.mean.copy_(torch.from_numpy(mean))
    net.std.copy_(torch.from_numpy(std))
    params = [p for n, p in net.named_parameters() if p.requires_grad]
    print(f"encoder {args.encoder} (frozen, input normalised: {net.normalize_input}), head "
          f"{sum(p.numel() for p in params) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps))))
    mean_t, std_t = net.mean, net.std
    best, log = -1e9, open(out / "log.jsonl", "a")
    net.train()
    t_step, run = time.time(), []
    for step in range(1, args.steps + 1):
        x, y, m = batch(train, rng, args.batch)
        x = torch.from_numpy(x).to(args.device)
        y = (torch.from_numpy(y).to(args.device) - mean_t) / std_t
        m = torch.from_numpy(m).to(args.device).float()
        p = net(x)
        loss_pos = ((p - y).abs().mean(-1) * m).sum() / m.sum().clamp(min=1)
        mv = m[:, 1:] * m[:, :-1]
        loss_vel = (((p[:, 1:] - p[:, :-1]) - (y[:, 1:] - y[:, :-1])).abs().mean(-1) * mv).sum() / mv.sum().clamp(min=1)
        loss = loss_pos + args.vel * loss_vel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run.append([loss_pos.item(), loss_vel.item()])
        if step % 100 == 0:
            a = np.mean(run, 0)
            print(f"step {step:6d}  l1 {a[0]:.4f}  vel {a[1]:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{(time.time() - t_step) / 100 * 1000:.0f} ms/step", flush=True)
            run, t_step = [], time.time()
        if step % args.eval_every == 0 or step == args.steps:
            net.eval()
            res = evaluate(net, val, args.device)
            for sp in speeds[1:]:
                r = evaluate(net, val, args.device, sp)
                res.update({f"{k}@{sp:g}": v for k, v in r.items()})
            res["select"] = float(np.mean([res["score"], *[res[f"score@{sp:g}"] for sp in speeds[1:]]]))
            net.train()
            res.update(step=step, layer_w=[round(float(v), 3) for v in torch.softmax(net.layer_w.detach(), 0)])
            log.write(json.dumps(res) + "\n")
            log.flush()
            print(f"val step {step}: score {res['score']:.4f}  jaw {res['jawOpen']:.4f}  mae {res['mae']:.4f}"
                  + "".join(f"  @{sp:g} score {res[f'score@{sp:g}']:.4f} jaw {res[f'jawOpen@{sp:g}']:.4f}"
                            for sp in speeds[1:]), flush=True)
            extra = dict(step=step, val=res, args=vars(args))
            mn.save_net(net, out / "last.pt", **extra)
            if res["select"] > best:
                best = res["select"]
                mn.save_net(net, out / "best.pt", **extra)
    print(f"done: best val score {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
