"""Distil GAGAvatar's StyleUNet refiner into the fast student (plan job T2).

    # laptop smoke test (RTX 2050 4 GB)
    python -m train.refiner.train --steps 300 --batch 2 --out weights/refiner/student_smoke.pt
    # server / Kaggle: see train/refiner/README.md

Data is made on the fly (train/refiner/data.py): random avatar x FLAME code x
head pose -> frozen GAGAvatar splat (student input) -> frozen StyleUNet
(target). Training: fp16 autocast + GradScaler (Turing has no bf16), AdamW,
linear warm-up then cosine decay, optional EMA weights.

Robust to session limits: a checkpoint (student, EMA, optimiser, scaler,
schedule, step) is written atomically every --ckpt-every steps and on
Ctrl-C or --max-hours; --resume continues from it. The data stream is seeded
by (seed, step), so a resumed run sees the same samples it would have.

Outputs, under --run-dir (default outputs/refiner/<name>):
  log.csv, samples/step_XXXXXX.png (splat RGB | teacher | student | |diff| x4),
  ckpt_last.pt, summary.json; and the inference weights at --out.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semface.render.fast_refiner import (PRESETS, FastRefiner, FastRefinerConfig,  # noqa: E402
                                         count_params, export_onnx, save_student)
from train.refiner.data import (PAIRS_DEFAULT, TRACKED_DIR, AvatarBank, DistillSource,  # noqa: E402
                                FlameSampler, ReplayBuffer, expand_refs, flame_rows_from_codes,
                                free_build_modules)
from train.refiner.losses import DistillLoss, psnr  # noqa: E402

CSV_FIELDS = ["step", "time_s", "lr", "loss", "l1", "ssim", "grad", "lpips", "psnr_batch",
              "data_ms", "train_ms", "vram_peak_mb", "skipped", "bad_samples",
              "val_psnr", "val_l1", "val_psnr_unseen", "val_l1_unseen", "id"]


def public_refs(specs: list[str]) -> list[str]:
    """Reference names safe to store in a checkpoint that may leave the
    laptop: the user's own clip is named, not pointed to."""
    neutral = ("hdtf/", "ffhq/", "liveportrait/", "fomm/", "extra_refs/")   # export_tracked names, no path
    return ["user clip (local only)" if "06.12.2026" in s else s if s.startswith(neutral)
            else Path(s.split("#")[0]).name for s in specs]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--refs", nargs="*", default=None,
                   help="reference images or clip.mp4#frame (default: s7, s42 and the user's clip frame 13, "
                        "whichever exist)")
    g.add_argument("--ref-dir", default=None, help="add every image under this folder (e.g. HDTF frames)")
    g.add_argument("--max-refs", type=int, default=0, help="random subset of --ref-dir (0 = all)")
    g.add_argument("--refs-from-tracked", nargs="+", default=None,
                   help="also use every tracking result (*.pt) in these folders; needs neither the images "
                        "nor the tracker (Kaggle). Pass a bare --refs to drop the laptop defaults")
    g.add_argument("--bank-size", type=int, default=0,
                   help="hold at most this many training avatars at a time (0 = all); the rest wait for "
                        "--rotate-every (thousands of FFHQ photos)")
    g.add_argument("--rotate-every", type=int, default=200, help="steps between bank rotations (--bank-size)")
    g.add_argument("--rotate-n", type=int, default=8, help="avatars swapped per rotation (--bank-size)")
    g.add_argument("--rescan-every", type=int, default=0,
                   help="steps between re-listing the --refs-from-tracked folders; new files join the bank "
                        "(below --bank-size) or its rotation pool (for exports still running; 0 = off)")
    g.add_argument("--pairs", default=str(PAIRS_DEFAULT), help="FLAME code pairs from tools/fit_map_synth.py")
    g.add_argument("--codes", nargs="*", default=None,
                   help="real code .npz files (globs ok), mapped to FLAME by the default map, added to the pairs")
    g.add_argument("--holdout-refs", nargs="*", default=None,
                   help="identities used only for validation (never trained on)")
    g.add_argument("--holdout-from-tracked", default=None,
                   help="also hold out every tracking result (*.pt) in this folder (export_tracked output)")
    g.add_argument("--val-holdout", type=int, default=4, help="validation samples per held-out identity set")
    g.add_argument("--tracked-dir", default=str(TRACKED_DIR), help="per-reference tracking cache")
    g.add_argument("--gs-device", choices=("cuda", "cpu"), default="cuda",
                   help="where avatars' Gaussians live (cpu for hundreds of references)")
    g.add_argument("--buffer", type=int, default=0, help="replay buffer size in samples (0 = all fresh)")
    g.add_argument("--fresh", type=int, default=0, help="new samples per step with --buffer (default batch/2)")
    g.add_argument("--buffer-device", choices=("cuda", "cpu"), default="cpu")
    g.add_argument("--teacher-chunk", type=int, default=2, help="teacher batch size (VRAM)")
    g.add_argument("--max-yaw", type=float, default=30.0)
    g.add_argument("--max-pitch", type=float, default=15.0)
    g.add_argument("--max-roll", type=float, default=8.0)
    g = ap.add_argument_group("model")
    g.add_argument("--preset", choices=sorted(PRESETS), default="base")
    g.add_argument("--widths", default=None, help="override, e.g. 32,64,96,128")
    g.add_argument("--enc-blocks", default=None, help="override, e.g. 1,1,1,2")
    g.add_argument("--dec-blocks", default=None, help="override, e.g. 1,1,1")
    g = ap.add_argument_group("optimisation")
    g.add_argument("--steps", type=int, default=100_000)
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--lr", type=float, default=5e-4)
    g.add_argument("--min-lr-frac", type=float, default=0.02, help="cosine floor as a fraction of --lr")
    g.add_argument("--warmup", type=int, default=0, help="warm-up steps (default min(1000, 5%% of --steps))")
    g.add_argument("--wd", type=float, default=1e-4)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--ema", type=float, default=0.999, help="EMA decay (0 = off)")
    g.add_argument("--w-l1", type=float, default=1.0)
    g.add_argument("--w-ssim", type=float, default=0.2)
    g.add_argument("--w-grad", type=float, default=0.5)
    g.add_argument("--w-lpips", type=float, default=0.1)
    g.add_argument("--w-id", type=float, default=0.0,
                   help="identity loss weight: 1 - ArcFace cosine to the teacher (train/refiner/identity.py)")
    g.add_argument("--id-model", default=None, help="ArcFace ONNX (default ~/.insightface/models/buffalo_l/w600k_r50.onnx)")
    g.add_argument("--perceptual", choices=("auto", "none", "lpips-vgg", "lpips-alex"), default="auto",
                   help="auto = LPIPS if its backbone is cached offline, else none")
    g = ap.add_argument_group("run")
    g.add_argument("--name", default="run", help="run name (run dir outputs/refiner/<name>)")
    g.add_argument("--run-dir", default=None, help="override the run dir (e.g. /kaggle/working/refiner)")
    g.add_argument("--out", default="weights/refiner/student.pt", help="inference weights (EMA if on)")
    g.add_argument("--onnx", action="store_true", help="also export <out>.onnx (opset 17) at the end")
    g.add_argument("--resume", nargs="?", const="auto", default=None,
                   help="continue from <run-dir>/ckpt_last.pt (or the given checkpoint)")
    g.add_argument("--init", default=None,
                   help="start from these weights only (training checkpoint or inference .pt): a fine-tune with "
                        "a fresh optimizer and schedule (--lr, --steps); ignored when --resume finds a checkpoint")
    g.add_argument("--max-hours", type=float, default=0.0, help="stop cleanly after this long (0 = no limit)")
    g.add_argument("--ckpt-every", type=int, default=500)
    g.add_argument("--export-minutes", type=float, default=0.0,
                   help="every this many minutes: write --out (EMA), validate, save a grid (0 = only at the end)")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--sample-every", type=int, default=500, help="validation + image grid")
    g.add_argument("--val", type=int, default=4, help="fixed validation samples (held-out codes)")
    g.add_argument("--grid-tile", type=int, default=384)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default="cuda")
    g.add_argument("--keep-build-modules", action="store_true",
                   help="keep DINOv2 etc. on the GPU (default: move to CPU after building avatars)")
    return ap.parse_args(argv)


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(v) for v in s.split(",") if v.strip())


def model_config(args: argparse.Namespace) -> FastRefinerConfig:
    base = PRESETS[args.preset].to_dict()
    for key, val in (("widths", args.widths), ("enc_blocks", args.enc_blocks), ("dec_blocks", args.dec_blocks)):
        if val is not None:
            base[key] = _ints(val)
    return FastRefinerConfig(**base)


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def lr_lambda(step: int, total: int, warmup: int, floor: float) -> float:
    """Linear warm-up, then cosine from 1 to ``floor``."""
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    # Short runs: ramp the decay up so the EMA is not dominated by the init.
    d = min(decay, (1 + step) / (10 + step))
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - d)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


def save_atomic(obj: Any, path: Path) -> None:
    """Write then rename, so a session killed mid-save keeps the old file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(model: torch.nn.Module, val: dict[str, Any], device: torch.device) -> tuple[float, float, list]:
    """-> (PSNR, L1) over the samples of the training identities, and the
    predictions. Samples of held-out identities (val["unseen"] True) are
    scored separately into val["scores"]."""
    model.eval()
    preds, groups = [], {False: ([], []), True: ([], [])}
    for x, y, unseen in zip(val["x"], val["y"], val["unseen"]):
        x, y = x[None].to(device), y[None].to(device).float()
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x).float().clamp(0, 1)
        groups[unseen][0].append(float(psnr(p, y)))
        groups[unseen][1].append(float((p - y).abs().mean()))
        preds.append(p[0].cpu())
    model.train()
    val["scores"] = {name: (float(np.mean(g[0])), float(np.mean(g[1]))) if g[0] else None
                     for name, g in (("seen", groups[False]), ("unseen", groups[True]))}
    seen = val["scores"]["seen"] or (float("nan"), float("nan"))
    return seen[0], seen[1], preds


def save_grid(path: Path, val: dict[str, torch.Tensor], preds: list, tile: int) -> None:
    """Rows: validation samples. Columns: splat RGB | teacher | student | |diff| x4."""
    from PIL import Image
    import torch.nn.functional as F
    rows = []
    for x, y, p in zip(val["x"], val["y"], preds):
        cols = [x[:3].float().clamp(0, 1), y.float(), p.float(), ((p.float() - y.float()).abs() * 4).clamp(0, 1)]
        row = torch.cat([F.interpolate(c[None], size=(tile, tile), mode="area")[0] for c in cols], 2)
        rows.append(row)
    img = (torch.cat(rows, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (GAGAvatar's rasterizer is a CUDA op)")
    torch.backends.cudnn.benchmark = True
    run_dir = _abs(args.run_dir) if args.run_dir else REPO_ROOT / "outputs" / "refiner" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = _abs(args.out)
    ckpt_path = run_dir / "ckpt_last.pt"
    print(f"run dir {run_dir}")

    # ── teacher, avatars, data ────────────────────────────────────────────────
    from semface.render.gagavatar import GAGAvatarConfig, GAGAvatarRenderer
    renderer = GAGAvatarRenderer(GAGAvatarConfig(device=args.device, fp16=True, track_cache=None,
                                                 keep_tracker=True))
    renderer.load()
    refs = expand_refs(args.refs, args.ref_dir, args.max_refs, args.seed,
                       [_abs(f) for f in args.refs_from_tracked] if args.refs_from_tracked else None)
    rotating = 0 < args.bank_size < len(refs)
    rescan = bool(args.rescan_every and args.refs_from_tracked)
    print(f"building {min(len(refs), args.bank_size) if rotating else len(refs)} avatars"
          + (f" of {len(refs)} (rotating {args.rotate_n} every {args.rotate_every} steps)" if rotating else "")
          + (f"; new files in the tracked folders join every {args.rescan_every} steps" if rescan else ""))
    bank = AvatarBank(renderer, refs, tracked_dir=_abs(args.tracked_dir),
                      gs_device="cpu" if args.gs_device == "cpu" else None,
                      capacity=args.bank_size if (rotating or rescan) else 0, seed=args.seed)
    holdout = None
    if args.holdout_refs or args.holdout_from_tracked:
        held = expand_refs(args.holdout_refs or [], None, 0, 0,
                           _abs(args.holdout_from_tracked) if args.holdout_from_tracked else None)
        print(f"building {len(held)} held-out avatars (validation only)")
        holdout = AvatarBank(renderer, held, tracked_dir=_abs(args.tracked_dir))
    renderer._tracker = None                       # the tracker is only needed for new references
    if not args.keep_build_modules and not bank.pool and not rescan:   # rotating builds avatars all along
        free_build_modules(renderer)
    extra = None
    if args.codes:
        import glob
        files = sorted({f for g in args.codes for f in glob.glob(str(_abs(g)))})
        extra = flame_rows_from_codes(files)
        print(f"{len(extra['expression'])} FLAME rows from {len(files)} real code files (default map)")
    sampler = FlameSampler(_abs(args.pairs), max_yaw=args.max_yaw, max_pitch=args.max_pitch,
                           max_roll=args.max_roll, extra=extra)
    source = DistillSource(renderer, bank, sampler, teacher_chunk=args.teacher_chunk)
    fresh = args.fresh or max(1, args.batch // 2)
    stream = ReplayBuffer(source, args.buffer, fresh, args.buffer_device)

    # fixed validation set: held-out codes on the training avatars in turn,
    # then held-out codes on the held-out identities
    vrng = np.random.default_rng(10_000 + args.seed)
    val: dict[str, Any] = {"x": [], "y": [], "unseen": []}
    for src, n, unseen in ((source, args.val, False),
                           (DistillSource(renderer, holdout, sampler, args.teacher_chunk) if holdout else None,
                            args.val_holdout, True)):
        for k in range(n if src is not None else 0):
            x, y = src.batch(1, vrng, split="val", avatar_index=k % len(src.bank))
            val["x"].append(x[0].cpu())
            val["y"].append(y[0].cpu())
            val["unseen"].append(unseen)

    # ── student and optimiser ─────────────────────────────────────────────────
    cfg = model_config(args)
    student = FastRefiner(cfg).to(device)
    ema = copy.deepcopy(student).eval() if args.ema > 0 else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.wd)
    warmup = args.warmup or min(1000, max(1, args.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.steps, warmup, args.min_lr_frac))
    scaler = torch.amp.GradScaler("cuda")
    crit = DistillLoss(args.w_l1, args.w_ssim, args.w_grad, args.w_lpips, args.perceptual,
                       w_id=args.w_id, id_model=args.id_model).to(device)
    print(f"student {args.preset}: {count_params(student) / 1e6:.3f} M params, config {cfg.to_dict()}")
    print(f"loss: l1 {args.w_l1} + ssim {args.w_ssim} + grad {args.w_grad} + perceptual "
          f"{crit.perceptual}{f' x {args.w_lpips}' if crit.lpips is not None else ''}"
          + (f" + identity x {args.w_id}" if crit.identity is not None else ""))

    step = 0
    if args.resume:
        rp = ckpt_path if args.resume == "auto" else _abs(args.resume)
        if rp.is_file():
            ck = torch.load(rp, map_location="cpu", weights_only=False)
            if FastRefinerConfig(**ck["config"]) != cfg:
                raise SystemExit(f"{rp} has a different architecture: {ck['config']}")
            student.load_state_dict(ck["model"])
            if ema is not None and ck.get("ema") is not None:
                ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            step = int(ck["step"])
            print(f"resumed from {rp} at step {step}")
        else:
            print(f"no checkpoint at {rp}; starting fresh")
    if args.init and step == 0:
        ck = torch.load(_abs(args.init), map_location="cpu", weights_only=False)
        if FastRefinerConfig(**ck["config"]) != cfg:
            raise SystemExit(f"{args.init} has a different architecture: {ck['config']}")
        # a training checkpoint's EMA weights are what was exported; an inference .pt holds only those
        weights = ck.get("ema") or ck["model"]
        student.load_state_dict(weights)
        if ema is not None:
            ema.load_state_dict(weights)
        print(f"initialised from {args.init} ({'EMA' if ck.get('ema') else 'model'} weights; fresh optimizer)")

    def checkpoint() -> None:
        save_atomic({"format": "semface-fast-refiner-train-v1", "config": cfg.to_dict(), "step": step,
                     "model": student.state_dict(), "ema": ema.state_dict() if ema is not None else None,
                     "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                     "args": vars(args)}, ckpt_path)

    csv_path = run_dir / "log.csv"
    new_csv = not csv_path.is_file() or step == 0
    csv_file = open(csv_path, "w" if new_csv else "a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    if new_csv:
        writer.writeheader()

    stop = {"flag": False}

    def on_signal(signum, frame) -> None:   # noqa: ARG001
        print("\nstop requested: finishing this step, then saving")
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)   # Kaggle / SLURM send SIGTERM before killing

    # ── loop ──────────────────────────────────────────────────────────────────
    student.train()
    torch.cuda.reset_peak_memory_stats()
    acc: dict[str, list[float]] = {}
    t_data = t_train = 0.0
    n_acc = 0
    first_step = step
    n_skipped = 0
    val_hist: list[tuple] = []
    reason = "done"
    t_export = time.time()
    meta_base = {"preset": args.preset, "ema": ema is not None, "refs": public_refs([e.spec for e in bank.entries]),
                 "holdout_refs": public_refs([e.spec for e in holdout.entries]) if holdout else [],
                 "perceptual": crit.perceptual, **({"w_id": args.w_id} if args.w_id > 0 else {})}
    while step < args.steps:
        if stop["flag"]:
            reason = "interrupted"
            break
        if args.max_hours and time.time() - t_start > args.max_hours * 3600:
            reason = f"max-hours {args.max_hours}"
            break
        rng = np.random.default_rng([args.seed, step])
        t0 = time.perf_counter()
        if rescan and step % args.rescan_every == 0 and step > 0:
            found = expand_refs([], None, 0, 0, [_abs(f) for f in args.refs_from_tracked])
            n_new = bank.add(found)
            if n_new:
                print(f"step {step}: {n_new} new references ({len(bank)} held, {len(bank.pool)} waiting)", flush=True)
        if bank.pool and step % args.rotate_every == 0 and step > 0:
            bank.rotate(np.random.default_rng([args.seed, step, 1]), args.rotate_n)
        x, y = stream.next(args.batch, rng)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            pred = student(x)
        loss, terms = crit(pred, y)
        finite = bool(torch.isfinite(loss))
        if finite:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema_update(ema, student, args.ema, step)
        else:                    # never let a bad batch reach the weights or the loss scale
            n_skipped += 1
        sched.step()
        terms["loss"] = loss.detach()
        terms["psnr_batch"] = psnr(pred.detach().clamp(0, 1), y)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        step += 1
        t_data += t1 - t0
        t_train += t2 - t1
        n_acc += 1
        if finite:
            for k, v in terms.items():
                acc.setdefault(k, []).append(float(v))

        row: Optional[dict[str, Any]] = None
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "time_s": round(time.time() - t_start, 1), "lr": f"{sched.get_last_lr()[0]:.3e}",
                   "data_ms": round(t_data / n_acc * 1000, 1), "train_ms": round(t_train / n_acc * 1000, 1),
                   "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
            row.update({k: round(float(np.mean(v)), 5) for k, v in acc.items()})
            row.update(skipped=n_skipped, bad_samples=sum(source.n_bad.values()))
            print(f"step {step:6d}  loss {row.get('loss', float('nan')):.4f}  l1 {row.get('l1', float('nan')):.4f}  "
                  + (f"id {row['id']:.4f}  " if "id" in row else "") +
                  f"psnr {row.get('psnr_batch', float('nan')):.2f} dB  lr {row['lr']}  data {row['data_ms']:.0f} ms  "
                  f"train {row['train_ms']:.0f} ms  vram {row['vram_peak_mb']} MB  "
                  f"skipped {n_skipped}  bad samples {source.n_bad}"
                  + (f"  avatars seen {len(bank.seen)}" if bank.pool else ""), flush=True)
            acc, t_data, t_train, n_acc = {}, 0.0, 0.0, 0
        export_due = args.export_minutes > 0 and time.time() - t_export >= args.export_minutes * 60
        if step % args.sample_every == 0 or step == args.steps or export_due:
            model_v = ema if ema is not None else student
            vp, vl, preds = validate(model_v, val, device)
            un = val["scores"]["unseen"]
            val_hist.append((step, vp, vl, un[0] if un else None))
            save_grid(run_dir / "samples" / f"step_{step:06d}.png", val, preds, args.grid_tile)
            print(f"  val ({'EMA' if ema is not None else 'raw'}, held-out codes): seen identities PSNR {vp:.2f} dB, "
                  f"L1 {vl:.4f}" + (f"; unseen identity PSNR {un[0]:.2f} dB, L1 {un[1]:.4f}" if un else ""),
                  flush=True)
            row = row or {"step": step, "time_s": round(time.time() - t_start, 1)}
            row.update(val_psnr=round(vp, 3), val_l1=round(vl, 5))
            if un:
                row.update(val_psnr_unseen=round(un[0], 3), val_l1_unseen=round(un[1], 5))
            if export_due:
                t_export = time.time()
                save_student(out_path, model_v, {**meta_base, "step": step, "val": val["scores"]})
                with open(run_dir / "evals.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, "time": time.strftime("%Y-%m-%d %H:%M"),
                                        "val": val["scores"], "out": str(out_path)}) + "\n")
                print(f"  exported {out_path} at step {step}", flush=True)
        if row is not None:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            csv_file.flush()
        if step % args.ckpt_every == 0:
            checkpoint()

    # ── finish: checkpoint, inference weights, summary ────────────────────────
    checkpoint()
    csv_file.close()
    final = ema if ema is not None else student
    vp, vl, preds = validate(final, val, device)
    save_grid(run_dir / "samples" / f"final_step_{step:06d}.png", val, preds, 512)
    meta = {**meta_base, "step": step, "val_psnr": vp, "val_l1": vl, "val": val["scores"]}
    save_student(out_path, final, meta)
    onnx_path = None
    if args.onnx:
        onnx_path = export_onnx(copy.deepcopy(final).float(), out_path.with_suffix(".onnx"))
    summary = {"reason": reason, "steps_this_session": step - first_step, "step": step,
               "wall_s": round(time.time() - t_start, 1), "val_psnr": vp, "val_l1": vl, "val": val["scores"],
               "val_history": val_hist, "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
               "params": count_params(final), "config": cfg.to_dict(), "out": str(out_path),
               "onnx": str(onnx_path) if onnx_path else None, "n_avatars": len(bank.seen) if bank.pool else len(bank), "refs": meta["refs"],
               "skipped_refs": bank.skipped, "args": vars(args)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{reason} at step {step}: val PSNR {vp:.2f} dB, L1 {vl:.4f}; wrote {out_path}"
          + (f" and {onnx_path}" if onnx_path else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
