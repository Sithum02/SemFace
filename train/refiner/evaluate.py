"""Evaluate a distilled refiner against the teacher (GAGAvatar's StyleUNet).

    python -m train.refiner.evaluate --student weights/refiner/student.pt \
        --refs D:/FYP/FOMM/img/s7.jpg D:/FYP/LivePortrait-encodec/assets/examples/source/s5.jpg --n 24

For each reference: n samples with *held-out* codes (the val split of the
pairs file, which training never draws) and random head poses. Reports, per
avatar and overall, the student vs the teacher: PSNR, L1, SSIM, and LPIPS
when its backbone is cached offline. "splat" rows score the splat's own RGB
(channels 0-2, i.e. no refiner at all) against the teacher as a floor.
Writes <out>.json and a grid <out>.png (splat | teacher | student | |diff| x4).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semface.render.fast_refiner import load_student  # noqa: E402
from train.refiner.data import (PAIRS_DEFAULT, TRACKED_DIR, AvatarBank, DistillSource,  # noqa: E402
                                FlameSampler, expand_refs, free_build_modules)
from train.refiner.losses import make_lpips, psnr, ssim  # noqa: E402
from train.refiner.train import save_grid  # noqa: E402


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True, help="inference or training checkpoint")
    ap.add_argument("--refs", nargs="*", default=None, help="references (default: the training defaults)")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--max-refs", type=int, default=0)
    ap.add_argument("--refs-from-tracked", default=None, help="every tracking result (*.pt) in this folder")
    ap.add_argument("--n", type=int, default=16, help="samples per reference")
    ap.add_argument("--split", choices=("val", "train"), default="val", help="which codes to draw")
    ap.add_argument("--pairs", default=str(PAIRS_DEFAULT))
    ap.add_argument("--tracked-dir", default=str(TRACKED_DIR))
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--grid-rows", type=int, default=2, help="grid rows per reference")
    ap.add_argument("--out", default="outputs/refiner/eval", help="output path stem (.json/.png added)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    from semface.render.gagavatar import GAGAvatarConfig, GAGAvatarRenderer
    renderer = GAGAvatarRenderer(GAGAvatarConfig(device=args.device, fp16=True, track_cache=None,
                                                 keep_tracker=True))
    renderer.load()
    refs = expand_refs(args.refs, args.ref_dir, args.max_refs, args.seed, args.refs_from_tracked)
    tracked_dir = Path(args.tracked_dir)
    bank = AvatarBank(renderer, refs, tracked_dir=tracked_dir if tracked_dir.is_absolute()
                      else REPO_ROOT / tracked_dir)
    renderer._tracker = None
    free_build_modules(renderer)
    pairs = Path(args.pairs)
    source = DistillSource(renderer, bank, FlameSampler(pairs if pairs.is_absolute() else REPO_ROOT / pairs))
    student = load_student(args.student, device=renderer.device, half=True)
    lp = make_lpips("alex")
    if lp is not None:
        lp = lp.to(renderer.device)

    per_ref, grid = [], {"x": [], "y": [], "p": []}
    for i, entry in enumerate(bank.entries):
        rng = np.random.default_rng([args.seed, i])
        m: dict[str, list[float]] = {}
        for k in range(args.n):
            x, y = source.batch(1, rng, split=args.split, avatar_index=i)
            y = y.float()
            with torch.no_grad():
                p = student(x).float().clamp(0, 1)
                s = x[:, :3].float().clamp(0, 1)
                for tag, img in (("student", p), ("splat", s)):
                    m.setdefault(f"{tag}_psnr", []).append(float(psnr(img, y)))
                    m.setdefault(f"{tag}_l1", []).append(float((img - y).abs().mean()))
                    m.setdefault(f"{tag}_ssim", []).append(float(ssim(img, y)))
                    if lp is not None:
                        m.setdefault(f"{tag}_lpips", []).append(float(lp(img * 2 - 1, y * 2 - 1).mean()))
            if k < args.grid_rows:
                grid["x"].append(x[0].cpu())
                grid["y"].append(y[0].cpu())
                grid["p"].append(p[0].cpu())
        row = {"ref": entry.spec, "n": args.n, **{k: round(float(np.mean(v)), 4) for k, v in m.items()}}
        per_ref.append(row)
        print(f"{entry.spec}: student PSNR {row['student_psnr']:.2f} dB, L1 {row['student_l1']:.4f}, "
              f"SSIM {row['student_ssim']:.4f}" + (f", LPIPS {row['student_lpips']:.4f}" if lp is not None else "")
              + f"  | splat-only PSNR {row['splat_psnr']:.2f} dB")

    keys = [k for k in per_ref[0] if k not in ("ref", "n")]
    overall = {k: round(float(np.mean([r[k] for r in per_ref])), 4) for k in keys}
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"student": str(Path(args.student).resolve()), "split": args.split, "per_ref": per_ref,
              "overall": overall, "lpips": "alex" if lp is not None else "unavailable (backbone not cached)",
              "skipped_refs": bank.skipped}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    save_grid(out.with_suffix(".png"), {"x": grid["x"], "y": grid["y"]}, grid["p"], 384)
    print(f"overall: {overall}")
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
