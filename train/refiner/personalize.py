"""A personal refiner: the shared student fine-tuned on ONE face, so that face
is drawn much closer to the teacher (GAGAvatar's own refiner).

Why (8 Dec 2026, trial on s5, a public face the student never saw):
1,500 steps (8.4 min on the RTX 2050) took held-out expressions from 26.09 to
31.54 dB PSNR against the teacher, SSIM 0.931 -> 0.967, ArcFace identity
0.849 -> 0.916. Most of it comes in the first 500 steps.
A face the shared student draws badly (the author's photo, 25.04 dB) gains more
from a longer run: 800 steps at lr 1e-4 gave 28.60 dB, ArcFace 0.932; 2,500 at
lr 2e-4 gave 29.42 dB, 0.951 (14 min on the 2050). That is now the default.

Enrol once, on your own GPU (your face never leaves the machine except, as
usual, to the people you call):

    python -m train.refiner.personalize --reference me.jpg --name me
    python -m semface.app.client ... --avatar weights/personal/me/avatar.pt \\
        --my-refiner weights/personal/me/refiner.pt

`avatar.pt` is the tracked reference (use it as --avatar, so the call builds
exactly the avatar the refiner was tuned on). `refiner.pt` is sent once to
each peer (~3 MB for "base") with the reference set. weights/ is git-ignored.
A pre-tracked identity works too: --avatar refs/s42_tracked.pt.

Needs the GAGAvatar tracker for --reference (the laptop has it; run with
HF_HUB_OFFLINE=1 as for the app) and a CUDA GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STUDENT = ROOT / "weights" / "refiner" / "student_base.pt"
POOL_V2 = ROOT / "outputs" / "refiner" / "server_seed" / "flame_codes_v2.npz"
OUT_ROOT = ROOT / "weights" / "personal"


def preset_of(student_path: Path) -> str:
    """The train.py --preset whose architecture matches this checkpoint."""
    import torch

    from semface.render.fast_refiner import PRESETS, FastRefinerConfig
    cfg = FastRefinerConfig(**torch.load(student_path, map_location="cpu", weights_only=False)["config"])
    for name, p in PRESETS.items():
        if p == cfg:
            return name
    raise SystemExit(f"{student_path}: its architecture is not one of the presets {sorted(PRESETS)}")


def tracked_reference(args) -> dict:
    """{image, shapecode, transform_matrix} for the face, tracked here if needed."""
    from semface.app.codec import load_reference_rgb, load_tracked_avatar, normalize_tracked
    if args.avatar:
        return load_tracked_avatar(args.avatar)
    from semface.render.gagavatar import GAGAvatarConfig, GAGAvatarRenderer
    r = GAGAvatarRenderer(GAGAvatarConfig(track_cache=None))
    r.load()
    tracked, secs, _ = r.track(load_reference_rgb(args.reference))
    print(f"tracked {Path(args.reference).name} in {secs:.0f} s")
    del r                                     # free its VRAM before training builds its own
    _free_gpu()
    return normalize_tracked(tracked)


def _free_gpu() -> None:
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", help="a photo of the face (neutral, frontal)")
    src.add_argument("--avatar", help="a pre-tracked identity (.pt/.npz, as the app's --avatar)")
    ap.add_argument("--name", required=True, help="output folder name under weights/personal/")
    ap.add_argument("--student", default=str(STUDENT), help="the shared student to start from")
    ap.add_argument("--steps", type=int, default=2500, help="fine-tune steps (~0.34 s each on the RTX 2050)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-id", type=float, default=0.0,
                    help="ArcFace identity loss weight while fine-tuning (0 = off; the shared v4_id used 0.1)")
    ap.add_argument("--pairs", default=str(POOL_V2 if POOL_V2.is_file() else ""),
                    help="FLAME code pool (default: map v2's, else train.py's default)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--perceptual", choices=("none", "auto", "lpips-vgg", "lpips-alex"), default="none",
                    help="LPIPS term (train.py's --perceptual). Off by default: the measured recipe is without it, and on "
                         "the 4 GB RTX 2050 LPIPS-VGG needs 5.2 GB, spills to shared memory and runs 4.6 s/step instead "
                         "of ~0.4 (10 Dec). train.py's own 'auto' turns it on whenever the backbone is cached.")
    ap.add_argument("--check", action=argparse.BooleanOptionalAction, default=True,
                    help="measure the shared and the personal refiner on held-out expressions")
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    out = Path(args.out_root) / args.name
    ref_dir = out / "avatar_dir"
    ref_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tracked = tracked_reference(args)
    compact = {"image": np.asarray(tracked["image"], np.uint8), "shapecode": tracked["shapecode"],
               "transform_matrix": tracked["transform_matrix"], "spec": f"personal/{args.name}"}
    torch.save(compact, out / "avatar.pt")              # the app's --avatar
    torch.save(compact, ref_dir / "avatar.pt")           # train.py --refs-from-tracked reads a folder

    from train.refiner import evaluate as E
    from train.refiner import train as T
    pairs = ["--pairs", args.pairs] if args.pairs else []
    student = Path(args.student)

    def check(model_path: Path, tag: str) -> dict:
        E.main(["--student", str(model_path), "--refs", "--refs-from-tracked", str(ref_dir), *pairs,
                "--n", "32", "--seed", "123", "--identity", "--out", str(out / f"check_{tag}")])
        _free_gpu()
        return json.loads((out / f"check_{tag}.json").read_text())["overall"]

    before = check(student, "shared") if args.check else None
    T.main(["--refs", "--refs-from-tracked", str(ref_dir), *pairs, "--preset", preset_of(student),
            "--init", str(student), "--lr", str(args.lr), "--warmup", str(min(100, args.steps // 10)),
            "--steps", str(args.steps), "--batch", str(args.batch), "--buffer", "64", "--fresh", "2",
            "--teacher-chunk", "1", "--val", "8", "--log-every", "100", "--ckpt-every", str(args.steps),
            "--sample-every", str(args.steps), "--run-dir", str(out / "run"), "--out", str(out / "refiner.pt"),
            "--perceptual", args.perceptual, *(["--w-id", str(args.w_id)] if args.w_id > 0 else [])])
    _free_gpu()
    after = check(out / "refiner.pt", "personal") if args.check else None
    report = {"name": args.name, "student": student.name, "steps": args.steps, "lr": args.lr, "w_id": args.w_id,
              "perceptual": args.perceptual,
              "minutes": round((time.time() - t0) / 60, 1),
              "shared": before, "personal": after}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if before and after:
        print(f"\n{args.name}: PSNR vs the teacher {before['student_psnr']:.2f} -> {after['student_psnr']:.2f} dB, "
              f"SSIM {before['student_ssim']:.3f} -> {after['student_ssim']:.3f}, ArcFace "
              f"{before.get('student_csim', float('nan')):.3f} -> {after.get('student_csim', float('nan')):.3f}")
    print(f"call with: --avatar {out / 'avatar.pt'} --my-refiner {out / 'refiner.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
