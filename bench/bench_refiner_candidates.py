"""Time GAGAvatar's StyleUNet refiner (the teacher) against the fast-refiner
student candidates, on the real input shape (1, 32, 512, 512), fp16 and fp32.

    python bench/bench_refiner_candidates.py --out outputs/bench/refiner_candidates.json
    python bench/bench_refiner_candidates.py --with-teacher --cuda-graph --out ...

Speed does not depend on the weights, so everything runs with random
weights. Needs only torch and semface/render/fast_refiner.py; the teacher's
architecture is built from the GAGAvatar code in third_party/GAGAvatar if it
is there (skipped otherwise). --with-teacher also loads the real refiner
weights from GAGAvatar.pt (a check that the timed network is the real one).

fp16 means what the renderer does: the teacher under torch.autocast (as
GAGAvatarConfig(fp16=True)), the student converted with .half().
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semface.render.fast_refiner import PRESETS, FastRefiner, count_params  # noqa: E402

GAG_REPO = REPO_ROOT / "third_party" / "GAGAvatar"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="all", help="comma list of presets (default: all)")
    ap.add_argument("--iters", type=int, default=100, help="timed iterations per measurement")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--no-fp32", action="store_true", help="skip the fp32 timings")
    ap.add_argument("--no-teacher", action="store_true", help="students only")
    ap.add_argument("--with-teacher", action="store_true",
                    help="load the real teacher weights from GAGAvatar.pt (default: random weights)")
    ap.add_argument("--gag-repo", default=str(GAG_REPO))
    ap.add_argument("--teacher-ckpt", default=None, help="default <gag-repo>/assets/GAGAvatar.pt")
    ap.add_argument("--cuda-graph", action="store_true", help="also time the fp16 students as CUDA graphs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/bench/refiner_candidates.json")
    return ap.parse_args(argv)


def load_styleunet_class(repo: Path):
    """GAGAvatar's StyleUNet class, imported from its two source files only
    (the package __init__ would pull in DINOv2 and pytorch3d)."""
    mod_dir = repo / "gagavatar" / "models" / "modules"
    if not (mod_dir / "style_unet.py").is_file():
        return None
    pkg = "_semface_gag_style"
    if pkg not in sys.modules:
        p = types.ModuleType(pkg)
        p.__path__ = [str(mod_dir)]
        sys.modules[pkg] = p
        for name in ("style_clean", "style_unet"):
            spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", mod_dir / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{pkg}.style_unet"].StyleUNet


def build_teacher(args: argparse.Namespace, device: torch.device) -> Optional[torch.nn.Module]:
    cls = load_styleunet_class(Path(args.gag_repo))
    if cls is None:
        print(f"teacher skipped: {args.gag_repo}/gagavatar/models/modules/style_unet.py not found")
        return None
    model = cls(in_size=512, in_dim=32, out_dim=3, out_size=512)       # as in GAGAvatar.__init__
    if args.with_teacher:
        ckpt_path = Path(args.teacher_ckpt or Path(args.gag_repo) / "assets" / "GAGAvatar.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        sub = {k[len("upsampler."):]: v for k, v in state.items() if k.startswith("upsampler.")}
        missing, unexpected = model.load_state_dict(sub, strict=False)
        print(f"teacher weights from {ckpt_path}: {len(sub)} tensors, missing {len(missing)}, "
              f"unexpected {len(unexpected)}")
        del ckpt, state
    return model.to(device).eval()


def time_ms(fn: Callable[[], Any], iters: int, warmup: int) -> dict[str, float]:
    """Mean and median ms per call, with a sync around the timed loop and
    per-call CUDA events for the median."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / iters * 1000
    per = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {"mean": round(wall, 3), "p50": round(per[len(per) // 2], 3), "min": round(per[0], 3)}


def fake_features(device: torch.device) -> torch.Tensor:
    """Shaped like the real splat: channels 0-2 a 0..1 RGB, 3-31 features
    around +-0.5, black background outside a centred head region."""
    x = torch.randn(1, 32, 512, 512, device=device) * 0.5
    x[:, :3] = torch.rand(1, 3, 512, 512, device=device)
    mask = torch.zeros(1, 1, 512, 512, device=device)
    mask[..., 64:480, 96:416] = 1
    return x * mask


def cuda_graph_fn(model: torch.nn.Module, x: torch.Tensor) -> Callable[[], Any]:
    static_in = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model(static_in)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(static_in)
    return graph.replay


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True
    props = torch.cuda.get_device_properties(device)
    gpu = {"name": props.name, "capability": f"{props.major}.{props.minor}",
           "mem_gb": round(props.total_memory / 2**30, 2)}
    print(f"GPU: {gpu['name']} (sm_{props.major}{props.minor}, {gpu['mem_gb']} GB), torch {torch.__version__}")
    x32 = fake_features(device)
    x16 = x32.half()
    rows: list[dict[str, Any]] = []

    def report(row: dict[str, Any]) -> None:
        rows.append(row)
        t = row["ms"]
        parts = [f"{k} {v['mean']:.2f} ms" for k, v in t.items()]
        print(f"  {row['name']:<12} {row['params_M']:>7.3f} M params  " + "  ".join(parts), flush=True)

    with torch.no_grad():
        if not args.no_teacher:
            teacher = build_teacher(args, device)
            if teacher is not None:
                ms = {}
                with torch.autocast("cuda", dtype=torch.float16):
                    ms["fp16_autocast"] = time_ms(lambda: teacher(x32), args.iters, args.warmup)
                if not args.no_fp32:
                    ms["fp32"] = time_ms(lambda: teacher(x32), max(10, args.iters // 4), 5)
                report({"name": "teacher", "kind": "GAGAvatar StyleUNet",
                        "weights": "real" if args.with_teacher else "random",
                        "params_M": round(count_params(teacher) / 1e6, 3), "ms": ms})
                del teacher
                torch.cuda.empty_cache()

        names = list(PRESETS) if args.candidates == "all" else [c.strip() for c in args.candidates.split(",")]
        for name in names:
            cfg = PRESETS[name]
            model = FastRefiner(cfg).to(device).eval()
            for p in model.parameters():                   # non-zero head, like a trained net
                torch.nn.init.normal_(p, 0, 0.02)
            ms = {}
            if not args.no_fp32:
                ms["fp32"] = time_ms(lambda: model(x32), args.iters, args.warmup)
            half = model.half()
            ms["fp16"] = time_ms(lambda: half(x16), args.iters, args.warmup)
            if args.cuda_graph:
                ms["fp16_cuda_graph"] = time_ms(cuda_graph_fn(half, x16), args.iters, args.warmup)
            report({"name": name, "kind": "FastRefiner", "params_M": round(count_params(model) / 1e6, 3),
                    "config": cfg.to_dict(), "ms": ms})
            del model, half
            torch.cuda.empty_cache()

    return {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "input_shape": [1, 32, 512, 512],
            "iters": args.iters, "warmup": args.warmup, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20), "results": rows}


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    result = run(args)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
