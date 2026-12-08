"""Benchmark a SemFace renderer: avatar build time, per-frame render time,
fps and peak VRAM, driven by a synthetic but realistic sequence (jaw at 4 Hz,
yaw +-25 deg, blinks, gaze, expression drift).

    python bench/bench_renderer.py --renderer stub --ref D:/FYP/FOMM/img/s7.jpg
    python bench/bench_renderer.py --renderer gagavatar --ref me.jpg --frames 300 --fp16 --mp4

Writes JSON (and optionally an mp4 + first-frame PNG) to outputs/bench/.
--drive flame (default) calls render_flame() with native FLAME parameters, so
the numbers do not depend on the ARKit -> FLAME mapping; --drive code goes
through render(SemanticCode) like the app does.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semface.render import RENDERERS, RendererUnavailable, get_renderer  # noqa: E402
from semface.render.base import load_rgb                      # noqa: E402
from semface.render.synthetic import SyntheticDriver          # noqa: E402

SPEEDUP_NOTES = [
    "fp16: --fp16 runs GAGAvatar's StyleUNet refiner under autocast (Turing/Ampere fp16 tensor cores; no bf16 on sm_75).",
    "channels_last for the refiner (config channels_last=True) often helps conv nets under fp16.",
    "torch.compile(mode='max-autotune') on the refiner (config compile=True): needs Triton (Linux; 'triton-windows' on Windows).",
    "CUDA graphs: the per-frame path (FLAME + splat + refiner) has static shapes, so torch.cuda.graphs can remove launch overhead.",
    "TensorRT: export the StyleUNet refiner to ONNX (input 1x32x512x512) and build an fp16 engine (trtexec or torch-tensorrt); the rasterizer stays a CUDA op.",
    "Skip the GPU->CPU copy: render_flame_tensor() returns the frame on the GPU for direct display (OpenGL/CUDA interop) or NVENC.",
    "FLAME: precompute the shape blendshape per avatar (v_shaped) instead of every frame; it is constant for a participant.",
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer", choices=RENDERERS, default="stub")
    ap.add_argument("--ref", default=None, help="reference image (RGB face photo); not needed with --tracked")
    ap.add_argument("--frames", type=int, default=300, help="timed frames")
    ap.add_argument("--warmup", type=int, default=20, help="untimed frames first")
    ap.add_argument("--res", type=int, default=512, help="output size (stub, lam; gagavatar is fixed at 512)")
    ap.add_argument("--fp16", action="store_true", help="half precision where the renderer supports it")
    ap.add_argument("--compile", action="store_true", help="torch.compile the refiner (gagavatar)")
    ap.add_argument("--refiner-ckpt", default=None,
                    help="gagavatar: distilled fast refiner checkpoint (train/refiner); runs in fp16. "
                         "weights/refiner/student_random.pt (untrained) measures the architecture's speed")
    ap.add_argument("--refiner-cuda-graph", action="store_true",
                    help="gagavatar: replay the fast refiner as a CUDA graph (needs --refiner-ckpt)")
    ap.add_argument("--drive", choices=("flame", "code"), default="flame")
    ap.add_argument("--fps", type=float, default=25.0, help="rate of the synthetic sequence")
    ap.add_argument("--repo", default=None, help="override third_party/<renderer> path")
    ap.add_argument("--tracked", default=None, help="gagavatar: pre-tracked .pt/.npz dict, skips tracking")
    ap.add_argument("--arkit-map", default=None, help="fitted ARKit->FLAME map for --drive code (ArkitToFlame.load)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mp4", action="store_true", help="also write the rendered frames as an mp4")
    ap.add_argument("--out", default="outputs/bench", help="output dir, or a .json path")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def make_renderer(args: argparse.Namespace):
    kw: dict[str, Any] = {}
    if args.renderer == "stub":
        kw = {"size": args.res}
    elif args.renderer == "gagavatar":
        kw = {"device": args.device, "fp16": args.fp16, "compile": args.compile}
        if args.repo:
            kw["repo_dir"] = Path(args.repo)
        if args.refiner_ckpt:
            kw["refiner_ckpt"] = Path(args.refiner_ckpt)
            kw["refiner_cuda_graph"] = args.refiner_cuda_graph
        if args.res != 512:
            print("note: GAGAvatar renders at 512 only; --res ignored")
    elif args.renderer == "lam":
        kw = {"device": args.device, "fp16": args.fp16, "render_size": args.res}
        if args.repo:
            kw["repo_dir"] = Path(args.repo)
    if args.renderer != "stub" and args.arkit_map:
        kw["arkit_map"] = Path(args.arkit_map)
    if args.refiner_ckpt and args.renderer != "gagavatar":
        raise SystemExit("--refiner-ckpt is for --renderer gagavatar")
    return get_renderer(args.renderer, **kw)


def cuda_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda_available": False}
    info: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, capability=f"{p.major}.{p.minor}",
                    gpu_mem_gb=round(p.total_memory / 2**30, 2))
    return info


class Vram:
    """Peak / resident VRAM via torch.cuda (None when there is no CUDA)."""

    def __init__(self) -> None:
        try:
            import torch
            self.torch = torch if torch.cuda.is_available() else None
        except ImportError:
            self.torch = None

    def reset(self) -> None:
        if self.torch:
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()

    def sync(self) -> None:
        if self.torch:
            self.torch.cuda.synchronize()

    def peak_mb(self) -> Optional[float]:
        return round(self.torch.cuda.max_memory_allocated() / 2**20, 1) if self.torch else None

    def peak_reserved_mb(self) -> Optional[float]:
        return round(self.torch.cuda.max_memory_reserved() / 2**20, 1) if self.torch else None

    def now_mb(self) -> Optional[float]:
        return round(self.torch.cuda.memory_allocated() / 2**20, 1) if self.torch else None


class Mp4Writer:
    def __init__(self, path: Path, fps: float) -> None:
        import av
        self.path, self.fps = path, fps
        self.av = av
        self.container = av.open(str(path), mode="w")
        self.stream = None

    def write(self, rgb: np.ndarray) -> None:
        rgb = np.ascontiguousarray(rgb[..., :3])
        if self.stream is None:
            h, w = rgb.shape[:2]
            self.stream = self.container.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1000))
            self.stream.width, self.stream.height = w - w % 2, h - h % 2
            self.stream.pix_fmt = "yuv420p"
        rgb = rgb[: self.stream.height, : self.stream.width]
        for pkt in self.stream.encode(self.av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.container.mux(pkt)

    def close(self) -> None:
        if self.stream is not None:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        self.container.close()


def out_paths(args: argparse.Namespace, gpu: str) -> tuple[Path, Path, Path]:
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    if out.suffix.lower() == ".json":
        json_path = out
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-") or "cpu"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        tag = "_fp16" if args.fp16 else ""
        if args.refiner_ckpt:
            tag += "_" + re.sub(r"[^a-z0-9]+", "-", Path(args.refiner_ckpt).stem.lower())
        json_path = out / f"{args.renderer}{tag}_{args.drive}_{slug}_{stamp}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    return json_path, json_path.with_suffix(".mp4"), json_path.with_name(json_path.stem + "_frame0.png")


def run(args: argparse.Namespace) -> dict[str, Any]:
    env = cuda_info()
    vram = Vram()
    use_tracked = bool(args.tracked and args.renderer == "gagavatar")
    if not use_tracked and not args.ref:
        raise SystemExit("--ref is needed (or --tracked with --renderer gagavatar)")
    ref = None if use_tracked else load_rgb(args.ref)
    driver = SyntheticDriver(fps=args.fps, seed=args.seed)
    renderer = make_renderer(args)
    if args.drive == "flame" and not hasattr(renderer, "render_flame"):
        raise SystemExit(f"{args.renderer} has no render_flame(); use --drive code")

    # 1. load the model (lazy in the adapters)
    vram.reset()
    t0 = time.perf_counter()
    if hasattr(renderer, "load"):
        renderer.load()
    load_s = time.perf_counter() - t0
    vram_load = vram.now_mb()

    # 2. build the avatar (tracking + encoder, once per participant)
    vram.reset()
    t0 = time.perf_counter()
    if use_tracked:
        tracked = _load_tracked(args.tracked)
        avatar = renderer.build_from_tracked(tracked)
    else:
        avatar = renderer.build([ref])
    vram.sync()
    build_s = time.perf_counter() - t0
    peak_build = vram.peak_mb()
    resident = vram.now_mb()

    # 3. render: warm-up, then timed frames (encoding to mp4 is not timed)
    json_path, mp4_path, png_path = out_paths(args, env.get("gpu", "cpu"))
    writer = Mp4Writer(mp4_path, args.fps) if args.mp4 else None

    def frame(i: int) -> np.ndarray:
        if args.drive == "flame":
            return renderer.render_flame(avatar, driver.flame(i))
        return renderer.render(avatar, driver.code(i))

    for i in range(args.warmup):
        frame(i)
    vram.reset()
    times = []
    shape = None
    for i in range(args.frames):
        t0 = time.perf_counter()
        img = frame(args.warmup + i)
        vram.sync()
        times.append((time.perf_counter() - t0) * 1000.0)
        if i == 0:
            shape = list(img.shape)
            _save_png(img, png_path)
        if writer:
            writer.write(img)
    if writer:
        writer.close()

    ms = np.asarray(times)
    result: dict[str, Any] = {
        "renderer": args.renderer,
        "drive": args.drive,
        "fp16": args.fp16,
        "compile": args.compile,
        "refiner_ckpt": str(Path(args.refiner_ckpt).resolve()) if args.refiner_ckpt else None,
        "refiner_cuda_graph": bool(args.refiner_ckpt and args.refiner_cuda_graph),
        "ref": f"tracked:{Path(args.tracked).parent.name}/{Path(args.tracked).name}" if use_tracked
               else str(Path(args.ref).resolve()),
        "frames": args.frames,
        "warmup": args.warmup,
        "output_shape": shape,
        "load_s": round(load_s, 3),
        "build_s": round(build_s, 3),
        "build_meta": {k: v for k, v in avatar.meta.items() if isinstance(v, (int, float, str, bool))},
        "render_ms": {
            "mean": round(float(ms.mean()), 3), "std": round(float(ms.std()), 3),
            "p50": round(float(np.percentile(ms, 50)), 3), "p95": round(float(np.percentile(ms, 95)), 3),
            "p99": round(float(np.percentile(ms, 99)), 3),
            "min": round(float(ms.min()), 3), "max": round(float(ms.max()), 3),
        },
        "fps_mean": round(1000.0 / float(ms.mean()), 2),
        "fps_p50": round(1000.0 / float(np.percentile(ms, 50)), 2),
        "vram_mb": {
            "after_load": vram_load, "peak_build": peak_build, "resident_after_build": resident,
            "peak_render": vram.peak_mb(), "peak_render_reserved": vram.peak_reserved_mb(),
        },
        "env": {**env, "python": platform.python_version(), "platform": platform.platform()},
        "arkit_to_flame": getattr(renderer, "mapping_source", None),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "outputs": {"json": str(json_path), "mp4": str(mp4_path) if writer else None,
                    "frame0_png": str(png_path)},
        "speedup_notes": SPEEDUP_NOTES,
    }
    json_path.write_text(json.dumps(result, indent=2))
    return result


def _load_tracked(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".npz":
        return dict(np.load(p, allow_pickle=True))
    import torch
    data = torch.load(p, map_location="cpu", weights_only=False)
    if "shapecode" not in data and len(data) == 1:   # GAGAvatar's {name: tracked} cache
        data = next(iter(data.values()))
    return data


def _save_png(img: np.ndarray, path: Path) -> None:
    try:
        from PIL import Image
        Image.fromarray(np.ascontiguousarray(img)).save(path)
    except Exception as exc:  # optional
        print(f"(could not save {path.name}: {exc})")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        r = run(args)
    except RendererUnavailable as exc:
        print(f"{args.renderer} is not set up yet: {exc}")
        return 2
    rm = r["render_ms"]
    refiner = f", refiner={Path(r['refiner_ckpt']).name}" if r["refiner_ckpt"] else ""
    print(f"{r['renderer']} on {r['env'].get('gpu', 'CPU')} ({r['drive']} drive, fp16={r['fp16']}{refiner})")
    print(f"  load {r['load_s']:.2f} s, build {r['build_s']:.2f} s, output {r['output_shape']}")
    print(f"  render ms: mean {rm['mean']:.2f}  p50 {rm['p50']:.2f}  p95 {rm['p95']:.2f}  "
          f"-> {r['fps_mean']:.1f} fps (mean)")
    print(f"  VRAM MB: {r['vram_mb']}")
    print(f"  wrote {r['outputs']['json']}")
    if r["outputs"]["mp4"]:
        print(f"  wrote {r['outputs']['mp4']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
