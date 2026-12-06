"""A small, fast replacement for GAGAvatar's StyleUNet refiner (plan job T2).

GAGAvatar splats its Gaussians into a 32-channel feature image at 512x512
(channels 0-2 are a coarse RGB in 0..1, black background; 3-31 are learned
features, roughly -19..+18) and a StyleUNet turns that into the final RGB.
The StyleUNet is 48.7 M parameters and 137 GFLOP per frame: 78 ms of the
99 ms frame on the RTX 2050. This student is distilled from it
(train/refiner/) and keeps the same interface, (B, 32, 512, 512) -> (B, 3,
512, 512) in 0..1, so it drops in for ``model.upsampler``.

Design, and why:
- **Work at half resolution, losslessly.** PixelUnshuffle(2) folds the 512^2
  input into 128 channels at 256^2 without dropping any detail, and the head
  predicts 12 channels that PixelShuffle(2) unfolds back to 3 x 512^2 (a
  sub-pixel convolution). Full-resolution layers are what make the teacher
  slow: on a 112 GB/s laptop GPU every 512^2 x 32-channel pass costs about
  0.3 ms of memory traffic alone, before any arithmetic.
- **A small UNet** at 256 -> 128 -> 64 -> 32 gives the receptive field the
  teacher gets from its 4x4 bottleneck and style code (hair texture and the
  mouth interior depend on context), at a fraction of the cost.
- **RGB skip.** The first 12 unshuffled channels are exactly the splat's RGB
  (channels 0-2) in PixelShuffle order, so the head only predicts a
  correction to the coarse render. This makes early training stable.
- Only plain Conv2d / LeakyReLU / bilinear upsampling / Pixel(Un)Shuffle, so
  it exports to ONNX (opset 17) for a TensorRT fp16 engine on the RTX 4060.

The teacher's StyleGAN noise injection is negligible here (teacher with
random vs fixed noise: 82 dB PSNR), so the student is deterministic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import torch
from torch import nn
from torch.nn import functional as F

IN_CHANNELS = 32       # GAGAvatar's splatted feature image
RGB_CHANNELS = 3


@dataclass(frozen=True)
class FastRefinerConfig:
    """Architecture of the student. ``widths[i]`` is the channel count at
    level i; level 0 runs at output_size / unshuffle (256 for the default),
    and each further level halves the resolution."""
    in_ch: int = IN_CHANNELS
    out_ch: int = RGB_CHANNELS
    unshuffle: int = 2                                  # 1 = level 0 at full resolution
    widths: tuple[int, ...] = (32, 64, 96, 128)
    enc_blocks: tuple[int, ...] = (1, 1, 1, 2)           # residual blocks per level, going down
    dec_blocks: tuple[int, ...] = (1, 1, 1)              # per level, coming back up (levels 0..n-2)
    upsample: str = "bilinear"                          # "bilinear" (+3x3 conv) or "deconv" (2x2 transpose conv)
    rgb_skip: bool = True                               # predict a correction to the splat's own RGB

    def __post_init__(self) -> None:
        # Checkpoints store the config as JSON-like lists; keep tuples so the
        # dataclass stays hashable and comparable.
        for name in ("widths", "enc_blocks", "dec_blocks"):
            object.__setattr__(self, name, tuple(int(v) for v in getattr(self, name)))
        if len(self.enc_blocks) != len(self.widths):
            raise ValueError("enc_blocks needs one entry per level (len(widths))")
        if len(self.dec_blocks) != len(self.widths) - 1:
            raise ValueError("dec_blocks needs one entry per level except the deepest")
        if self.upsample not in ("bilinear", "deconv"):
            raise ValueError(f"unknown upsample mode {self.upsample!r}")
        if self.rgb_skip and self.in_ch < self.out_ch:
            raise ValueError("rgb_skip needs the first out_ch input channels to be RGB")

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


# Candidates, timed by bench/bench_refiner_candidates.py (fp16, batch 1, 512^2
# out); timings in train/refiner/README.md. "base" is the chosen default.
PRESETS: dict[str, FastRefinerConfig] = {
    # UNets working at 256 (unshuffled input), 4 levels 256 -> 32
    "tiny": FastRefinerConfig(widths=(24, 48, 96, 128), enc_blocks=(1, 1, 1, 1), dec_blocks=(1, 1, 1)),
    "base": FastRefinerConfig(),
    "base_deconv": FastRefinerConfig(upsample="deconv"),
    "base_2blk": FastRefinerConfig(enc_blocks=(2, 2, 2, 2)),
    "mid": FastRefinerConfig(widths=(40, 80, 128, 160), enc_blocks=(1, 1, 2, 2)),
    "wide": FastRefinerConfig(widths=(48, 96, 160, 192), enc_blocks=(1, 1, 2, 2)),
    # 5 levels, down to 16x16, for more context
    "base5": FastRefinerConfig(widths=(32, 64, 96, 128, 160), enc_blocks=(1, 1, 1, 2, 2), dec_blocks=(1, 1, 1, 1)),
    # plain ResNet at 256, no down-sampling (small receptive field)
    "res256": FastRefinerConfig(widths=(48,), enc_blocks=(6,), dec_blocks=()),
    # the teacher's own UNet layout (full resolution first), much thinner
    "thin_full": FastRefinerConfig(unshuffle=1, widths=(16, 32, 64, 128, 128),
                                   enc_blocks=(1, 1, 1, 1, 2), dec_blocks=(1, 1, 1, 1)),
}


class ResBlock(nn.Module):
    """x + conv(lrelu(conv(x))): the cheapest block that still trains deep."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.leaky_relu(self.conv1(x), 0.2))


class Up(nn.Module):
    """x2 upsampling to the next level's width."""

    def __init__(self, c_in: int, c_out: int, mode: str) -> None:
        super().__init__()
        self.mode = mode
        if mode == "deconv":
            self.conv = nn.ConvTranspose2d(c_in, c_out, 2, stride=2)
        else:
            self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "bilinear":
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return F.leaky_relu(self.conv(x), 0.2)


class FastRefiner(nn.Module):
    """(B, in_ch, H, W) feature image -> (B, out_ch, H, W) RGB. H and W must
    be divisible by unshuffle * 2**(levels - 1) (512 with the default: yes)."""

    def __init__(self, config: Optional[FastRefinerConfig] = None) -> None:
        super().__init__()
        cfg = config or FastRefinerConfig()
        self.config = cfg
        f, w = cfg.unshuffle, cfg.widths
        self.unshuffle = nn.PixelUnshuffle(f) if f > 1 else nn.Identity()
        self.shuffle = nn.PixelShuffle(f) if f > 1 else nn.Identity()
        self.stem = nn.Conv2d(cfg.in_ch * f * f, w[0], 3, padding=1)
        self.enc = nn.ModuleList(nn.Sequential(*[ResBlock(w[lvl]) for _ in range(n)])
                                 for lvl, n in enumerate(cfg.enc_blocks))
        self.down = nn.ModuleList(nn.Conv2d(w[lvl], w[lvl + 1], 3, stride=2, padding=1)
                                  for lvl in range(len(w) - 1))
        self.up = nn.ModuleList(Up(w[lvl + 1], w[lvl], cfg.upsample) for lvl in range(len(w) - 1))
        self.dec = nn.ModuleList(nn.Sequential(*[ResBlock(w[lvl]) for _ in range(n)])
                                 for lvl, n in enumerate(cfg.dec_blocks))
        self.head = nn.Conv2d(w[0], cfg.out_ch * f * f, 3, padding=1)
        # Start as "the splat's RGB": a zero head means the untrained student
        # already outputs the coarse render instead of noise.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        u = self.unshuffle(x)
        feat = F.leaky_relu(self.stem(u), 0.2)
        skips = []
        for i, blocks in enumerate(self.enc):
            if i > 0:
                feat = F.leaky_relu(self.down[i - 1](feat), 0.2)
            feat = blocks(feat)
            skips.append(feat)
        for i in reversed(range(len(self.dec))):
            feat = self.up[i](feat) + skips[i]
            feat = self.dec[i](feat)
        out = self.head(feat)
        if cfg.rgb_skip:
            # PixelUnshuffle puts channel c's 2x2 sub-pixels at c*f*f .. c*f*f+f*f-1,
            # which is exactly where PixelShuffle reads output channel c from.
            n = cfg.out_ch * cfg.unshuffle ** 2
            out = out + u[:, :n]
        return self.shuffle(out)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ── checkpoints ───────────────────────────────────────────────────────────────

def save_student(path: Union[str, Path], model: FastRefiner, meta: Optional[dict[str, Any]] = None) -> Path:
    """Write an inference checkpoint: config + fp32 weights + free-form meta.
    Training checkpoints (optimizer, EMA, step) are separate: train/refiner."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": "semface-fast-refiner-v1", "config": model.config.to_dict(),
                "model": state, "meta": dict(meta or {})}, path)
    return path


def load_student(path: Union[str, Path], device: Union[str, torch.device] = "cpu",
                 half: bool = False) -> FastRefiner:
    """Load an inference checkpoint (save_student) or a training checkpoint
    (its EMA weights when present, else the raw weights), in eval mode."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = FastRefinerConfig(**ckpt["config"])
    model = FastRefiner(cfg)
    state = ckpt.get("ema") or ckpt["model"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.half() if half else model


# ── ONNX ──────────────────────────────────────────────────────────────────────

def export_onnx(model: FastRefiner, path: Union[str, Path], size: int = 512, opset: int = 17,
                dynamic: bool = False, half: bool = False) -> Path:
    """Export for TensorRT (build the engine on the target GPU, e.g.
    ``trtexec --onnx=student.onnx --fp16``). Uses the TorchScript exporter
    (dynamo=False), which needs only the ``onnx`` package."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    dtype = torch.float16 if half else torch.float32
    dev = next(model.parameters()).device
    x = torch.zeros(1, model.config.in_ch, size, size, device=dev, dtype=dtype)
    axes = {"features": {0: "batch", 2: "height", 3: "width"},
            "rgb": {0: "batch", 2: "height", 3: "width"}} if dynamic else None
    with torch.no_grad():
        torch.onnx.export(model.to(dtype), (x,), str(path), input_names=["features"], output_names=["rgb"],
                          opset_version=opset, dynamic_axes=axes, dynamo=False)
    return path
