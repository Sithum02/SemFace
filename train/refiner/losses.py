"""Distillation losses for the fast refiner.

L1 does most of the work. SSIM and a Sobel image-gradient term push the
student towards the teacher's local structure and sharp edges (L1 alone
favours slightly blurry outputs). LPIPS is used when its ImageNet backbone is
already in the torch hub cache: this code never downloads weights, so a
laptop without them silently falls back to L1 + SSIM + gradient. To enable it
on a machine with internet, fetch the backbone once (README.md).

All terms are computed in fp32, even under autocast: SSIM's variance
(E[x^2] - E[x]^2) loses precision in fp16.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

log = logging.getLogger(__name__)

# torchvision ImageNet weights the lpips package loads for each backbone
LPIPS_BACKBONES = {"alex": "alexnet-owt-7be5be79.pth", "vgg": "vgg16-397923af.pth"}


def _gaussian_window(size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.expand(channels, 1, size, size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of two image batches in 0..1 (Wang et al. 2004, Gaussian
    window, per channel). Returns a scalar; 1 = identical."""
    x, y = x.float(), y.float()
    c = x.shape[1]
    w = _gaussian_window(window, sigma, c, x.device)
    pad = window // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2)
    return (num / den).mean()


def sobel(x: torch.Tensor) -> torch.Tensor:
    """Per-channel Sobel gradients -> (B, 2C, H, W) (d/dx then d/dy)."""
    x = x.float()
    c = x.shape[1]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device) / 8.0
    k = torch.stack([kx, kx.t()])[:, None].repeat(c, 1, 1, 1)        # (2C, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=c)


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """PSNR in dB for images in 0..1, averaged over the batch."""
    mse = ((x.float() - y.float()) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (-10.0 * torch.log10(mse)).mean()


def lpips_backbone_cached(net: str) -> bool:
    """True if the lpips package and the torchvision backbone weights it
    needs are available offline."""
    try:
        import lpips  # noqa: F401
    except ImportError:
        return False
    fname = LPIPS_BACKBONES.get(net)
    return fname is not None and (Path(torch.hub.get_dir()) / "checkpoints" / fname).is_file()


def make_lpips(net: str) -> Optional[nn.Module]:
    """A frozen LPIPS module, or None if it cannot be built offline."""
    if not lpips_backbone_cached(net):
        return None
    import lpips
    m = lpips.LPIPS(net=net, verbose=False).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class DistillLoss(nn.Module):
    """w_l1 * L1 + w_ssim * (1 - SSIM) + w_grad * L1(Sobel) + w_lpips * LPIPS
    [+ w_id * (1 - ArcFace cosine to the teacher), train/refiner/identity.py].

    ``perceptual``: "auto" uses LPIPS-VGG, else LPIPS-Alex, if cached;
    "lpips-vgg" / "lpips-alex" require it (error if missing); "none" skips it.
    """

    def __init__(self, w_l1: float = 1.0, w_ssim: float = 0.2, w_grad: float = 0.5,
                 w_lpips: float = 0.1, perceptual: str = "auto", w_id: float = 0.0,
                 id_model: Optional[str] = None) -> None:
        super().__init__()
        self.w_l1, self.w_ssim, self.w_grad, self.w_lpips, self.w_id = w_l1, w_ssim, w_grad, w_lpips, w_id
        self.identity: Optional[nn.Module] = None
        if w_id > 0:
            from train.refiner.identity import IdentityLoss
            self.identity = IdentityLoss(id_model)
        self.lpips: Optional[nn.Module] = None
        self.perceptual = "none"
        if perceptual != "none" and w_lpips > 0:
            wanted = {"auto": ["vgg", "alex"], "lpips-vgg": ["vgg"], "lpips-alex": ["alex"]}.get(perceptual)
            if wanted is None:
                raise ValueError(f"unknown perceptual loss {perceptual!r}")
            for net in wanted:
                self.lpips = make_lpips(net)
                if self.lpips is not None:
                    self.perceptual = f"lpips-{net}"
                    break
            if self.lpips is None and perceptual != "auto":
                raise RuntimeError(
                    f"{perceptual} needs `pip install lpips` and the torchvision backbone "
                    f"{LPIPS_BACKBONES[wanted[0]]} in {Path(torch.hub.get_dir()) / 'checkpoints'} "
                    "(see train/refiner/README.md)")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """-> (total loss, detached per-term tensors). The terms stay on the
        GPU so logging does not force a sync every step."""
        pred, target = pred.float(), target.float()
        terms: dict[str, torch.Tensor] = {"l1": (pred - target).abs().mean()}
        total = self.w_l1 * terms["l1"]
        if self.w_ssim > 0:
            terms["ssim"] = 1.0 - ssim(pred.clamp(0, 1), target)
            total = total + self.w_ssim * terms["ssim"]
        if self.w_grad > 0:
            terms["grad"] = (sobel(pred) - sobel(target)).abs().mean()
            total = total + self.w_grad * terms["grad"]
        if self.lpips is not None:
            # lpips expects -1..1
            terms["lpips"] = self.lpips(pred.clamp(0, 1) * 2 - 1, target * 2 - 1).mean()
            total = total + self.w_lpips * terms["lpips"]
        if self.identity is not None:
            terms["id"] = self.identity(pred.clamp(0, 1), target)
            total = total + self.w_id * terms["id"]
        return total, {k: v.detach() for k, v in terms.items()}
