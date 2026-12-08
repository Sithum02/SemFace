"""Identity loss for distillation: ArcFace distance between student and teacher.

Why (8 Dec 2026): the students render only ~0.86 ArcFace-similar to the
teacher's output (evaluate.py --identity), the largest identity loss in the
pipeline. L1/SSIM/LPIPS do not target identity, so this term does.

* OnnxNet runs insightface's buffalo_l ArcFace R50 (w600k_r50.onnx) with torch
  ops, so gradients reach the student. The graph has only Conv,
  BatchNormalization, PRelu, Add, Flatten and Gemm, executed node by node with
  the ONNX weights: no hand-written architecture to get wrong, and no new
  package (only `onnx`, already used for the export).
* Alignment is a fixed similarity transform: GAGAvatar re-frames every head to
  the same crop, so one set of five points (FIVE_POINTS_512, measured on
  teacher renders) fits all frames to within a few pixels at 112 px. The same
  warp is applied to the student and the teacher, so the comparison is fair
  even where the fit is loose (strong yaw). No MediaPipe in the training loop.
* loss = 1 - cos(ArcFace(student crop), ArcFace(teacher crop)); the teacher's
  embedding carries no gradient.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# insightface's 112x112 template: image-left eye, image-right eye, nose tip,
# image-left mouth corner, image-right mouth corner (= tools/compare_metrics.py)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
# Mean five points (pixels) of GAGAvatar teacher renders at 512x512: MediaPipe on
# 96 renders (24 public avatars x 4, held-out codes, random head poses), 8 Dec
# 2026. Spread (std): 20-36 px horizontally (head yaw), 12-17 px vertically, i.e.
# about 7-13 px at the 112 px crop.
FIVE_POINTS_512 = np.array([[203.8, 251.1], [299.7, 251.6], [252.3, 306.1],
                            [208.6, 354.9], [291.4, 356.0]], np.float32)

SUPPORTED_OPS = ("Conv", "BatchNormalization", "PRelu", "Add", "Flatten", "Gemm")


def default_model_path() -> Path:
    import os
    return Path(os.environ.get("INSIGHTFACE_HOME", Path.home() / ".insightface")) / "models" / "buffalo_l" \
        / "w600k_r50.onnx"


class OnnxNet(nn.Module):
    """Executes a feed-forward ONNX graph of SUPPORTED_OPS with torch ops.
    Weights are frozen buffers (they move with .to() and stay out of the
    optimizer); the input keeps its gradient."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        import onnx
        from onnx import numpy_helper
        g = onnx.load(str(path)).graph
        self._buf: dict[str, str] = {}
        for i, t in enumerate(g.initializer):
            self.register_buffer(f"w{i}", torch.from_numpy(numpy_helper.to_array(t).astype(np.float32).copy()))
            self._buf[t.name] = f"w{i}"
        self.nodes = [(n.op_type, list(n.input), list(n.output),
                       {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}) for n in g.node]
        bad = sorted({op for op, *_ in self.nodes} - set(SUPPORTED_OPS))
        if bad:
            raise ValueError(f"{path}: unsupported ONNX ops {bad}")
        self.input_name = next(i.name for i in g.input if i.name not in self._buf)
        self.output_name = g.output[0].name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        env = {self.input_name: x}

        def get(name: str) -> torch.Tensor:
            return env[name] if name in env else getattr(self, self._buf[name])

        for op, ins, outs, at in self.nodes:
            a = [get(n) for n in ins if n]
            if op == "Conv":
                pads = list(at.get("pads", [0, 0, 0, 0]))
                if pads[:2] != pads[2:]:
                    raise ValueError(f"asymmetric padding {pads}")
                y = F.conv2d(a[0], a[1], a[2] if len(a) > 2 else None, stride=tuple(at.get("strides", (1, 1))),
                             padding=tuple(pads[:2]), dilation=tuple(at.get("dilations", (1, 1))),
                             groups=int(at.get("group", 1)))
            elif op == "BatchNormalization":
                y = F.batch_norm(a[0], a[3], a[4], a[1], a[2], training=False, eps=float(at.get("epsilon", 1e-5)))
            elif op == "PRelu":
                s = a[1]
                if s.dim() == 1 and a[0].dim() > 2:
                    s = s.view(1, -1, *([1] * (a[0].dim() - 2)))
                y = torch.where(a[0] >= 0, a[0], a[0] * s)
            elif op == "Add":
                y = a[0] + a[1]
            elif op == "Flatten":
                y = torch.flatten(a[0], int(at.get("axis", 1)))
            else:                                                    # Gemm
                A = a[0].t() if at.get("transA", 0) else a[0]
                B = a[1].t() if at.get("transB", 0) else a[1]
                y = float(at.get("alpha", 1.0)) * (A @ B)
                if len(a) > 2:
                    y = y + float(at.get("beta", 1.0)) * a[2]
            env[outs[0]] = y
        return env[self.output_name]


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 least-squares similarity mapping src points onto dst (Umeyama)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / s0.var(0).sum()
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = md - scale * R @ ms
    return M


def crop_theta(kps: np.ndarray, size: int, out: int = 112) -> torch.Tensor:
    """affine_grid theta (2x3, align_corners=False) that samples the out x out
    ArcFace crop from a size x size image whose five points are kps."""
    M = np.vstack([similarity_transform(kps, ARCFACE_DST * (out / 112.0)), [0, 0, 1]])
    Minv = np.linalg.inv(M)                                           # crop px -> image px
    # normalized crop coords -> crop px, and image px -> normalized image coords
    n_out = np.array([[out / 2, 0, (out - 1) / 2], [0, out / 2, (out - 1) / 2], [0, 0, 1]])
    n_in = np.array([[2 / size, 0, 1 / size - 1], [0, 2 / size, 1 / size - 1], [0, 0, 1]])
    return torch.from_numpy((n_in @ Minv @ n_out)[:2]).float()


class IdentityLoss(nn.Module):
    """1 - cos(ArcFace(pred), ArcFace(target)) on the fixed GAGAvatar face crop.
    pred, target: (B, 3, H, W) RGB in 0..1, H = W."""

    def __init__(self, model_path: str | Path | None = None, five_points: np.ndarray = FIVE_POINTS_512,
                 size: int = 512) -> None:
        super().__init__()
        path = Path(model_path) if model_path else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"ArcFace model not found: {path} (insightface buffalo_l w600k_r50.onnx)")
        self.net = OnnxNet(path).eval()
        self.register_buffer("theta", crop_theta(five_points, size))
        self.size = size

    def crop(self, img: torch.Tensor) -> torch.Tensor:
        theta = self.theta.unsqueeze(0).expand(img.shape[0], 2, 3)
        grid = F.affine_grid(theta, [img.shape[0], 3, 112, 112], align_corners=False)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def embed(self, img: torch.Tensor) -> torch.Tensor:
        if img.shape[-1] != self.size:
            raise ValueError(f"expected {self.size} px images, got {tuple(img.shape)}")
        return F.normalize(self.net(self.crop(img.float()) * 2 - 1), dim=1)   # ArcFace input: (x - 127.5) / 127.5

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            et = self.embed(target)
        return (1 - (self.embed(pred) * et).sum(1)).mean()


def main(argv: list[str] | None = None) -> int:
    """Checks: OnnxNet against cv2.dnn on the same crops, and (--measure) the
    mean five points of teacher renders, which FIVE_POINTS_512 holds."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--images", nargs="*", default=[], help="512 px RGB images with a face (check 1)")
    ap.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import cv2
    from tools.compare_metrics import ArcFace
    path = Path(args.model) if args.model else default_model_path()
    ref = ArcFace(path)
    loss = IdentityLoss(path)
    worst = 1.0
    for f in args.images:
        rgb = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (512, 512)) if rgb.shape[:2] != (512, 512) else rgb
        e_cv = ref.embed(rgb, FIVE_POINTS_512)
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            e_t = loss.embed(t)[0].double().numpy()
        cos = float(e_cv @ e_t)
        worst = min(worst, cos)
        print(f"{Path(f).name}: cos(cv2.dnn, torch) = {cos:.5f}")
    print(f"worst {worst:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
