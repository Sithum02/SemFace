"""SemFace's own audio -> mouth model ("a2m"): a frozen self-supervised speech encoder (wav2vec2 / HuBERT family)
and a small trainable head that predicts the 22 MOUTH_ARTICULATION channels at 25 fps.

It predicts in the space the avatar is driven in: blendshapes relative to the speaker's neutral face,
clip((b - n) / (1 - n), 0, 1) (semface/code/calibration.py), exactly what a sender's webcam codes carry. LAM outputs
absolute ARKit values instead, so its resting mouth is offset by the capture's neutral.

Streaming geometry, shared by the relay's driver (semface/server/mouth.py NetMouthDriver) and training
(train/audio/mouth_train.py): audio is cut into 0.4 s chunks; each chunk is predicted from one fixed 2.2 s window at
16 kHz made of up to 1.6 s of the clause before it, the chunk, and 0.2 s after it. Window parts outside the clause
are silence (zeros), so a clause's first chunk and its last look like what training saw. The chunk's frames
therefore leave the driver 0.2 s after its audio is complete; the relay's TTS runs ahead of playout (RTF ~0.5).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from semface.code.channels import MOUTH_ARTICULATION

SR = 16_000
FPS = 25
FRAME = SR // FPS               # 640 samples = 40 ms
CHUNK_FRAMES = 10               # 0.4 s
CHUNK = CHUNK_FRAMES * FRAME    # 6400
LEFT = 40 * FRAME               # 1.6 s of context before the chunk
RIGHT = 5 * FRAME               # 0.2 s after it
WINDOW = LEFT + CHUNK + RIGHT   # 35,200 samples = 2.2 s
ENC_HOP = 320                   # wav2vec2 / HuBERT conv stack: 400-sample field, 320 stride (50 Hz)
FIRST_ENC = LEFT // ENC_HOP     # encoder frames 80, 81 are the chunk's first 40 ms
N_OUT = len(MOUTH_ARTICULATION)


def _torch():
    import torch
    return torch


def build_net(encoder: str, width: int = 256, blocks: int = 3, kernel: int = 5, dropout: float = 0.1):
    """The model, with the encoder loaded from the Hub (or a folder) and frozen."""
    torch = _torch()
    from torch import nn
    from transformers import AutoConfig, AutoModel

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.conv1 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
            self.conv2 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):  # (B, C, T)
            y = self.norm(x.transpose(1, 2)).transpose(1, 2)
            return x + self.drop(self.conv2(nn.functional.gelu(self.conv1(y))))

    class MouthNet(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = AutoConfig.from_pretrained(encoder)
            self.encoder_name = encoder
            self.encoder = AutoModel.from_pretrained(encoder)
            self.encoder.requires_grad_(False)
            self.encoder.eval()
            try:
                from transformers import AutoFeatureExtractor
                self.normalize_input = bool(getattr(AutoFeatureExtractor.from_pretrained(encoder), "do_normalize", True))
            except Exception:
                self.normalize_input = True
            self.layer_w = nn.Parameter(torch.zeros(cfg.num_hidden_layers + 1))
            self.proj = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, width))
            self.blocks = nn.ModuleList(Block() for _ in range(blocks))
            self.out = nn.Linear(width, N_OUT)
            self.register_buffer("mean", torch.zeros(N_OUT))
            self.register_buffer("std", torch.ones(N_OUT))
            # variance matching (train/audio/mouth_train.py calibrate): out = pivot + gain * (raw - pivot). L1
            # regression is damped (it predicts a cautious middle where people differ in amplitude); this restores
            # each channel's spread, measured on the val people. Identity until calibrated.
            self.register_buffer("gain", torch.ones(N_OUT))
            self.register_buffer("pivot", torch.zeros(N_OUT))
            self.hparams = dict(width=width, blocks=blocks, kernel=kernel, dropout=dropout)

        def train(self, mode: bool = True):
            super().train(mode)
            self.encoder.eval()  # frozen: no layer drop or masking
            return self

        def head_state(self) -> dict:
            return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

        def forward(self, wav):
            """(B, WINDOW) 16 kHz -> (B, CHUNK_FRAMES, 22) in normalised units (z-scores of the targets)."""
            if self.normalize_input:
                wav = (wav - wav.mean(1, keepdim=True)) / torch.sqrt(wav.var(1, keepdim=True) + 1e-7)
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=wav.is_cuda):
                hs = self.encoder(wav, output_hidden_states=True).hidden_states
            h = torch.stack(hs, 0).float()                                   # (L, B, T, D)
            x = (torch.softmax(self.layer_w, 0)[:, None, None, None] * h).sum(0)
            x = self.proj(x).transpose(1, 2)                                 # (B, C, T)
            for block in self.blocks:
                x = block(x)
            x = x[:, :, FIRST_ENC:FIRST_ENC + 2 * CHUNK_FRAMES]
            x = x.reshape(x.shape[0], x.shape[1], CHUNK_FRAMES, 2).mean(-1).transpose(1, 2)
            return self.out(x)

        def predict(self, wav, raw: bool = False):
            """(B, WINDOW) -> (B, CHUNK_FRAMES, 22) blendshapes relative to neutral, in [0, 1] (`raw`: before the
            variance matching)."""
            y = self.forward(wav) * self.std + self.mean
            if not raw:
                y = self.pivot + self.gain * (y - self.pivot)
            return y.clamp(0.0, 1.0)

    return MouthNet()


def save_net(net, path: str | Path, **extra) -> None:
    torch = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": net.encoder_name, "hparams": net.hparams, "head": net.head_state(),
                "channels": list(MOUTH_ARTICULATION), "geometry": dict(sr=SR, fps=FPS, left=LEFT, chunk=CHUNK,
                                                                       right=RIGHT), **extra}, path)


def load_net(path: str | Path, device: str = "cpu"):
    torch = _torch()
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if list(ck["channels"]) != list(MOUTH_ARTICULATION):
        raise ValueError(f"{path}: channel list differs from MOUTH_ARTICULATION")
    g = ck["geometry"]
    if (g["sr"], g["left"], g["chunk"], g["right"]) != (SR, LEFT, CHUNK, RIGHT):
        raise ValueError(f"{path}: window geometry {g} differs from this code's")
    net = build_net(ck["encoder"], **ck["hparams"])
    missing, unexpected = net.load_state_dict(ck["head"], strict=False)
    if unexpected or any(not k.startswith("encoder.") and k not in ("gain", "pivot") for k in missing):
        raise ValueError(f"{path}: head weights do not match ({unexpected or missing})")
    return net.to(device).eval()


class MouthNetRunner:
    """One loaded model shared by every stream's driver: windows (n, WINDOW) float32 at 16 kHz -> (n, 10, 22)."""

    def __init__(self, path: str | Path, device: str = "cuda:0"):
        torch = _torch()
        self.path = Path(path)
        self.device = device
        self.net = load_net(self.path, device)
        self._torch = torch
        self._lock = threading.Lock()
        self(np.zeros((1, WINDOW), np.float32))  # warm up (cuDNN autotune, first-call allocations)

    def __call__(self, windows: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(windows, np.float32)).to(self.device)
        with self._lock, torch.no_grad():
            return self.net.predict(x).float().cpu().numpy()
