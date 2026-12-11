"""Mouth drivers: translated speech in, the 22 MOUTH_ARTICULATION channels out, at 25 fps.

The server runs one driver per translated stream on the audio exactly as it is sent (after the
constant-delay scheduler's speed-up), so the predicted mouth matches what the listener hears. Each
frame is stamped with the t_ms of the middle of its 40 ms window, on the same clock as the
translated 'V' packets, and sent to the stream's listeners as an 'M' packet.

  NullMouthDriver            energy -> jawOpen (+ a little lower lip). No model; lips move with the voice.
  Lam2ExpressionMouthDriver  LAM_Audio2Expression (Alibaba 3DAIGC, Apache-2.0): wav2vec2 audio
                             encoder -> 52 ARKit blendshapes at 30 fps, streaming. Mapped by name to
                             the 22 channels and resampled to 25 fps.
  NetMouthDriver             our own model (mouth_net.py): frozen wav2vec2 + a small head trained on HDTF
                             to predict the 22 channels at 25 fps relative to the neutral face, as webcam
                             codes are.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Protocol

import numpy as np

from semface.code.channels import MOUTH_ARTICULATION

log = logging.getLogger("semface.server.mouth")

MOUTH_FPS = 25
SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME = SAMPLE_RATE // MOUTH_FPS  # 960 = 40 ms
N_ARTICULATION = len(MOUTH_ARTICULATION)
_IDX = {name: i for i, name in enumerate(MOUTH_ARTICULATION)}

MouthFrame = tuple[int, np.ndarray]  # (t_ms, float32[22] in [0, 1])


class MouthDriver(Protocol):
    fps: int

    def __call__(self, audio: np.ndarray, t_ms: int) -> list[MouthFrame]:
        """Feed 24 kHz float32 audio whose first sample is at sender time `t_ms`; returns finished frames."""

    def flush(self) -> list[MouthFrame]:
        """End of a clause: the last, partly filled frame (zero-padded)."""

    def reset(self) -> None:
        """Forget everything (the next audio starts a new clause, at an unrelated t_ms)."""


class _Framer:
    """Collects audio into 40 ms windows and remembers the t_ms of the window start."""

    def __init__(self, window: int = SAMPLES_PER_FRAME):
        self.window = window
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, np.float32)
        self._t0: float | None = None  # t_ms of _buf[0]

    def push(self, audio: np.ndarray, t_ms: int) -> list[tuple[float, np.ndarray]]:
        audio = np.asarray(audio, np.float32).reshape(-1)
        if self._t0 is None:
            self._t0 = float(t_ms)
        self._buf = np.concatenate([self._buf, audio])
        out = []
        while self._buf.size >= self.window:
            out.append((self._t0, self._buf[: self.window]))
            self._buf = self._buf[self.window:]
            self._t0 += self.window * 1000.0 / SAMPLE_RATE
        return out

    def flush(self) -> list[tuple[float, np.ndarray]]:
        if self._buf.size == 0 or self._t0 is None:
            self.reset()
            return []
        win = np.zeros(self.window, np.float32)
        win[: self._buf.size] = self._buf
        out = [(self._t0, win)]
        self.reset()
        return out


def _center_ms(t0: float, window: int = SAMPLES_PER_FRAME) -> int:
    return int(round(t0 + window * 500.0 / SAMPLE_RATE)) & 0xFFFFFFFF


class NullMouthDriver:
    """Loudness-driven mouth, so lips move with the translated voice without any model.

    Each 40 ms window's RMS level (dBFS) is placed between a noise floor and the loudest level heard
    so far in the stream; that fraction opens the jaw (fast attack, slower release).
    """

    fps = MOUTH_FPS

    def __init__(self, max_jaw: float = 0.55, range_db: float = 30.0, attack: float = 0.7, release: float = 0.35):
        self.max_jaw, self.range_db = max_jaw, range_db
        self.attack, self.release = attack, release
        self._framer = _Framer()
        self._peak_db = -20.0
        self._open = 0.0

    def __call__(self, audio: np.ndarray, t_ms: int) -> list[MouthFrame]:
        return [self._frame(t0, w) for t0, w in self._framer.push(audio, t_ms)]

    def flush(self) -> list[MouthFrame]:
        out = [self._frame(t0, w) for t0, w in self._framer.flush()]
        self._open = 0.0
        return out

    def reset(self) -> None:
        self._framer.reset()
        self._open = 0.0

    def _frame(self, t0: float, window: np.ndarray) -> MouthFrame:
        db = 20 * np.log10(float(np.sqrt(np.mean(window.astype(np.float64) ** 2))) + 1e-9)
        self._peak_db = max(self._peak_db - 0.05, db)  # slowly forgets a single loud burst
        level = float(np.clip((db - (self._peak_db - self.range_db)) / self.range_db, 0.0, 1.0))
        k = self.attack if level > self._open else self.release
        self._open += k * (level - self._open)
        art = np.zeros(N_ARTICULATION, np.float32)
        art[_IDX["jawOpen"]] = self.max_jaw * self._open
        art[_IDX["mouthLowerDownLeft"]] = art[_IDX["mouthLowerDownRight"]] = 0.25 * self._open
        art[_IDX["mouthClose"]] = 0.1 * (1.0 - self._open) if self._open < 0.05 else 0.0
        return _center_ms(t0), art


# LAM_Audio2Expression's ARKitBlendShape (models/utils.py): the 52 names in alphabetical order, the
# column order of its output. Used only if that list cannot be imported from the repo itself.
LAM_ARKIT_ORDER: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft",
    "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)


def articulation_from_named(values: np.ndarray, names: list[str] | tuple[str, ...]) -> np.ndarray:
    """(T, len(names)) blendshapes in any order -> (T, 22) MOUTH_ARTICULATION, matched by name."""
    values = np.atleast_2d(np.asarray(values, np.float32))
    index = {n: i for i, n in enumerate(names)}
    missing = [n for n in MOUTH_ARTICULATION if n not in index]
    if missing:
        raise ValueError(f"blendshape names lack {missing}")
    return np.clip(values[:, [index[n] for n in MOUTH_ARTICULATION]], 0.0, 1.0)


def resample_frames(frames: np.ndarray, src_fps: float, dst_fps: float, n_out: int) -> np.ndarray:
    """Linear resampling of (T, C) frames sampled at the centres of 1/src_fps windows to n_out
    frames at the centres of 1/dst_fps windows, both starting at time 0."""
    frames = np.atleast_2d(frames)
    t_src = (np.arange(frames.shape[0]) + 0.5) / src_fps
    t_dst = (np.arange(n_out) + 0.5) / dst_fps
    return np.stack([np.interp(t_dst, t_src, frames[:, c]) for c in range(frames.shape[1])], axis=1).astype(np.float32)


class LamAudio2Expression:
    """One loaded LAM_Audio2Expression model, shared by every stream's driver (each keeps its own context).

    Facts from the repo (github.com/aigc3d/LAM_Audio2Expression: inference_streaming_audio.py,
    engines/infer.py, engines/defaults.py, configs/lam_audio2exp_config_streaming.py, models/utils.py;
    read 6 Dec 2026):
      - built with `default_config_parser(configs/lam_audio2exp_config_streaming.py, options)`,
        `default_setup(cfg)`, `INFER.build(dict(type=cfg.infer.type, cfg=cfg))` (Audio2ExpressionInfer,
        which calls `.cuda()` on the current device and loads `cfg.weight`); weights
        `pretrained_models/lam_audio2exp_streaming.tar` from HF `3DAIGC/LAM_audio2exp`; the backbone is
        wav2vec2 (`facebook/wav2vec2-base-960h`, config `configs/wav2vec2_config.json`);
      - `infer.infer_streaming_audio(audio, sample_rate, context) -> (output, context)`: any input
        rate (resampled inside to cfg.audio_sr = 16 kHz), `output["expression"]` = (frames, 52) ARKit
        weights at 30 fps, frames = ceil(seconds * 30); `context=None` on the first call; it keeps the
        last 64 frames of audio/expression for continuity, smoothing and blinks. The repo's demo feeds
        1 s chunks;
      - columns follow `models.utils.ARKitBlendShape` (alphabetical, see LAM_ARKIT_ORDER).
    """

    def __init__(self, repo_dir: str | Path, weight: str | Path | None = None, device: str = "cuda:0",
                 work_dir: str | Path = "outputs/lam_a2e"):
        import threading

        import torch

        self.repo = Path(repo_dir).resolve()
        self.weight = Path(weight).resolve() if weight else self.repo / "pretrained_models" / "lam_audio2exp_streaming.tar"
        self.device = torch.device(device)
        self.names: tuple[str, ...] = LAM_ARKIT_ORDER
        self._torch = torch
        self._lock = threading.Lock()
        config = self.repo / "configs" / "lam_audio2exp_config_streaming.py"
        if not config.exists():
            raise FileNotFoundError(f"{config} not found: clone LAM_Audio2Expression into {self.repo}")
        if not self.weight.exists():
            raise FileNotFoundError(f"{self.weight} not found: download 3DAIGC/LAM_audio2exp (see setup/server.md)")
        # The repo's packages are top-level ("engines", "models", "utils"), imported from its folder.
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        from engines.defaults import default_config_parser, default_setup
        from engines.infer import INFER

        try:
            from models.utils import ARKitBlendShape

            self.names = tuple(ARKitBlendShape)
        except Exception:
            log.warning("LAM: models.utils.ARKitBlendShape not importable; assuming alphabetical order")
        options = {
            "weight": str(self.weight),
            "save_path": str(Path(work_dir).resolve()),
            "model.backbone.wav2vec2_config_path": str(self.repo / "configs" / "wav2vec2_config.json"),
        }
        cfg = default_setup(default_config_parser(str(config), options))
        # LAM loads its checkpoint with a bare torch.load, which torch >= 2.6 refuses for a pickled file
        # (weights_only). The file is the one named above; full loading is allowed only while LAM is built.
        plain_load = torch.load

        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return plain_load(*args, **kwargs)

        torch.load = _load
        try:
            with torch.cuda.device(self.device):
                self.infer = INFER.build(dict(type=cfg.infer.type, cfg=cfg))
                self.infer.model.eval()
        finally:
            torch.load = plain_load
        # LAM's wav2vec2 encoder sets config.output_attentions on every call, which transformers >= 4.5x refuses
        # under SDPA attention ("not supported ... set it to 'eager'"); LAM's own error handler then hides it and
        # every chunk failed (10 Dec, server). Eager attention, as LAM was written for, avoids it.
        from transformers import PreTrainedModel
        for module in self.infer.model.modules():
            if isinstance(module, PreTrainedModel):
                module.config._attn_implementation = "eager"
        log.info("LAM_Audio2Expression loaded on %s from %s", self.device, self.weight)

    def __call__(self, audio: np.ndarray, sample_rate: int, context):
        """(expression (frames, 52) at 30 fps in `self.names` order, new context)."""
        with self._lock, self._torch.no_grad(), self._torch.cuda.device(self.device):
            result = self.infer.infer_streaming_audio(audio, sample_rate, context)
        if result is None:  # its error path returns nothing
            raise RuntimeError("infer_streaming_audio failed")
        output, context = result
        return np.asarray(output["expression"], np.float32), context


class Lam2ExpressionMouthDriver:
    """Mouth driver on a shared `LamAudio2Expression` model.

    Audio is fed to the model in chunks of `chunk_s`, a multiple of 0.2 s, so 30 fps and 25 fps frames
    line up exactly (0.4 s -> 12 LAM frames -> 10 output frames); each chunk's 52 ARKit columns are
    mapped by name to the 22 MOUTH_ARTICULATION channels and resampled to 25 fps. A chunk the model
    fails on falls back to the loudness driver, so a broken model never stops the voice.
    """

    fps = MOUTH_FPS

    def __init__(self, model: LamAudio2Expression, chunk_s: float = 0.4):
        if chunk_s <= 0 or abs(chunk_s / 0.2 - round(chunk_s / 0.2)) > 1e-6:
            raise ValueError("chunk_s must be a positive multiple of 0.2 s")
        self.model = model
        self.chunk = int(round(chunk_s * SAMPLE_RATE))
        self._fallback = NullMouthDriver()
        self.reset()

    def reset(self) -> None:
        self._context = None
        self._buf = np.zeros(0, np.float32)
        self._t0: float | None = None
        self._fallback.reset()

    def __call__(self, audio: np.ndarray, t_ms: int) -> list[MouthFrame]:
        audio = np.asarray(audio, np.float32).reshape(-1)
        if self._t0 is None:
            self._t0 = float(t_ms)
        self._buf = np.concatenate([self._buf, audio])
        out: list[MouthFrame] = []
        while self._buf.size >= self.chunk:
            out += self._run(self._buf[: self.chunk])
            self._buf = self._buf[self.chunk:]
        return out

    def flush(self) -> list[MouthFrame]:
        if self._buf.size == 0:
            self.reset()
            return []
        step = int(0.2 * SAMPLE_RATE)
        n = -(-self._buf.size // step) * step  # pad to a multiple of 0.2 s
        out = self._run(np.pad(self._buf, (0, n - self._buf.size)))
        self.reset()
        return out

    def _run(self, chunk: np.ndarray) -> list[MouthFrame]:
        n_out = int(round(chunk.size / SAMPLES_PER_FRAME))
        t0 = self._t0
        self._t0 += chunk.size * 1000.0 / SAMPLE_RATE
        try:
            exp, self._context = self.model(chunk, SAMPLE_RATE, self._context)
            art = resample_frames(articulation_from_named(exp, self.model.names), 30.0, MOUTH_FPS, n_out)
        except Exception as exc:
            log.warning("LAM mouth driver failed on a chunk (%s); using loudness", exc)
            frames = [self._fallback._frame(t0 + k * 40.0, chunk[k * SAMPLES_PER_FRAME:(k + 1) * SAMPLES_PER_FRAME])[1]
                      for k in range(n_out)]
            art = np.stack(frames) if frames else np.zeros((0, N_ARTICULATION), np.float32)
        return [(_center_ms(t0 + k * 40.0), art[k]) for k in range(art.shape[0])]


class NetMouthDriver:
    """Mouth driver on SemFace's own audio -> mouth model (semface/server/mouth_net.py, shared runner).

    The clause's 24 kHz audio is predicted 0.4 s at a time from a fixed 2.2 s window (1.6 s before the chunk,
    the chunk, 0.2 s after it; silence outside the clause), resampled to 16 kHz. A chunk's 10 frames are
    emitted once 0.2 s of audio after it has arrived, or at flush. Outputs are relative to the neutral face,
    as webcam codes are. A failing model falls back to the loudness driver for that chunk.
    """

    fps = MOUTH_FPS

    def __init__(self, runner):
        from . import mouth_net as mn

        self.runner = runner
        self._mn = mn
        ratio = SAMPLE_RATE / mn.SR
        self.chunk = int(round(mn.CHUNK * ratio))   # 9600
        self.left = int(round(mn.LEFT * ratio))     # 38400
        self.right = int(round(mn.RIGHT * ratio))   # 4800
        self._fallback = NullMouthDriver()
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, np.float32)  # clause audio from clause sample self._off on
        self._off = 0
        self._seen = 0                       # clause samples received
        self._done = 0                       # clause samples whose frames went out
        self._t0: float | None = None        # t_ms of clause sample 0
        self._fallback.reset()

    def __call__(self, audio: np.ndarray, t_ms: int) -> list[MouthFrame]:
        audio = np.asarray(audio, np.float32).reshape(-1)
        if self._t0 is None:
            self._t0 = float(t_ms)
        self._buf = np.concatenate([self._buf, audio])
        self._seen += audio.size
        out: list[MouthFrame] = []
        while self._seen - self._done >= self.chunk + self.right:
            out += self._run()
        return out

    def flush(self) -> list[MouthFrame]:
        out: list[MouthFrame] = []
        while self._seen > self._done:
            out += self._run()
        self.reset()
        return out

    def _window(self, start: int) -> np.ndarray:
        """Clause samples [start - left, start + chunk + right) at 24 kHz, zeros outside what exists."""
        w = np.zeros(self.left + self.chunk + self.right, np.float32)
        a, b = start - self.left, start + self.chunk + self.right
        lo, hi = max(a, self._off), min(b, self._seen)
        if hi > lo:
            w[lo - a:hi - a] = self._buf[lo - self._off:hi - self._off]
        return w

    def _run(self) -> list[MouthFrame]:
        from scipy.signal import resample_poly

        start = self._done
        n_out = min(self._mn.CHUNK_FRAMES, -(-(self._seen - start) // SAMPLES_PER_FRAME))
        w24 = self._window(start)
        t0 = self._t0 + start * 1000.0 / SAMPLE_RATE
        try:
            w16 = resample_poly(w24, self._mn.SR, SAMPLE_RATE).astype(np.float32)
            art = np.asarray(self.runner(w16[None])[0], np.float32)[:n_out]
        except Exception as exc:
            log.warning("mouth net failed on a chunk (%s); using loudness", exc)
            core = w24[self.left:self.left + self.chunk]
            art = np.stack([self._fallback._frame(t0 + k * 40.0, core[k * SAMPLES_PER_FRAME:(k + 1) * SAMPLES_PER_FRAME])[1]
                            for k in range(n_out)])
        self._done = start + self.chunk
        keep = max(0, self._done - self.left - self._off)  # drop audio no later window needs
        if keep:
            self._buf, self._off = self._buf[keep:], self._off + keep
        return [(_center_ms(t0 + k * 40.0), art[k]) for k in range(art.shape[0])]


class MouthFactory:
    """Makes one driver per translated stream: "null" (loudness), "lam" (LAM_Audio2Expression), "a2m" (our own
    audio -> mouth model, semface/server/mouth_net.py; one shared model each, loaded on first use), or "none"
    (no 'M' packets). A model that fails to load falls back to loudness."""

    KINDS = ("null", "lam", "a2m", "none")

    def __init__(self, kind: str = "null", lam_dir: str | Path = "third_party/LAM_Audio2Expression",
                 lam_weight: str | Path | None = None, device: str = "cuda:0", chunk_s: float = 0.4,
                 work_dir: str | Path = "outputs/lam_a2e", a2m_path: str | Path | None = None):
        if kind not in self.KINDS:
            raise ValueError(f"unknown mouth driver '{kind}' ({', '.join(self.KINDS)})")
        self.kind = kind
        self._lam_args = dict(repo_dir=lam_dir, weight=lam_weight, device=device, work_dir=work_dir)
        self._a2m_args = dict(path=a2m_path, device=device)
        self._chunk_s = chunk_s
        self._lam: LamAudio2Expression | None = None
        self._net = None
        self._lam_failed = False  # (kept name) the chosen model failed to load

    @property
    def failed(self) -> bool:
        return self._lam_failed

    @property
    def needs_gpu(self) -> bool:
        return self.kind in ("lam", "a2m")

    def load(self) -> None:
        """Load the shared model now (else on the first stream)."""
        if self._lam_failed:
            return
        if self.kind == "lam" and self._lam is None:
            try:
                self._lam = LamAudio2Expression(**self._lam_args)
            except Exception as exc:
                self._lam_failed = True
                log.error("LAM_Audio2Expression unavailable (%s); mouth falls back to loudness", exc)
        elif self.kind == "a2m" and self._net is None:
            try:
                from .mouth_net import MouthNetRunner

                if not self._a2m_args["path"]:
                    raise FileNotFoundError("no model file given (--mouth-net)")
                self._net = MouthNetRunner(**self._a2m_args)
                log.info("audio->mouth model loaded on %s from %s", self._a2m_args["device"], self._a2m_args["path"])
            except Exception as exc:
                self._lam_failed = True
                log.error("audio->mouth model unavailable (%s); mouth falls back to loudness", exc)

    def __call__(self) -> MouthDriver | None:
        if self.kind == "none":
            return None
        if self.kind == "lam":
            self.load()
            if self._lam is not None:
                return Lam2ExpressionMouthDriver(self._lam, self._chunk_s)
        if self.kind == "a2m":
            self.load()
            if self._net is not None:
                return NetMouthDriver(self._net)
        return NullMouthDriver()
