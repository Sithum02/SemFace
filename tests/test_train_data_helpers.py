"""Shared helpers for the train/data tests: a synthetic talking-head video
(PyAV) and a fake tracker, so the pipeline runs end to end on the CPU
without MediaPipe or real faces.

The video: a bright square (the "face") moving over a grey background, a
patch in the top-left corner whose grey level encodes the source frame index,
optional all-dark frames (no face), and an optional 440 Hz AAC tone.

Run:  python -m tests.test_train_data_helpers
"""
from __future__ import annotations

import sys
import traceback
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.semantic_code import SemanticCode  # noqa: E402

W, H = 160, 120
FACE = 40                                         # side of the bright square, px


def index_level(i: int) -> int:
    """Grey level that encodes source frame i (survives H.264 within +-4)."""
    return 30 + 10 * (i % 20)


def face_xy(i: int) -> tuple[int, int]:
    return 50 + (i % 10), 30 + (i % 7)


def make_frame(i: int, dark: bool = False) -> np.ndarray:
    img = np.full((H, W, 3), 20 if dark else 100, np.uint8)
    if not dark:
        x, y = face_xy(i)
        img[y:y + FACE, x:x + FACE] = 220
    img[:16, :16] = index_level(i)
    return img


def make_video(path: Path, n: int, fps: float = 30.0, *, audio: bool = True, dark: set[int] = frozenset(),
               tone_hz: float = 440.0, audio_rate: int = 44100) -> Path:
    import av
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        v.width, v.height, v.pix_fmt = W, H, "yuv420p"
        v.options = {"crf": "10", "preset": "ultrafast"}
        a = None
        if audio:                                    # every stream must exist before the first mux
            a = c.add_stream("aac", rate=audio_rate)
            a.layout = "stereo"
        for i in range(n):
            for pkt in v.encode(av.VideoFrame.from_ndarray(make_frame(i, i in dark), format="rgb24")):
                c.mux(pkt)
        for pkt in v.encode():
            c.mux(pkt)
        if a is not None:
            total = int(n / fps * audio_rate)
            t = np.arange(total) / audio_rate
            x = (0.3 * np.sin(2 * np.pi * tone_hz * t)).astype(np.float32)
            for s in range(0, total, 1024):
                chunk = np.stack([x[s:s + 1024]] * 2)
                fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk), format="fltp", layout="stereo")
                fr.sample_rate = audio_rate
                fr.pts = s
                for pkt in a.encode(fr):
                    c.mux(pkt)
            for pkt in a.encode():
                c.mux(pkt)
    return path


class FakeTracker:
    """Stands in for MediaPipeTracker: finds the bright square, returns its
    box as tx, ty, s (like position_from_landmarks) and a fake expression
    whose jawOpen follows the frame index."""

    def __init__(self) -> None:
        self.closed = False

    def process(self, rgb: np.ndarray, t_ms: int):
        h, w = rgb.shape[:2]
        mask = rgb[..., 0] > 180
        mask[:16, :16] = False                      # the frame-index patch is not a face
        if not mask.any():
            return SimpleNamespace(code=SemanticCode.empty(t_ms), landmarks=None, matrix=None,
                                   raw_pose=None, raw_blend=None, infer_ms=0.1)
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min() / w, (xs.max() + 1) / w, ys.min() / h, (ys.max() + 1) / h
        s = np.log(np.sqrt((x1 - x0) * w * (y1 - y0) * h) / h)
        pose = np.array([0, 0, 0, x0 + x1 - 1, y0 + y1 - 1, s], np.float32)
        blend = np.zeros(52, np.float32)
        blend[ARKIT_INDEX["jawOpen"]] = (t_ms // 40 % 10) / 10.0
        g = np.linspace(0, 1, 478)
        lm = np.stack([x0 + (x1 - x0) * g, y0 + (y1 - y0) * g[::-1], np.zeros(478)], 1).astype(np.float32)
        code = SemanticCode(t_ms, pose, blend)
        return SimpleNamespace(code=code, landmarks=lm, matrix=np.eye(4, dtype=np.float32), raw_pose=pose,
                               raw_blend=blend, infer_ms=0.1)

    def close(self) -> None:
        self.closed = True


def fake_tracker_factory() -> FakeTracker:
    """Module-level, so spawned pool workers can unpickle it."""
    return FakeTracker()


def test_make_video_roundtrip():
    import tempfile
    from train.data.video_io import count_frames, probe
    with tempfile.TemporaryDirectory() as td:
        p = make_video(Path(td) / "v.mp4", 12, 30.0)
        info = probe(p)
        assert (info.width, info.height) == (W, H) and abs(info.fps - 30) < 1e-6 and info.has_audio
        assert count_frames(p) == 12


def _run(ns: dict) -> int:
    fails = 0
    for name, fn in list(ns.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                fails += 1
                traceback.print_exc()
                print(f"FAIL {name}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run(globals()) else 0)
