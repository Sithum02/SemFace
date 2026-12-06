"""tools/extract_code.py end to end with fake `cv2` and fake `mediapipe`
modules (numpy only): reading frames, tracking, saving .npz/.json, stats.

Run:  python -m tests.test_tracker_extract_tool
"""
from __future__ import annotations

import importlib
import importlib.machinery
import json
import sys
import traceback
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import test_tracker_fake_mediapipe as FM  # noqa: E402


def install_fake_cv2(n_frames: int = 40) -> None:
    cv2 = types.ModuleType("cv2")
    cv2.__spec__ = importlib.machinery.ModuleSpec("cv2", None)
    cv2.CAP_PROP_FPS = 5
    cv2.COLOR_BGR2RGB = 4
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.LINE_AA = 16

    class VideoCapture:
        def __init__(self, src):
            self.i = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 25.0

        def read(self):
            if self.i >= n_frames:
                return False, None
            self.i += 1
            v = 0 if 20 <= self.i < 25 else 128                  # 5 dark frames -> no face
            return True, np.full((120, 160, 3), v, np.uint8)

        def release(self):
            pass

    class VideoWriter:
        def __init__(self, path, fourcc, fps, size):
            self.path, self.n = path, 0

        def write(self, frame):
            self.n += 1

        def release(self):
            Path(self.path).write_bytes(b"fake video")

    cv2.VideoCapture = VideoCapture
    cv2.VideoWriter = VideoWriter
    cv2.VideoWriter_fourcc = lambda *a: 0
    cv2.cvtColor = lambda img, code: img[..., ::-1].copy()
    cv2.circle = cv2.putText = cv2.rectangle = lambda *a, **k: None
    sys.modules["cv2"] = cv2


def test_extract_tool_runs():
    out_dir = ROOT / "outputs" / "tests"
    out_npz = out_dir / "extract_fake.npz"
    model = out_dir / "fake_face_landmarker.task"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"fake")
    try:
        install_fake_cv2()
        FM.install_fake_mediapipe()
        sys.modules.pop("semface.tracker.mediapipe_tracker", None)
        tool = importlib.import_module("tools.extract_code")
        rc = tool.main(["clip.mp4", "--out", str(out_npz), "--model", str(model),
                        "--overlay", str(out_dir / "extract_fake.mp4"), "--save-landmarks"])
        assert rc == 0
        z = np.load(out_npz)
        assert z["pose"].shape == (40, 6) and z["blend"].shape == (40, 52)
        assert z["landmarks"].shape == (40, 478, 3)
        assert int((z["flags"] & 1).sum()) == 5
        assert z["t_ms"][1] == 40
        stats = json.loads(out_npz.with_suffix(".json").read_text())
        assert abs(stats["no_face_pct"] - 12.5) < 1e-9
        assert stats["rate"]["raw_kbps"] > stats["rate"]["arithmetic_kbps"] > 0
        assert set(stats["jitter"]) >= {"yaw", "jawOpen"}
        assert (out_dir / "extract_fake.mp4").exists()
    finally:
        sys.modules.pop("cv2", None)
        FM._cleanup()


def test_jitter():
    tool = importlib.import_module("tools.extract_code")
    x = np.zeros((10, 2))
    x[:, 1] = np.arange(10) ** 2                     # constant second difference 2
    face = np.ones(10, bool)
    j = tool.jitter(x, face)
    assert np.allclose(j, 0)
    x[5, 0] = 1.0
    face[7] = False
    assert tool.jitter(x, face)[0] > 0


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
