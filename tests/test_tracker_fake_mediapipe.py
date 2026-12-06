"""MediaPipeTracker driven by a *fake* `mediapipe` module, so its wiring
(options, timestamps, conversion, smoothing, no-face, live-stream callback)
is tested without MediaPipe installed. Numpy only.

Run:  python -m tests.test_tracker_fake_mediapipe
"""
from __future__ import annotations

import enum
import importlib
import importlib.machinery
import sys
import tempfile
import traceback
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semface.code.channels import ARKIT_INDEX  # noqa: E402
from semface.code.mediapipe_order import MEDIAPIPE_52  # noqa: E402
from semface.code.pose_utils import euler_to_matrix  # noqa: E402

CALLS: dict = {}


def _fake_result(t_ms: int, face: bool):
    if not face:
        return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    lm = [SimpleNamespace(x=0.3 + 0.4 * (i % 2), y=0.2 + 0.5 * ((i // 2) % 2), z=0.0) for i in range(478)]
    cats = [SimpleNamespace(category_name=n, score=0.0, index=i, display_name="") for i, n in enumerate(MEDIAPIPE_52)]
    cats[MEDIAPIPE_52.index("jawOpen")].score = 0.6
    cats[MEDIAPIPE_52.index("eyeBlinkLeft")].score = 0.9
    M = np.eye(4)
    M[:3, :3] = euler_to_matrix(20, -5, 3)
    return SimpleNamespace(face_landmarks=[lm], face_blendshapes=[cats], facial_transformation_matrixes=[M])


def install_fake_mediapipe() -> None:
    class RunningMode(enum.Enum):
        IMAGE = 1
        VIDEO = 2
        LIVE_STREAM = 3

    class FaceLandmarker:
        def __init__(self, opts):
            self.opts = opts
            CALLS["options"] = opts
            CALLS["ts"] = []

        @classmethod
        def create_from_options(cls, opts):
            return cls(opts)

        def detect_for_video(self, image, ts):
            CALLS["ts"].append(ts)
            return _fake_result(ts, face=image.data.mean() > 10)

        def detect(self, image):
            return _fake_result(0, face=True)

        def detect_async(self, image, ts):
            CALLS["ts"].append(ts)
            self.opts.result_callback(_fake_result(ts, face=True), image, ts)

        def close(self):
            CALLS["closed"] = True

    class Image:
        def __init__(self, image_format, data):
            self.data, self.height, self.width = data, data.shape[0], data.shape[1]

    mp = types.ModuleType("mediapipe")
    mp.__spec__ = importlib.machinery.ModuleSpec("mediapipe", None)
    vision = SimpleNamespace(FaceLandmarker=FaceLandmarker, RunningMode=RunningMode,
                             FaceLandmarkerOptions=lambda **kw: SimpleNamespace(**kw))
    mp.tasks = SimpleNamespace(BaseOptions=lambda **kw: SimpleNamespace(**kw), vision=vision)
    mp.Image = Image
    mp.ImageFormat = SimpleNamespace(SRGB=1)
    sys.modules["mediapipe"] = mp


def _tracker(**kw):
    install_fake_mediapipe()
    sys.modules.pop("semface.tracker.mediapipe_tracker", None)
    mod = importlib.import_module("semface.tracker.mediapipe_tracker")
    model = Path(tempfile.gettempdir()) / "fake_face_landmarker.task"
    model.write_bytes(b"fake")
    return mod, mod.MediaPipeTracker(str(model), **kw)


def _cleanup():
    sys.modules.pop("mediapipe", None)
    sys.modules.pop("semface.tracker.mediapipe_tracker", None)


def test_video_mode_codes():
    try:
        mod, tr = _tracker(smoothing=False)
        opts = CALLS["options"]
        assert opts.output_face_blendshapes and opts.output_facial_transformation_matrixes
        assert opts.running_mode.name == "VIDEO" and opts.num_faces == 1
        frame = np.full((480, 640, 3), 128, np.uint8)
        code = tr.track(frame, 1000)
        assert code.t_ms == 1000 and not code.no_face
        assert np.isclose(code.blend[ARKIT_INDEX["jawOpen"]], 0.6)
        assert np.isclose(code.blend[ARKIT_INDEX["eyeBlinkLeft"]], 0.9)
        assert np.allclose(code.pose[:3], [20, -5, 3], atol=1e-3)
        assert np.allclose(code.pose[3:5], [0.0, -0.1], atol=1e-5)    # box x 0.3..0.7, y 0.2..0.7
        res = tr.process(frame, 1000)                                  # same stamp -> bumped for MediaPipe
        assert CALLS["ts"][-2:] == [1000, 1001] and res.code.t_ms == 1000
        assert res.landmarks.shape == (478, 3) and res.matrix.shape == (4, 4)
        dark = tr.track(np.zeros((480, 640, 3), np.uint8), 1040)
        assert dark.no_face and not dark.blend.any()
        tr.close()
        assert CALLS.get("closed")
    finally:
        _cleanup()


def test_mirrored_and_smoothing():
    try:
        _, tr = _tracker(smoothing=True, mirrored_input=True)
        frame = np.full((480, 640, 3), 128, np.uint8)
        codes = [tr.track(frame, 1000 + 40 * k) for k in range(5)]
        c = codes[-1]
        assert np.isclose(c.blend[ARKIT_INDEX["eyeBlinkRight"]], 0.9, atol=1e-4)   # swapped back
        assert np.isclose(c.pose[0], -20, atol=1e-2) and np.isclose(c.pose[2], -3, atol=1e-2)
        raw = tr.process(frame, 1200)
        assert raw.raw_blend is not None and raw.infer_ms >= 0
    finally:
        _cleanup()


def test_live_stream_mode():
    try:
        _, tr = _tracker(mode="live_stream", smoothing=False)
        assert CALLS["options"].running_mode.name == "LIVE_STREAM"
        assert callable(CALLS["options"].result_callback)
        code = tr.track(np.full((240, 320, 3), 100, np.uint8), 5000)
        assert code.t_ms == 5000 and not code.no_face                 # fake calls back at once
    finally:
        _cleanup()


def test_app_can_find_the_tracker_class():
    """The app picks the first class in the module that has track()."""
    try:
        mod, tr = _tracker()
        import inspect
        found = [o for _, o in inspect.getmembers(mod, inspect.isclass)
                 if o.__module__ == mod.__name__ and callable(getattr(o, "track", None))]
        assert found == [mod.MediaPipeTracker]
    finally:
        _cleanup()


def test_import_without_mediapipe_raises_importerror():
    _cleanup()
    if importlib.util.find_spec("mediapipe") is not None:
        print("    (skipped: real mediapipe installed)")
        return
    try:
        importlib.import_module("semface.tracker.mediapipe_tracker")
    except ImportError:
        pass
    else:
        raise AssertionError("expected ImportError without mediapipe")
    finally:
        sys.modules.pop("semface.tracker.mediapipe_tracker", None)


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
