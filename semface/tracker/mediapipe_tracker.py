"""MediaPipe Face Landmarker -> SemanticCode (the stage-1 sender tracker).

    tracker = MediaPipeTracker()                     # VIDEO mode, smoothing on
    code = tracker.track(rgb_uint8_hxwx3, t_ms)      # SemanticCode
    res = tracker.process(rgb, t_ms)                 # + landmarks, matrix, raw values

* blend: MediaPipe's 52 blendshape scores mapped *by name* into ARKit order
  (`_neutral` dropped, tongueOut = 0; MediaPipe's cheekPuff is weak).
* yaw/pitch/roll: from the facial transformation matrix (pose_utils convention:
  yaw > 0 = turning to the subject's left, pitch > 0 = looking down, roll > 0
  = counter-clockwise in the un-mirrored image).
* tx, ty, s: from the bounding box of the 478 landmarks (convert.py).
* FLAG_NO_FACE when no face is found (pose and blend are then zero).
* Optional One-Euro smoothing per channel; filters reset when the face is lost.

Feed the camera frame as captured, not the mirrored selfie preview (see
convert.py); set mirrored_input=True otherwise.

Running modes: "video" (default; synchronous, one result per frame, for files
and for a webcam read on a worker thread) and "live_stream" (asynchronous;
track() returns the newest finished result, which may be a frame old, and
MediaPipe may drop frames when busy).

This module needs `mediapipe`; importing it without mediapipe raises
ImportError (so callers such as the app can fall back). The numpy-only helpers
are in convert.py and one_euro.py.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from semface.code.semantic_code import FLAG_NO_FACE, SemanticCode

from . import smoothing as _smooth
from semface.code.lip_refine import lip_points

from .convert import angles_from_matrix, categories_to_arkit, mirror_code, position_from_landmarks

if importlib.util.find_spec("mediapipe") is None:      # cheap check; the real import is lazy
    raise ImportError("mediapipe is not installed; see setup/tracker.md "
                      "(pip install mediapipe==0.10.35)")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO_ROOT / "weights" / "mediapipe" / "face_landmarker.task"


@dataclass
class TrackerConfig:
    model_path: str = str(DEFAULT_MODEL)
    mode: str = "video"                  # "video" | "live_stream" | "image"
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    mirrored_input: bool = False         # True if frames are a mirrored selfie view
    pose_signs: tuple[float, float, float] = (1.0, 1.0, 1.0)   # fix yaw/pitch/roll signs if a check says so
    smoothing: bool = True
    # One-Euro settings: (min_cutoff Hz, beta). Angles are in degrees, so
    # their beta is small; blend speeds reach ~10/s on blinks.
    angle_filter: tuple[float, float] = _smooth.ANGLES
    position_filter: tuple[float, float] = _smooth.POSITION
    blend_filter: tuple[float, float] = _smooth.OTHER     # eyes, brows, cheeks, nose
    mouth_filter: tuple[float, float] = _smooth.MOUTH     # faster: speech is (smoothing.py says why)
    d_cutoff: float = 1.0


@dataclass
class TrackResult:
    code: SemanticCode
    landmarks: Optional[np.ndarray] = None      # (478, 3) normalised x, y in [0, 1], z relative
    matrix: Optional[np.ndarray] = None         # (4, 4) canonical face -> camera
    raw_pose: Optional[np.ndarray] = None       # before smoothing
    raw_blend: Optional[np.ndarray] = None
    infer_ms: float = 0.0
    extra: dict = field(default_factory=dict)


def _mp_api():
    """Import MediaPipe's Tasks API (doc-style names, with a fallback path)."""
    import mediapipe as mp
    try:
        tasks = mp.tasks
        api = dict(BaseOptions=tasks.BaseOptions, FaceLandmarker=tasks.vision.FaceLandmarker,
                   FaceLandmarkerOptions=tasks.vision.FaceLandmarkerOptions,
                   RunningMode=tasks.vision.RunningMode)
    except AttributeError:
        from mediapipe.tasks.python import BaseOptions, vision
        api = dict(BaseOptions=BaseOptions, FaceLandmarker=vision.FaceLandmarker,
                   FaceLandmarkerOptions=vision.FaceLandmarkerOptions, RunningMode=vision.RunningMode)
    api["Image"], api["ImageFormat"] = mp.Image, mp.ImageFormat
    return api


class MediaPipeTracker:
    """Camera frames (RGB uint8) -> SemanticCode. Not thread-safe: call it
    from one thread."""

    name = "mediapipe"

    def __init__(self, model_path: str | None = None, *, mode: str | None = None,
                 smoothing: bool | None = None, mirrored_input: bool | None = None,
                 config: TrackerConfig | None = None) -> None:
        cfg = config or TrackerConfig()
        if model_path is not None:
            cfg.model_path = str(model_path)
        if mode is not None:
            cfg.mode = mode
        if smoothing is not None:
            cfg.smoothing = smoothing
        if mirrored_input is not None:
            cfg.mirrored_input = mirrored_input
        self.cfg = cfg
        path = Path(cfg.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"face_landmarker.task not found at {path}; see setup/tracker.md")
        self._api = api = _mp_api()
        modes = {"video": api["RunningMode"].VIDEO, "live_stream": api["RunningMode"].LIVE_STREAM,
                 "image": api["RunningMode"].IMAGE}
        if cfg.mode not in modes:
            raise ValueError(f"mode must be one of {list(modes)}")
        self._lock = threading.Lock()
        self._latest: Optional[TrackResult] = None
        self._sizes: dict[int, tuple[int, int]] = {}            # mp timestamp -> (w, h), live mode
        self._t_map: dict[int, int] = {}                        # mp timestamp -> caller t_ms
        kwargs = dict(
            base_options=api["BaseOptions"](model_asset_path=str(path)),
            running_mode=modes[cfg.mode],
            num_faces=cfg.num_faces,
            min_face_detection_confidence=cfg.min_face_detection_confidence,
            min_face_presence_confidence=cfg.min_face_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        if cfg.mode == "live_stream":
            kwargs["result_callback"] = self._on_result
        self._landmarker = api["FaceLandmarker"].create_from_options(api["FaceLandmarkerOptions"](**kwargs))
        self._last_ts = -1
        self.last_lips: Optional[np.ndarray] = None            # the newest frame's lip points (code/lip_refine.py)
        self.last_landmarks: Optional[np.ndarray] = None       # the newest frame's 478 points, normalised (app/authenticity.py)
        self._make_filters()

    # ── public API ───────────────────────────────────────────────────────────

    def track(self, rgb: np.ndarray, t_ms: int) -> SemanticCode:
        """One frame -> its SemanticCode (live_stream: the newest finished one)."""
        return self.process(rgb, t_ms).code

    def process(self, rgb: np.ndarray, t_ms: int) -> TrackResult:
        """One frame -> TrackResult (code + landmarks + matrix + raw values)."""
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected an RGB uint8 image HxWx3")
        image = self._api["Image"](image_format=self._api["ImageFormat"].SRGB, data=rgb)
        ts = self._next_ts(int(t_ms))
        h, w = rgb.shape[:2]
        if self.cfg.mode == "live_stream":
            with self._lock:
                self._sizes[ts] = (w, h)
                self._t_map[ts] = int(t_ms)
            self._landmarker.detect_async(image, ts)
            with self._lock:
                latest = self._latest
            return latest if latest is not None else TrackResult(SemanticCode.empty(int(t_ms) & 0xFFFFFFFF))
        t0 = time.perf_counter()
        if self.cfg.mode == "video":
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return self._convert(result, int(t_ms), w, h, infer_ms)

    def reset(self) -> None:
        """Forget smoothing state (e.g. after a cut in a video)."""
        self._make_filters()

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "MediaPipeTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ── internals ────────────────────────────────────────────────────────────

    def _make_filters(self) -> None:
        c = self.cfg
        self._pose_f = _smooth.pose_filter(c.angle_filter, c.position_filter, c.d_cutoff)
        self._blend_f = _smooth.blend_filter(c.mouth_filter, c.blend_filter, c.d_cutoff)
        self._lip_f = _smooth.lip_filter()

    def _next_ts(self, t_ms: int) -> int:
        """MediaPipe needs strictly increasing timestamps."""
        ts = t_ms if t_ms > self._last_ts else self._last_ts + 1
        self._last_ts = ts
        return ts

    def _on_result(self, result, output_image, timestamp_ms: int) -> None:
        with self._lock:
            w, h = self._sizes.pop(timestamp_ms, (output_image.width, output_image.height))
            t_ms = self._t_map.pop(timestamp_ms, timestamp_ms)
            for d in (self._sizes, self._t_map):        # drop stamps of frames MediaPipe skipped
                for k in [k for k in d if k < timestamp_ms]:
                    del d[k]
        res = self._convert(result, t_ms, w, h, 0.0)
        with self._lock:
            self._latest = res

    def _convert(self, result, t_ms: int, w: int, h: int, infer_ms: float) -> TrackResult:
        t32 = t_ms & 0xFFFFFFFF
        if not result.face_landmarks:
            self._make_filters()
            self.last_lips = None
            self.last_landmarks = None
            return TrackResult(SemanticCode.empty(t32), infer_ms=infer_ms)
        lm = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]], np.float32)
        self.last_landmarks = lm
        blend = categories_to_arkit(result.face_blendshapes[0]) if result.face_blendshapes \
            else np.zeros(52, np.float32)
        M = np.asarray(result.facial_transformation_matrixes[0], np.float64).reshape(4, 4) \
            if result.facial_transformation_matrixes else None
        angles = angles_from_matrix(M) if M is not None else np.zeros(3, np.float32)
        angles = angles * np.asarray(self.cfg.pose_signs, np.float32)
        pose = np.concatenate([angles, position_from_landmarks(lm, w, h)]).astype(np.float32)
        raw = SemanticCode(t32, pose, blend)
        if self.cfg.mirrored_input:
            raw = mirror_code(raw)
        code = raw
        lips = None if M is None or self.cfg.mirrored_input else lip_points(lm, raw.pose[:3], w, h)
        if self.cfg.smoothing:
            t_s = t_ms / 1000.0
            if lips is not None:
                lips = self._lip_f(lips.ravel(), t_s).reshape(lips.shape)
            code = SemanticCode(t32, self._pose_f(raw.pose, t_s),
                                np.clip(self._blend_f(raw.blend, t_s), 0.0, 1.0))
        self.last_lips = lips
        return TrackResult(code, lm, M, raw.pose, raw.blend, infer_ms)


__all__ = ["MediaPipeTracker", "TrackerConfig", "TrackResult", "DEFAULT_MODEL"]
