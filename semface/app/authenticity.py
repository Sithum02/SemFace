# coding: utf-8
"""Authenticity: is the person at the camera the owner of the face being sent?

Why (15 Dec 2026): SemFace sends movements, not pictures, so anyone's movements can drive anyone's avatar. A viewer
cannot tell who is really behind a face. So the sender compares a face fingerprint (ArcFace, 512 numbers) of the live
camera face with the fingerprint of the avatar's own photo, and tells the other side; the viewer then sees a warning
on that person's tile ("This face is being driven by someone else").

Zero added delay, by design:
* `offer()` is called from the capture thread after a frame has been tracked and sent. It only keeps a reference to
  that frame and its landmarks (the tracker's own, no extra tracking). Nothing waits for the check.
* A worker thread looks at the newest offered frame about once a second, aligns the face on MediaPipe's five points
  and embeds it: on the GPU in fp16 on its own CUDA stream (a few ms, never blocking the renderer's stream), else on
  the CPU with one thread.
* The result is a state (None = not known yet, True = same person, False = someone else) sent as part of the existing
  'state' control message only when it changes.

Decisions use hysteresis over a running mean, so one bad frame (a turned head, a blink, motion blur) neither raises
nor clears a warning: below LOW three checks in a row -> someone else; above HIGH three in a row -> the owner.
ArcFace cosine similarity is ~0.5-0.8 for one person (photo against webcam), below ~0.2 for two people.

Limits: the check runs on the sender, so a modified client could lie; it protects viewers from someone using an
honest copy of the app with another person's avatar.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("authenticity")

# MediaPipe Face Landmarker (478 points) -> ArcFace's five points, image order: image-left eye, image-right eye,
# nose tip, image-left mouth corner, image-right mouth corner.
FIVE_IDX = ((33, 133), (362, 263), (1,), (61,), (291,))


def five_points(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """(5, 2) pixel points from MediaPipe's normalised landmarks (N >= 468, x, y[, z])."""
    lm = np.asarray(landmarks, np.float64)
    pts = np.array([lm[list(ix), :2].mean(0) for ix in FIVE_IDX])
    return pts * np.array([width, height], np.float64)


def as_rgb_uint8(img) -> np.ndarray:
    """HxWx3 uint8 from HWC/CHW, uint8 or 0..1 float (a tracked avatar's image)."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = a.transpose(1, 2, 0)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 + 1e-6 else 1.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a[..., :3])


class ArcFaceEmbedder:
    """insightface buffalo_l ArcFace R50 (train/refiner/identity.OnnxNet): aligned 112 px crop -> unit 512-vector."""

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        import cv2
        import torch
        from train.refiner.identity import ARCFACE_DST, OnnxNet, default_model_path, similarity_transform
        path = model_path or default_model_path()
        self.torch, self.cv2 = torch, cv2
        self._sim, self._dst = similarity_transform, ARCFACE_DST
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        net = OnnxNet(path).eval()
        self.half = self.device.type == "cuda"
        self.net = (net.half() if self.half else net).to(self.device)
        self.stream = torch.cuda.Stream(device=self.device) if self.half else None

    def embed(self, rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
        torch = self.torch
        M = self._sim(kps, self._dst)
        crop = self.cv2.warpAffine(np.ascontiguousarray(rgb), M, (112, 112), borderValue=0.0)
        x = torch.from_numpy(crop).permute(2, 0, 1).float().div(127.5).sub(1.0)[None]
        with torch.inference_mode():
            if self.stream is not None:
                with torch.cuda.stream(self.stream):
                    e = self.net(x.to(self.device, non_blocking=True).half()).float()
                self.stream.synchronize()
            else:
                n = torch.get_num_threads()
                torch.set_num_threads(1)
                try:
                    e = self.net(x)
                finally:
                    torch.set_num_threads(n)
        v = e[0].detach().cpu().numpy().astype(np.float64)
        return v / (np.linalg.norm(v) + 1e-12)


def photo_landmarks(rgb: np.ndarray) -> Optional[np.ndarray]:
    """MediaPipe landmarks of a still photo (separate image-mode tracker, the live one is untouched)."""
    from semface.tracker.mediapipe_tracker import MediaPipeTracker
    tr = MediaPipeTracker(mode="image", smoothing=False)
    try:
        code = tr.track(np.ascontiguousarray(rgb), 0)
        return None if (code is None or code.no_face) else getattr(tr, "last_landmarks", None)
    finally:
        tr.close()


class AuthGuard:
    """Background check of live face against the avatar's owner; `on_change(state, score)` when the verdict moves."""

    PERIOD_S = 1.0
    LOW, HIGH, NEED = 0.20, 0.30, 3
    EMA = 0.5

    def __init__(self, on_change: Callable[[Optional[bool], float], None],
                 embedder_factory: Callable[[], object] = ArcFaceEmbedder,
                 landmarks_of_photo: Callable[[np.ndarray], Optional[np.ndarray]] = photo_landmarks):
        self.on_change = on_change
        self._factory, self._photo_lm = embedder_factory, landmarks_of_photo
        self._emb = None
        self._owner: Optional[np.ndarray] = None
        self._owner_img: Optional[np.ndarray] = None
        self._latest = None                          # (rgb or bgr frame, landmarks, is_bgr)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Optional[bool] = None
        self.score = float("nan")
        self._mean: Optional[float] = None
        self._run = (None, 0)                        # (direction, count) of the current streak
        self.available = True

    # -- any thread ----------------------------------------------------------
    def set_owner(self, photo) -> None:
        """The avatar's photo (a new avatar resets the verdict)."""
        with self._lock:
            self._owner_img, self._owner = as_rgb_uint8(photo), None
            self._mean, self._run = None, (None, 0)
        self._set(None, float("nan"))

    def offer(self, frame: np.ndarray, landmarks: Optional[np.ndarray], bgr: bool = True) -> None:
        """The newest tracked camera frame; no copy, no work (capture thread)."""
        if landmarks is not None:
            self._latest = (frame, landmarks, bgr)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="authenticity", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # -- worker --------------------------------------------------------------
    def _loop(self):
        try:
            self._emb = self._factory()
        except Exception as exc:                     # no model here: the check is off, the call goes on
            self.available = False
            log.warning("authenticity check off: %s", exc)
            return
        while not self._stop.wait(self.PERIOD_S):
            try:
                self.step()
            except Exception:
                log.exception("authenticity check failed once")

    def step(self) -> Optional[float]:
        """One check of the newest frame (also called directly by the tests)."""
        with self._lock:
            owner, img = self._owner, self._owner_img
        if owner is None and img is not None:
            lm = self._photo_lm(img)
            if lm is None:
                return None
            owner = self._emb.embed(img, five_points(lm, img.shape[1], img.shape[0]))
            with self._lock:
                if self._owner_img is img:
                    self._owner = owner
        latest, self._latest = self._latest, None
        if owner is None or latest is None:
            return None
        frame, lm, bgr = latest
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[..., 2::-1]) if bgr else frame
        live = self._emb.embed(rgb, five_points(lm, w, h))
        s = float(np.dot(owner, live))
        self._mean = s if self._mean is None else self.EMA * s + (1 - self.EMA) * self._mean
        m = self._mean
        direction = False if m < self.LOW else True if m > self.HIGH else None
        d, n = self._run
        self._run = (direction, n + 1 if direction == d else 1)
        if direction is not None and self._run[1] >= self.NEED and direction != self.state:
            self._set(direction, m)
        else:
            self.score = m
        return s

    def _set(self, state: Optional[bool], score: float):
        changed = state != self.state
        self.state, self.score = state, score
        if changed:
            try:
                self.on_change(state, score)
            except Exception:
                log.exception("authenticity on_change failed")


__all__ = ["AuthGuard", "ArcFaceEmbedder", "five_points", "as_rgb_uint8", "photo_landmarks", "FIVE_IDX"]
