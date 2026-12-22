"""SemFace codec glue for the conference app (replaces fomm_codec.py).

SenderCodec   camera frame -> tracker -> SemanticCode -> motion packet bytes
ReceiverCodec motion packets + audio-driven mouth -> merged SemanticCode -> Renderer

The mouth merge, per rendered frame of one remote peer:

  * the webcam code is the newest one the peer's audio playhead has reached
    (MotionJitterBuffer, as in the original app);
  * if the relay sent audio-driven mouth for that peer ('M' packets, stamped on
    the translated audio's t_ms), its speech-articulation channels are sampled
    at the same playhead t_ms and replace the webcam's, via
    SemanticCode.with_mouth; emotion and upper-face channels stay from video;
  * when no mouth sample is newer than HOLD_MS (150 ms) the mouth cross-fades
    back to the webcam's over FADE_OUT_MS, and fades in over FADE_IN_MS when a
    new run of mouth data starts, so the switch never pops.

The real modules (semface.code.packet, semface.tracker.mediapipe_tracker,
semface.render.*) are the defaults; _fallbacks.py stands in only when an
import fails.
"""

from __future__ import annotations

import bisect
import importlib
import logging
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from semface.code.bundle import BUNDLE_MAGIC, RBUNDLE_MAGIC, split_message
from semface.code.calibration import NeutralCalibration
from semface.code.channels import MOUTH_ARTICULATION, MOUTH_ARTICULATION_IDX, MOUTH_EMOTION_IDX
from semface.code.lip_refine import LipRefiner
from semface.code.semantic_code import FLAG_KEYFRAME, FLAG_NO_FACE, SemanticCode

from . import _fallbacks
from .media import MotionJitterBuffer, VideoPlayout
from .protocol import diff_t_ms

log = logging.getLogger("codec")

_MASK = 0xFFFFFFFF

# Tracking a face (GAGAvatar_track) takes seconds, the first time and on a busy GPU minutes. It runs under this
# lock, not the render lock, so the faces on screen keep moving meanwhile. Only one tracking at a time: the renderer
# holds one tracker. (14 Dec 2026 call: tracking under the render lock froze the other side for ~6 min.)
TRACK_LOCK = threading.Lock()


def track_outside_render(renderer, rgb: np.ndarray) -> dict:
    """renderer.track(rgb)'s result, while rendering goes on (TRACK_LOCK only)."""
    with TRACK_LOCK:
        return renderer.track(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))[0]
_ART_IDX = np.array(MOUTH_ARTICULATION_IDX, dtype=np.int64)
N_ARTICULATION = len(MOUTH_ARTICULATION)          # 22
_REST = np.zeros(N_ARTICULATION, np.float32)   # the resting mouth (codes are relative to the sender's neutral face)

HOLD_MS = 150.0          # mouth data older than this starts fading back to the webcam
FADE_OUT_MS = 150.0      # ... over this long
FADE_IN_MS = 50.0        # a new run of mouth data fades in over this long
MOUTH_STEP_MS = 33.0     # re-render for mouth-only changes at most ~30 times a second

RENDERERS = ("stub", "gagavatar", "lam")
TRACKERS = ("mediapipe", "synthetic")


# ── packet functions: the real module, else the fallback ─────────────────────

def _load_packet_api():
    try:
        mod = importlib.import_module("semface.code.packet")
    except ImportError as exc:
        log.warning("semface.code.packet not importable (%s); using the fallback packet format", exc)
        mod = _fallbacks
    api = {}
    for name in ("encode", "decode", "decode_mouth", "PACKET_MAGIC"):
        value = getattr(mod, name, None)
        if value is None:
            log.warning("semface.code.packet has no %s; using the fallback", name)
            value = getattr(_fallbacks, name)
        api[name] = value
    return api


_API = _load_packet_api()
encode_packet: Callable[[SemanticCode, int], bytes] = _API["encode"]
decode_packet: Callable[[bytes], tuple] = _API["decode"]
decode_mouth: Callable[[bytes], tuple] = _API["decode_mouth"]
PACKET_MAGIC: bytes = _API["PACKET_MAGIC"]


# ── renderer and tracker factories ───────────────────────────────────────────

def make_renderer(name: str = "stub", device: Optional[str] = None, **kwargs) -> Any:
    """A Renderer by name, through semface.render.get_renderer. `device` goes
    to the neural renderers only. The stub falls back to
    _fallbacks.StubRenderer if semface.render cannot be imported."""
    if name not in RENDERERS:
        raise ValueError(f"unknown renderer {name!r}; choose from {RENDERERS}")
    if device and name != "stub":
        kwargs["device"] = device
    try:
        from semface.render import get_renderer
    except ImportError as exc:
        if name == "stub":
            log.warning("semface.render not importable (%s); using the fallback stub", exc)
            return _fallbacks.StubRenderer()
        raise RuntimeError(f"renderer {name!r} is not available: {exc}") from exc
    return get_renderer(name, **kwargs)


def make_tracker(name: str = "mediapipe", **kwargs) -> Any:
    if name == "synthetic":
        return _fallbacks.SyntheticTracker()
    if name != "mediapipe":
        raise ValueError(f"unknown tracker {name!r}; choose from {TRACKERS}")
    try:
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
    except ImportError as exc:
        log.warning("MediaPipe tracker not importable (%s); using the synthetic tracker "
                    "(the face will move on its own)", exc)
        return _fallbacks.SyntheticTracker()
    try:
        return MediaPipeTracker(**kwargs)
    except Exception as exc:
        raise RuntimeError(f"MediaPipe tracker failed to start: {exc} "
                           "(see setup/tracker.md, or run with --tracker synthetic)") from exc


def calibration_from_images(frames: list, tracker_name: str = "mediapipe") -> Optional[NeutralCalibration]:
    """Neutral calibration from the enrolment's neutral frame (frames[0], RGB),
    tracked by a separate still-image tracker so the live tracker's filters and
    timestamps are untouched. None if the tracker is not MediaPipe or finds no
    face (the sender then sends absolute values)."""
    if tracker_name != "mediapipe" or not frames:
        return None
    try:
        from semface.tracker.mediapipe_tracker import MediaPipeTracker
        tracker = MediaPipeTracker(mode="image", smoothing=False)
    except Exception as exc:
        log.warning("no neutral calibration (%s)", exc)
        return None
    try:
        code = tracker.track(np.ascontiguousarray(frames[0][..., :3], dtype=np.uint8), 0)
    finally:
        tracker.close()
    if code is None or code.no_face:
        log.warning("no face in the neutral reference frame; sending uncalibrated expression")
        return None
    return NeutralCalibration.from_frames(code.blend[None], [tracker.last_lips])


def _run_tracker(tracker, rgb: np.ndarray, t_ms: int) -> Optional[SemanticCode]:
    """tracker.track(rgb, t_ms) -> SemanticCode (RGB, as captured, not mirrored)."""
    return tracker.track(rgb, t_ms)


# ── sender ───────────────────────────────────────────────────────────────────

_MOUTH_IDX = [*MOUTH_ARTICULATION_IDX, *MOUTH_EMOTION_IDX]


class SenderCodec:
    """Camera frame -> motion packet. Holds the sequence number and decides
    the flags: a keyframe on the first packet, after the face comes back, and
    on request (R in the call); a no-face packet when the face is lost,
    repeated every `no_face_repeat_ms` so late joiners hear of it too, and
    nothing in between."""

    def __init__(self, tracker, *, encode: Optional[Callable] = None,
                 no_face_repeat_ms: int = 1000, calibration: Optional[NeutralCalibration] = None,
                 lip_refiner: Optional[LipRefiner] = None):
        self.tracker = tracker
        self._encode = encode or encode_packet
        self.no_face_repeat_ms = no_face_repeat_ms
        # Expression is sent relative to your neutral face (semface/code/calibration.py).
        self.calibration = calibration
        # The mouth values are corrected so that the drawn lips go where yours are (semface/code/lip_refine.py).
        self.lip_refiner = lip_refiner
        self.last_lips: Optional[np.ndarray] = None   # this frame's lip points, if the tracker gives them
        self._lip_rest = self._lip_rest_of = None
        # Expressiveness and eye contact (expression.ExpressionShaper), after calibration.
        self.shaper: Optional[Callable] = None
        self.seq = 0
        self.last_code: Optional[SemanticCode] = None
        self.last_raw: Optional[SemanticCode] = None   # last_code before calibration
        self.last_size = 0
        self._need_key = True
        self._face = True
        self._last_no_face_t: Optional[int] = None
        self.lock = threading.Lock()                 # the tracker isn't thread-safe

    def request_keyframe(self):
        self._need_key = True

    @property
    def face_present(self) -> bool:
        return self._face

    def encode_frame(self, frame: np.ndarray, t_ms: int, *, bgr: bool = True) -> Optional[bytes]:
        """`t_ms` is the capture instant on the shared monotonic clock (the
        same one the audio is stamped with); it overrides the tracker's own."""
        t_ms = int(t_ms) & _MASK
        rgb = np.ascontiguousarray(frame[..., 2::-1]) if bgr else frame
        with self.lock:
            code = _run_tracker(self.tracker, rgb, t_ms)
            self.last_lips = getattr(self.tracker, "last_lips", None)
        return self.encode_code(code, t_ms)

    def encode_code(self, code: Optional[SemanticCode], t_ms: int) -> Optional[bytes]:
        """The flag and sequence logic on its own (also used by the tests)."""
        t_ms = int(t_ms) & _MASK
        if code is None:
            code = SemanticCode.empty(t_ms)
        self.last_raw = code                        # before calibration (re-calibrating needs it)
        if self.calibration is not None and not code.no_face:
            code = self.calibration.apply_code(code)
            if self.lip_refiner is not None and self.last_lips is not None and self.calibration.lips is not None:
                code.blend = self._refine_lips(code.blend)
        if self.shaper is not None and not code.no_face:
            code = self.shaper(code, time.monotonic())
        code.t_ms = t_ms
        code.flags &= ~FLAG_KEYFRAME
        self.last_code = code
        if code.no_face:
            first = self._face
            self._face = False
            self._need_key = True                   # resync once the face is back
            if not first and self._last_no_face_t is not None and \
                    diff_t_ms(t_ms, self._last_no_face_t) < self.no_face_repeat_ms:
                return None
            self._last_no_face_t = t_ms
        else:
            self._face = True
            if self._need_key:
                code.flags |= FLAG_KEYFRAME
                self._need_key = False
        buf = self._encode(code, self.seq)
        self.seq = (self.seq + 1) & 0xFFFF
        self.last_size = len(buf)
        return buf


    LIP_REST_QUIET, LIP_REST_RATE = 0.1, 0.01

    def _refine_lips(self, blend: np.ndarray) -> np.ndarray:
        """The calibrated blendshapes with the mouth corrected by this frame's lip points. The resting lip points
        start as the calibration's and follow slowly (about 3 s) while the blendshapes say the mouth rests, so that a
        camera that sees you differently from your photo does not leave the mouth askew."""
        if self._lip_rest_of is not self.calibration:
            self._lip_rest, self._lip_rest_of = np.array(self.calibration.lips, np.float64), self.calibration
        off = self.last_lips - self._lip_rest
        if blend[_MOUTH_IDX].max() < self.LIP_REST_QUIET:
            self._lip_rest += self.LIP_REST_RATE * off
        return self.lip_refiner(blend, off)


# ── receiver ─────────────────────────────────────────────────────────────────

class MouthTrack:
    """Audio-driven mouth samples for one remote peer, on the translated
    audio's t_ms axis. `sample(t)` gives the articulation at t (linearly
    interpolated) and its blend weight against the webcam mouth."""

    REORDER_MS = 100.0                  # an older sample within this is a late packet; further back, a new clause

    def __init__(self, hold_ms: float = HOLD_MS, fade_out_ms: float = FADE_OUT_MS,
                 fade_in_ms: float = FADE_IN_MS, keep_ms: float = 60000.0):
        self.hold_ms, self.fade_out_ms, self.fade_in_ms = hold_ms, fade_out_ms, fade_in_ms
        self.keep_ms = keep_ms
        self._lock = threading.Lock()
        self.clear()

    def clear(self):
        with self._lock:
            self._origin: Optional[int] = None      # wrapped t_ms that maps to 0.0
            self._t: list[float] = []               # unwrapped ms, sorted
            self._v: list[np.ndarray] = []
            self._seg: list[float] = []             # start of each sample's run

    def _unwrap(self, t_ms: float) -> float:
        whole = int(t_ms)
        return float(diff_t_ms(whole & _MASK, self._origin)) + (float(t_ms) - whole)

    def __len__(self) -> int:
        return len(self._t)

    def push(self, t_ms: int, articulation: np.ndarray):
        art = np.asarray(articulation, np.float32).reshape(-1)
        if art.size != N_ARTICULATION:
            raise ValueError(f"mouth sample has {art.size} values, expected {N_ARTICULATION}")
        with self._lock:
            if self._origin is None:
                self._origin = int(t_ms) & _MASK
            u = self._unwrap(t_ms)
            i = bisect.bisect_right(self._t, u)
            if self._t and u < self._t[-1] - self.REORDER_MS:
                # A translation often lasts longer than its source, so a clause's last samples lie past the start of
                # the next clause on this axis. When the next clause starts, they are spent: left in, the two clauses'
                # mouths would be mixed, sample by sample, for the length of the overlap (up to 11 Dec they were).
                k = bisect.bisect_left(self._t, u)
                del self._t[k:], self._v[k:], self._seg[k:]
                i = len(self._t)
            if i > 0 and self._t[i - 1] == u:       # same instant again: replace
                self._v[i - 1] = art
                return
            self._t.insert(i, u)
            self._v.insert(i, art)
            if i == len(self._t) - 1:               # the usual case: appended
                prev_ok = i > 0 and u - self._t[i - 1] <= self.hold_ms
                self._seg.append(self._seg[i - 1] if prev_ok else u)
            else:
                self._recompute_segments()
            self._prune()

    def _recompute_segments(self):
        self._seg = []
        for k, t in enumerate(self._t):
            joined = k > 0 and t - self._t[k - 1] <= self.hold_ms
            self._seg.append(self._seg[k - 1] if joined else t)

    def _prune(self):
        cutoff = self._t[-1] - self.keep_ms
        n = bisect.bisect_left(self._t, cutoff)
        if n > 0:
            del self._t[:n], self._v[:n], self._seg[:n]

    def sample(self, t_ms: float) -> Optional[tuple[np.ndarray, float]]:
        """(articulation[22], weight in (0, 1]) at `t_ms`, or None when there is
        no audio-driven mouth to show then."""
        with self._lock:
            if not self._t:
                return None
            u = self._unwrap(t_ms)
            i = bisect.bisect_right(self._t, u) - 1
            if i < 0:
                return None                         # all mouth data is still in the future
            t_a, v_a = self._t[i], self._v[i]
            age = u - t_a
            if age <= self.hold_ms:
                w_out = 1.0
            elif self.fade_out_ms > 0:
                w_out = 1.0 - (age - self.hold_ms) / self.fade_out_ms
            else:
                w_out = 0.0
            if w_out <= 0.0:
                return None
            w_in = 1.0
            if self.fade_in_ms > 0:
                w_in = min(1.0, max(0.0, (u - self._seg[i]) / self.fade_in_ms))
            value = v_a
            if i + 1 < len(self._t):
                t_b = self._t[i + 1]
                if t_b - t_a <= self.hold_ms and t_b > t_a:
                    f = (u - t_a) / (t_b - t_a)
                    value = v_a + np.float32(f) * (self._v[i + 1] - v_a)
            return value.copy(), float(min(w_out, w_in))


def merge_mouth(code: SemanticCode, articulation: np.ndarray, weight: float) -> SemanticCode:
    """The webcam code with its speech-articulation channels blended towards
    `articulation` by `weight` (1 = fully audio-driven)."""
    if weight <= 0.0:
        return code
    webcam = code.blend[_ART_IDX]
    w = np.float32(min(1.0, weight))
    return code.with_mouth(w * np.asarray(articulation, np.float32) + (1 - w) * webcam)


def to_display_bgr(frame: np.ndarray, background: int = 40) -> np.ndarray:
    """Renderer output (RGB, maybe RGBA) -> BGR for the Qt tiles."""
    frame = np.asarray(frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame * (255.0 if frame.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if frame.ndim == 3 and frame.shape[2] == 4:
        a = frame[..., 3:4].astype(np.float32) / 255.0
        frame = (frame[..., :3] * a + background * (1 - a)).astype(np.uint8)
    return np.ascontiguousarray(frame[..., 2::-1])


class ReceiverCodec:
    """One remote peer's face: reference -> avatar, packets -> frames.

    Threads: on_packet / on_mouth from the network loop, set_reference from a
    worker, frame_for from the render loop. `render_lock` (shared between all
    peers) keeps build and render calls on the one model from overlapping.
    """

    def __init__(self, renderer, *, render_lock: Optional[threading.Lock] = None,
                 hold_ms: float = HOLD_MS, fade_out_ms: float = FADE_OUT_MS,
                 fade_in_ms: float = FADE_IN_MS, mouth_step_ms: float = MOUTH_STEP_MS,
                 jitter_len: int = 600):
        self.renderer = renderer
        self.render_lock = render_lock or threading.Lock()
        self.avatar = None
        self.reference_frames: list[np.ndarray] = []
        # Deep enough to hold the motion that arrives while a translated voice
        # is still on its way: the face waits for the voice it lip-syncs to.
        self.jitter = MotionJitterBuffer(maxlen=jitter_len)
        # The playhead used when the peer's audio gives none: plays bundled
        # codes out at their capture cadence (media.VideoPlayout).
        self.playout = VideoPlayout()
        self.messages = 0                            # motion messages (packets or bundles)
        self.mouth = MouthTrack(hold_ms, fade_out_ms, fade_in_ms)
        self.mouth_step_ms = mouth_step_ms
        self.code: Optional[SemanticCode] = None       # newest due webcam code
        self.last_code: Optional[SemanticCode] = None  # what was last rendered (merged)
        self.mouth_weight = 0.0
        self.last_frame_bgr: Optional[np.ndarray] = None
        self.reference_bgr: Optional[np.ndarray] = None
        self.last_seq = -1
        self.lost = 0
        self.received = 0
        self.mouth_received = 0
        # Smooth motion: draw between received codes (expression.interpolate),
        # re-rendering every `interp_ms` while the next code is already here.
        self.interpolate = False
        self.interp_ms = 1000.0 / 60
        # Natural motion (motion.NaturalMotion): draw a displayed face that
        # always moves like a real head instead of the received codes as they
        # are. None = off: the received codes, with no added delay.
        self.motion = None
        self.interp_alpha = 0.0
        self.background: Optional[np.ndarray] = None   # RGB the face is drawn over (renderer permitting)
        self._serial = 0
        self._last_key = None

    # network side

    @property
    def ready(self) -> bool:
        return self.avatar is not None

    def set_reference(self, frames: list[np.ndarray], tracked: Optional[dict] = None,
                      refiner: Optional[bytes] = None, mapping: Optional[bytes] = None) -> None:
        """Build the avatar from the peer's reference frames (RGB uint8).

        With `tracked` (the sender's own GAGAvatar_track result, see
        pack_tracked_avatar) a renderer that can use it builds straight from
        it, so this machine needs no face tracker (the RTX 4060 kit has none).
        With `refiner` (the sender's personal refiner, fast_refiner.to_bytes)
        a renderer that can (GAGAvatar) draws this face with it; a bad one is
        ignored and the shared refiner is used."""
        frames = [np.ascontiguousarray(np.asarray(f)[..., :3], dtype=np.uint8) for f in frames]
        if not frames and tracked is not None:
            frames = [tracked["image"]]
        if not frames:
            raise ValueError("no reference frames")
        if tracked is None and hasattr(self.renderer, "track") and hasattr(self.renderer, "build_from_tracked"):
            # The sender could not track its face: track it here, outside the render lock, so the current
            # avatar keeps following the live codes until the new one is ready.
            try:
                tracked = track_outside_render(self.renderer, frames[0])
            except Exception as exc:
                log.warning("tracking the new reference beside rendering failed (%s); trying again alone", exc)
        with self.render_lock:
            if tracked is not None and hasattr(self.renderer, "build_from_tracked"):
                avatar = self.renderer.build_from_tracked(tracked)
            else:
                avatar = self.renderer.build(frames)
            if refiner is not None and hasattr(self.renderer, "attach_student"):
                try:
                    self.renderer.attach_student(avatar, refiner)
                except ValueError as exc:
                    log.warning("ignoring the peer's personal refiner: %s", exc)
            if mapping is not None and hasattr(self.renderer, "attach_mapping"):
                try:
                    self.renderer.attach_mapping(avatar, mapping)
                except ValueError as exc:
                    log.warning("ignoring the peer's personal map: %s", exc)
            if self.background is not None and hasattr(self.renderer, "set_background"):
                self.renderer.set_background(avatar, self.background)
        self.avatar, self.reference_frames = avatar, frames
        self.reference_bgr = np.ascontiguousarray(frames[0][..., ::-1])
        self._last_key = None                       # draw the new face at once

    def set_background(self, rgb: Optional[np.ndarray]) -> bool:
        """Draw this face over `rgb` (None: as the renderer draws it). False if
        the renderer can't (it then keeps its own background)."""
        self.background = rgb
        if not hasattr(self.renderer, "set_background"):
            return False
        if self.avatar is not None:
            with self.render_lock:
                self.renderer.set_background(self.avatar, rgb)
            self._last_key = None                   # redraw with it
        return True

    def on_packet(self, buf: bytes) -> Optional[SemanticCode]:
        """One motion packet from the peer: decode it and queue it for its
        moment on the audio playhead."""
        try:
            seq, code = decode_packet(buf)
        except Exception as exc:
            log.debug("dropping motion packet: %s", exc)
            return None
        if self.last_seq >= 0:
            gap = (seq - self.last_seq) & 0xFFFF
            if 1 < gap < 1000:
                self.lost += gap - 1
        self.last_seq = seq
        self.received += 1
        self.jitter.put(code)
        return code

    def on_message(self, buf: bytes) -> list[SemanticCode]:
        """One motion-channel message: a single packet (senders without
        bundling, or --bundle 1) or a bundle of several. Returns the codes it
        carried, in order; a malformed message gives none."""
        try:
            packets = split_message(buf)
        except ValueError as exc:
            log.debug("dropping motion message: %s", exc)
            return []
        codes = [c for c in map(self.on_packet, packets) if c is not None]
        if codes:
            self.messages += 1
            self.playout.note(codes[0].t_ms, codes[-1].t_ms, count=len(codes))
        return codes

    @property
    def dropped(self) -> int:
        """Codes received but never drawn: superseded by a newer due code
        (a slow renderer), reordered behind a drawn one, or overflowed."""
        return self.jitter.dropped

    def on_mouth(self, buf: bytes) -> bool:
        """One audio-driven mouth packet ('M') from the relay."""
        try:
            _seq, t_ms, art = decode_mouth(buf)
            self.mouth.push(t_ms, art)
        except Exception as exc:
            log.debug("dropping mouth packet: %s", exc)
            return False
        self.mouth_received += 1
        return True

    def push_mouth(self, t_ms: int, articulation: np.ndarray) -> None:
        self.mouth.push(t_ms, articulation)

    # render side

    def code_for(self, t_ms: Optional[float], slack_ms: float = 10.0,
                 mouth_t_ms: Optional[float] = None, translated: bool = False) -> Optional[SemanticCode]:
        """The code to draw at playhead `t_ms` (None = no audio: newest code):
        the newest webcam code due by then, with the audio-driven mouth at
        `t_ms` merged in.

        Under a translated voice the face runs on its own, smoother clock
        (AVSync.face_playhead_t_ms): `mouth_t_ms` is then the voice's playhead,
        and between its clauses the mouth rests (`translated`), instead of
        silently speaking the other language."""
        due = self.jitter.take_due(t_ms, slack_ms)
        if due is not None:
            self.code = due
            self._serial += 1
        code = self.code
        self.mouth_weight = 0.0
        self.interp_alpha = 0.0
        if code is None or code.no_face or t_ms is None:
            return code
        if self.interpolate:
            nxt = self.jitter.peek_next()
            if nxt is not None and not nxt.no_face:
                span = diff_t_ms(nxt.t_ms, code.t_ms)
                if 0 < span <= 200:                 # a gap (lost codes, a pause) is not bridged
                    from .expression import interpolate
                    alpha = min(1.0, max(0.0, diff_t_ms(int(t_ms) & 0xFFFFFFFF, code.t_ms) / span))
                    if alpha > 0.0:
                        self.interp_alpha = alpha
                        code = interpolate(code, nxt, alpha)
        sample = self.mouth.sample(t_ms if mouth_t_ms is None else mouth_t_ms)
        if translated:
            code = code.with_mouth(_REST)
        if sample is None:
            return code
        art, weight = sample
        self.mouth_weight = weight
        return merge_mouth(code, art, weight)

    def frame_for(self, t_ms: Optional[float], slack_ms: float = 10.0,
                  only_if_changed: bool = False, *, now: Optional[float] = None,
                  cam_off: bool = False, voice: float = 0.0, mouth_t_ms: Optional[float] = None,
                  translated: bool = False) -> Optional[np.ndarray]:
        """Render the face for playhead `t_ms`. Returns the renderer's RGB frame,
        or None when there is nothing to draw (no avatar or code yet, no face,
        or - with only_if_changed - nothing new since the last frame).

        With Natural motion on, `now` (perf_counter s), `cam_off` and `voice`
        (their loudness, 0..1) drive the displayed face; it is drawn whenever
        it moves visibly, including while held."""
        if self.avatar is None:
            return None
        if self.motion is not None:
            return self._frame_natural(t_ms, slack_ms, only_if_changed, now, cam_off, voice, mouth_t_ms, translated)
        code = self.code_for(t_ms, slack_ms, mouth_t_ms, translated)
        if code is None or code.no_face:
            return None
        # A new webcam code always re-renders; audio-driven mouth (and its
        # fades) re-renders at most once per mouth step.
        step = None
        if self.mouth_weight > 0.0 and t_ms is not None:
            step = int((t_ms if mouth_t_ms is None else mouth_t_ms) // self.mouth_step_ms)
        if self.interp_alpha > 0.0 and t_ms is not None:
            step = (step, int(t_ms // self.interp_ms))
        key = (self._serial, step, id(self.avatar))
        if only_if_changed and key == self._last_key:
            return None
        avatar = self.avatar
        with self.render_lock:
            frame = self.renderer.render(avatar, code)
        self._last_key = key
        self.last_code = code
        self.last_frame_bgr = to_display_bgr(frame)
        return frame

    def _frame_natural(self, t_ms, slack_ms, only_if_changed, now, cam_off, voice, mouth_t_ms=None, translated=False):
        from .motion import changed
        nm = self.motion
        # The display runs ~lag_ms behind what it follows, so follow the code
        # due that much later: lips stay in sync with the voice.
        ahead = None if t_ms is None else t_ms + nm.lag_ms
        serial = self._serial
        target = self.code_for(ahead, slack_ms, None if mouth_t_ms is None else mouth_t_ms + nm.lag_ms, translated)
        fresh = self._serial != serial
        shown = nm.update(target, time.perf_counter() if now is None else now, fresh=fresh,
                          raw=self.code, cam_off=cam_off, voice=voice)
        if shown is None:
            return None
        key = ("natural", id(self.avatar))
        if only_if_changed and key == self._last_key and not changed(shown, self.last_code):
            return None
        avatar = self.avatar
        with self.render_lock:
            frame = self.renderer.render(avatar, shown)
        self._last_key = key
        self.last_code = shown
        self.last_frame_bgr = to_display_bgr(frame)
        return frame

    def render_code(self, code: SemanticCode) -> Optional[np.ndarray]:
        """Draw an explicit code (idle motion while the peer's camera is off)."""
        avatar = self.avatar
        if avatar is None:
            return None
        with self.render_lock:
            frame = self.renderer.render(avatar, code)
        self._last_key = None                       # the next real code redraws
        self.last_code = code
        self.last_frame_bgr = to_display_bgr(frame)
        return frame

    @property
    def face_lost(self) -> bool:
        return self.code is not None and self.code.no_face


# ── reference images ─────────────────────────────────────────────────────────

def load_reference_rgb(path: str) -> np.ndarray:
    """An image file as RGB uint8 (copes with non-ASCII paths on Windows)."""
    try:
        import cv2
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path).convert("RGB"))


# Reference image formats the sender can use, with their default quality.
# AVIF q80 matches JPEG q90's SSIM at ~54 % of the bytes on 512² faces, with
# the same ArcFace identity (tools/ref_codecs.py). Receivers decode anything
# PIL opens, but clients older than 7 Dec 2026 read only JPEG (OpenCV cannot
# decode AVIF), so JPEG stays the default.
REFERENCE_FORMATS = {"jpeg": 90, "avif": 80}


def encode_reference_image(rgb: np.ndarray, max_dim: int = 640, quality: Optional[int] = None,
                           fmt: str = "jpeg") -> bytes:
    """Compress one reference frame for the one-time transfer, as JPEG
    (OpenCV) or AVIF (Pillow). `quality` None: the format's default."""
    if fmt not in REFERENCE_FORMATS:
        raise ValueError(f"reference format must be one of {sorted(REFERENCE_FORMATS)}")
    q = REFERENCE_FORMATS[fmt] if quality is None else int(quality)
    if fmt == "jpeg":
        return encode_reference_jpeg(rgb, max_dim=max_dim, quality=q)
    import io

    from PIL import Image
    img = Image.fromarray(np.asarray(rgb, np.uint8))
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    img.save(out, "AVIF", quality=q, speed=6)
    return out.getvalue()


def encode_reference_jpeg(rgb: np.ndarray, max_dim: int = 640, quality: int = 90) -> bytes:
    """JPEG-compress one reference frame for the one-time transfer."""
    try:
        import cv2
    except ImportError:
        import io

        from PIL import Image
        img = Image.fromarray(np.asarray(rgb, np.uint8))
        img.thumbnail((max_dim, max_dim))
        out = io.BytesIO()
        img.save(out, "JPEG", quality=quality)
        return out.getvalue()
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("failed to JPEG-encode a reference frame")
    return buf.tobytes()


def decode_reference_jpeg(data: bytes) -> np.ndarray:
    """A reference image -> RGB: JPEG through OpenCV, anything else (AVIF,
    WebP, PNG, ...) that PIL opens. Raises ValueError if neither can."""
    bgr = None
    try:
        import cv2
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except ImportError:
        pass
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    import io

    from PIL import Image
    try:
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    except Exception as exc:
        raise ValueError(f"corrupt or unsupported reference image ({exc})") from exc


decode_reference_image = decode_reference_jpeg


# ── tracked avatar (sender-side tracking) ────────────────────────────────────
#
# GAGAvatar builds an avatar from a tracked reference: the 512x512 face crop,
# 300 FLAME shape values and a 3x4 camera transform. Tracking needs
# GAGAvatar_track (~1 GB of models and the real pytorch3d), which a receiver
# may not have, so the sender tracks its own reference once and sends the
# result as one more item of its reference set:
#
#     b"SFAV" | version u8 (1) | .npz with image_jpeg (uint8 bytes),
#                                shapecode float32[300], transform_matrix float32[3x4]
#
# About 40-60 KB, once. Loaded with allow_pickle=False, so a peer cannot ship
# code in it. Receivers without build_from_tracked (stub, LAM) ignore it.

TRACKED_MAGIC = b"SFAV"
TRACKED_VERSION = 1


def normalize_tracked(tracked: dict) -> dict:
    """Any GAGAvatar_track result (image 3xHxW in 0..1, or HxWx3 uint8) ->
    {image: HxWx3 uint8, shapecode: float32[300], transform_matrix: float32[3,4]},
    and zoom: float when the avatar is framed wide (render/wardrobe.py)."""
    image = np.asarray(tracked["image"])
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[2] != 3:
        image = image.transpose(1, 2, 0)
    if image.dtype != np.uint8:
        image = np.clip(image * (255.0 if image.max() <= 1.5 else 1.0), 0, 255).round().astype(np.uint8)
    wide = {"zoom": float(tracked["zoom"])} if "zoom" in tracked else {}
    return {**wide, "image": np.ascontiguousarray(image[..., :3]),
            "shapecode": np.asarray(tracked["shapecode"], np.float32).reshape(300),
            "transform_matrix": np.asarray(tracked["transform_matrix"], np.float32).reshape(3, 4)}


def load_tracked_avatar(path: str) -> dict:
    """A pre-tracked identity from disk: a GAGAvatar_track .pt (as in the
    4060 kit's refs/) or an .npz with the same keys."""
    if path.lower().endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        import torch
        # The kit's files hold numpy arrays, which weights_only=True refuses;
        # this is your own file, chosen on your command line.
        data = torch.load(path, map_location="cpu", weights_only=False)
    return normalize_tracked(data)


def pack_tracked_avatar(tracked: dict, quality: int = 95) -> bytes:
    import io
    t = normalize_tracked(tracked)
    jpeg = encode_reference_jpeg(t["image"], max_dim=max(t["image"].shape[:2]), quality=quality)
    buf = io.BytesIO()
    np.savez(buf, image_jpeg=np.frombuffer(jpeg, np.uint8), shapecode=t["shapecode"],
             transform_matrix=t["transform_matrix"], **({"zoom": t["zoom"]} if "zoom" in t else {}))
    return TRACKED_MAGIC + bytes([TRACKED_VERSION]) + buf.getvalue()


def is_tracked_item(data: bytes) -> bool:
    return bytes(data[:4]) == TRACKED_MAGIC


def unpack_tracked_avatar(data: bytes) -> dict:
    """Raises ValueError on anything malformed."""
    import io
    import zipfile
    if not is_tracked_item(data) or len(data) < 6 or data[4] != TRACKED_VERSION:
        raise ValueError("not a tracked-avatar item (or another version)")
    try:
        with np.load(io.BytesIO(bytes(data[5:])), allow_pickle=False) as z:
            image = decode_reference_jpeg(z["image_jpeg"].tobytes())
            wide = {"zoom": z["zoom"]} if "zoom" in z.files else {}
            return normalize_tracked({**wide, "image": image, "shapecode": z["shapecode"],
                                      "transform_matrix": z["transform_matrix"]})
    except (KeyError, OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"corrupt tracked-avatar item: {exc}") from exc


def split_reference_set(items: list[bytes]) -> tuple[list[bytes], Optional[dict]]:
    """A received reference set -> (JPEG frames, tracked avatar or None)."""
    jpegs, tracked, _ = split_reference_items(items)
    return jpegs, tracked


# A personal refiner (a student fine-tuned on the sender's own face,
# train/refiner/personalize.py) can ride in the reference set too, as
# semface.render.fast_refiner.to_bytes(): b"SFRF" | version | .npz (fp16).
# About 3 MB, once. Receivers that cannot use it ignore it.

def is_refiner_item(data: bytes) -> bool:
    return bytes(data[:4]) == b"SFRF"


def split_reference_items(items: list[bytes]) -> tuple[list[bytes], Optional[dict], Optional[bytes]]:
    """A received reference set -> (JPEG frames, tracked avatar or None,
    personal refiner bytes or None; checked when it is loaded)."""
    jpegs, tracked, refiner = [], None, None
    for item in items:
        if is_tracked_item(item):
            try:
                tracked = unpack_tracked_avatar(item)
            except ValueError as exc:
                log.warning("ignoring the tracked avatar: %s", exc)
        elif is_refiner_item(item):
            refiner = bytes(item)
        elif _is_map_item(item):
            continue                                # see map_item_of
        else:
            jpegs.append(item)
    return jpegs, tracked, refiner


def _is_map_item(data: bytes) -> bool:
    from semface.code.map_wire import is_map_item
    return is_map_item(bytes(data[:8]))


def map_item_of(items: list[bytes]) -> Optional[bytes]:
    """The sender's personal ARKit->FLAME map in a received reference set
    (semface.code.map_wire, b"SFMP"; fitted on a video of them,
    train/personal/real_face.py), or None. About 25 KB, once."""
    for item in items:
        if _is_map_item(item):
            return bytes(item)
    return None


__all__ = [
    "TRACK_LOCK", "track_outside_render", "normalize_tracked", "load_tracked_avatar", "pack_tracked_avatar", "unpack_tracked_avatar",
    "is_tracked_item", "split_reference_set", "split_reference_items", "is_refiner_item", "map_item_of", "TRACKED_MAGIC",
    "SenderCodec", "ReceiverCodec", "MouthTrack", "merge_mouth", "to_display_bgr",
    "make_renderer", "make_tracker", "encode_packet", "decode_packet", "decode_mouth",
    "PACKET_MAGIC", "BUNDLE_MAGIC", "RBUNDLE_MAGIC", "RENDERERS", "TRACKERS", "FLAG_NO_FACE", "FLAG_KEYFRAME",
    "load_reference_rgb", "encode_reference_jpeg", "decode_reference_jpeg",
    "encode_reference_image", "decode_reference_image", "REFERENCE_FORMATS",
    "calibration_from_images",
]
