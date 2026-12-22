# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
Conference participant.

    python -m semface.app.client --room demo --name Alice --renderer stub
    python -m semface.app.client --room demo --name Bob --video clip.mp4 --reference-from-video

Threading: aiortc owns an asyncio loop on a background thread; Qt (PySide6)
owns the main thread. Tracking and rendering never touch the loop: capture
(tracker + packet encode), rendering and audio coding each run on their own
thread and hand finished buffers across with `call_soon_threadsafe` or a
one-deep mailbox.

A/V sync: audio is the master clock, because the speaker drains at a rate we
do not control. Motion and audio both carry the sender's capture timestamp,
and each remote's SemanticCodes wait in a per-peer queue until the instant
they were captured comes up on that peer's audio playhead (AVSync,
MotionJitterBuffer). When the relay translates a peer for us it also sends
audio-driven mouth ('M' packets) on the translated audio's t_ms; ReceiverCodec
samples that at the same playhead and merges it into the webcam code, so the
lips follow the translated voice while eyes, brows and head come from video.

Your reference frames can be changed during the call (I): the new set is sent
to everyone in the room over the same reliable channel as the first.
"""

from __future__ import annotations

import argparse
import itertools
import asyncio
import logging
import os
import queue
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from aiortc import RTCIceServer

from semface.code.bundle import Bundler, datachannel_wire_bytes, recode_r, to_legacy
from semface.code.lip_refine import LipRefiner
from semface.code.static_coder import LEGACY_TABLES
from semface.code.static_coder import known_tables as known_motion_tables
from semface.code.static_coder import load_tables as load_motion_tables

from . import callview as cv
from . import protocol as P
from . import theme, ui
from .audio_relay import DEFAULT_SERVER, AudioRelay, lang_name
from .voice_p2p import VOICE_P2P_VERSION, P2PVoice, VoiceReceiver, is_quiet
from semface.code.calibration import NeutralCalibration

from . import backgrounds
from .recording import SELF as REC_SELF
from .recording import CallRecorder, default_recording_path
from .dsp import VoiceProcessor
from .motion import NaturalMotion, NetworkSimulator
from .expression import GAIN_RANGE, ExpressionShaper, IdleMotion
from .authenticity import AuthGuard
from .codec import (RENDERERS, TRACK_LOCK, TRACKERS, ReceiverCodec, SenderCodec, calibration_from_images,
                    decode_reference_jpeg, encode_reference_image, load_reference_rgb,
                    load_tracked_avatar, make_renderer, make_tracker, normalize_tracked,
                    map_item_of, pack_tracked_avatar, split_reference_items)
from .denoise import DEFAULT_DENOISER, DENOISER_LABELS, DENOISERS
from .media import (AVSync, CameraReader, ClockSync, FramePacer, LatestSlot, MicReader, RateMeter,
                    SpeakerMixer, VideoFileReader, capture_clock_ms, clock_ms_at, grab_video_frames,
                    WavMic, WavSpeaker, list_devices, probe_input_rate, render_aim)
from .opus_codec import SAMPLE_RATE
from .peer import (DEFAULT_STUN, RELAY_AFTER_S, NeuralPeer, build_ice_servers,
                   restrict_host_candidates)
from .signaling import DEFAULT_PORT, SignalingClient

log = logging.getLogger("client")

WINDOW_TITLE = "SemFace"
DEFAULT_SIGNALING = f"ws://127.0.0.1:{DEFAULT_PORT}/ws"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES_DIR = next((d for d in (os.path.join(_ROOT, "assets", "examples"),
                                 os.path.join(_ROOT, "tests", "fixtures", "faces"))
                     if os.path.isdir(d)), None)

# How far ahead of the audio playhead a code may be and still be rendered now
# instead of waiting another tick. Kept small because it lands entirely on the
# leading side, and video that runs ahead of a voice is far more noticeable
# than video that trails it (ITU-R BT.1359: roughly +45 ms against -125 ms).
AV_SYNC_SLACK_MS = 10

# Translated speech comes back in bursts faster than it plays, so its ring buffer
# has to hold a whole utterance rather than the default 1.5 s.
VOICE_BUFFER_S = 30.0
# An original (untranslated) voice is played at most about this far behind what has arrived: a backlog left
# by a network burst is shed (media.shed_backlog), and the face, which waits for the voice, stays live too.
LIVE_VOICE_KEEP_S = 0.15
VOICE_FRAME_MS = 20          # one Opus frame of the peer-to-peer voice (voice_p2p.py)
VOICE_TICK_S = 0.01          # while a voice frame is waited for, look again this often
VOICE_GROW_MS = 10.0         # the queue is this far below the allowance: add silence in the next pause
VOICE_SHED_EXTRA_MS = 60.0   # one 2-frame message and a frame above the allowance are normal, not a backlog
VOICE_MESSAGE_MS = 40.0      # one voice message (2 frames): what the queue swings by between arrivals
MIC_CHUNK_MS = 20            # one Opus frame

CAPTION_HOLD_S = 5.0         # a caption stays this long after its voice ends
CAPTION_KEEP = 3             # utterances kept; the tile shows the newest lines

# A peer who sends no motion for this long (stalled link) is shown as their
# reference frame rather than frozen on the last rendered one.
NO_MOTION_TIMEOUT_S = 1.0
_MASK = 0xFFFFFFFF

# Ping each peer this often on the ctrl channel to learn their clock offset,
# which turns a drawn code's capture stamp into motion-to-photon latency.
CLOCK_PING_S = 2.0
LATENCY_KEEP = 100           # recent latency samples per face, for the HUD median

# Codes per motion message (semface/code/bundle.py). Measured between two
# clients on one laptop at 25 codes/s (outputs/app_smoke/wire_n*): on the wire,
# both directions together, N = 1 55.7 kbps, 2 33.2, 3 24.7, 5 19.3, against
# 14.7 kbps of raw packets. Each step adds 40 ms of latency at 25 fps; 3 keeps
# it at 80 ms, and with audio on the face waits for the voice anyway.
DEFAULT_BUNDLE = 3
# Bundle format: 'R' (static arithmetic coding, about half the payload of 'Q'
# on held-out codes; tools/fit_motion_tables.py) for peers that announce it
# in their hello, 'Q' for older peers (the sender re-codes for them).
DEFAULT_BUNDLE_FORMAT = "R"

# With --avatar (someone else's face as the reference) your neutral expression
# is the median of your first this-many camera frames with a face (~1 s).
CAMERA_CALIB_FRAMES = 25
NEUTRAL_COUNTDOWN_S = 3.0    # "Reset neutral face" (N): time to relax before it measures

# Reactions (E, or 1-6): a tiny ctrl message; the emoji floats up the sender's tile.
REACTIONS = (("👍", "Thumbs up"), ("👏", "Applause"), ("😂", "Laugh"), ("❤️", "Love"),
             ("😮", "Wow"), ("🎉", "Celebrate"))
REACTION_SET = {e for e, _ in REACTIONS}
SPEAKER_HOLD_S = 1.5         # the active speaker keeps the spotlight at least this long
HISTORY_LEN = 60             # stats panel sparklines: one sample a second
# The header's comparison: Zoom's published bandwidth for 1:1 720p HD video
# (support.zoom.com, system requirements: 1.2 Mbps up/down).
HD_VIDEO_KBPS = 1200.0
IDLE_FPS = 15.0              # camera-off presence: idle motion renders at most this often
SMOOTH_AUTO_MS = 14.0        # "Smooth motion: auto" draws between codes when a render takes less
ROOM_POLL_S = 3.0            # green room: how often to ask the server who is in the room
MUTED_TALK_S = 1.2           # speaking this long while muted shows a reminder


class LevelMeter:
    """A 0..1 activity level: rises at once, falls back with time constant
    `release_s` when it is not fed (voice levels, mouth motion)."""

    def __init__(self, release_s: float = 0.35):
        self.release_s = release_s
        self._v, self._t = 0.0, 0.0

    def value(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        return self._v * float(np.exp(-max(0.0, now - self._t) / self.release_s))

    def feed(self, x: float, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        cur = self.value(now)
        self._v = float(x) if x > cur else 0.7 * cur + 0.3 * float(x)
        self._t = now


def voice_level(pcm: np.ndarray) -> float:
    """Float PCM -> 0..1 loudness: -50 dBFS RMS and below is 0, -25 dBFS is 1."""
    x = np.asarray(pcm, np.float32)
    if x.size == 0:
        return 0.0
    if np.issubdtype(np.asarray(pcm).dtype, np.integer):
        x = x / 32768.0
    rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
    return float(np.clip((20 * np.log10(rms) + 50) / 25, 0.0, 1.0))


_JAW = None


def mouth_motion(prev: Optional[np.ndarray], blend: np.ndarray) -> float:
    """0..1 "talking" from two consecutive codes, for faces without audio:
    how much the jaw and lips moved between them."""
    global _JAW
    if _JAW is None:
        from semface.code.channels import ARKIT_INDEX
        _JAW = [ARKIT_INDEX[k] for k in ("jawOpen", "mouthFunnel", "mouthPucker", "mouthClose",
                                          "mouthLowerDownLeft", "mouthLowerDownRight")]
    if prev is None:
        return 0.0
    d = float(np.abs(np.asarray(blend)[_JAW] - np.asarray(prev)[_JAW]).sum())
    return float(np.clip((d - 0.02) * 6.0, 0.0, 1.0))


class CaptionTrack:
    """The translated text of one participant's recent speech. Written by the
    event loop, read by the GUI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._parts: dict = {}              # utterance number -> text, oldest first
        self._until = 0.0

    def update(self, utterance: int, text: str):
        """New or longer text for an utterance."""
        with self._lock:
            now = time.monotonic()
            if now > self._until:
                self._parts.clear()         # the old caption had already gone
            self._parts[utterance] = text.strip()
            while len(self._parts) > CAPTION_KEEP:
                del self._parts[next(iter(self._parts))]
            self._until = now + CAPTION_HOLD_S

    def keep_alive(self):
        """The translated voice is still playing: don't let the text expire."""
        with self._lock:
            now = time.monotonic()
            if now <= self._until:
                self._until = now + CAPTION_HOLD_S

    def text(self) -> str:
        with self._lock:
            if time.monotonic() > self._until:
                return ""
            return " ".join(self._parts.values())


@dataclass
class RemoteState:
    """Everything we keep about one other participant."""
    peer_id: str
    name: str
    codec: ReceiverCodec
    status: str = "connecting…"
    av_sync: AVSync = field(default_factory=AVSync)
    voice_translated: bool = False       # the voice you hear from them is translated
    captions: CaptionTrack = field(default_factory=CaptionTrack)
    sync_drift_ms: float = 0.0
    render_ms: float = 0.0
    renders: RateMeter = field(default_factory=RateMeter)
    mouth_rx: RateMeter = field(default_factory=RateMeter)
    last_motion_at: float = 0.0          # perf_counter of the newest motion packet
    ref_serial: int = 0                  # bumps on every reference set received
    build_lock: threading.Lock = field(default_factory=threading.Lock)
    clock: ClockSync = field(default_factory=ClockSync)
    # Capture (their clock) to drawn (ours), ms, for the newest renders.
    latency_ms: "deque[int]" = field(default_factory=lambda: deque(maxlen=LATENCY_KEEP))
    # Their hello said they decode 'R' bundles with tables we also hold:
    # motion_tag is the tag we code for them (our default when they have it).
    # Until then (and for clients without 'R') they get 'Q'.
    motion_r: bool = False
    motion_tag: Optional[int] = None
    # What they told us about themselves ('state' ctrl messages).
    muted: bool = False
    cam_off: bool = False
    hand: bool = False
    recording: bool = False
    ref_images: Optional[list] = None     # their latest reference set, for a recording started later
    reactions: "deque" = field(default_factory=lambda: deque(maxlen=8))   # (emoji, monotonic)
    voice: LevelMeter = field(default_factory=LevelMeter)
    mouth: LevelMeter = field(default_factory=LevelMeter)
    prev_blend: Optional[np.ndarray] = None
    bg: str = "none"                     # the studio background they chose (backgrounds.py)
    auth_ok: Optional[bool] = None       # their authenticity check: False = someone else drives the face
    auth_on: Optional[bool] = None       # their check is running (None = an older client that cannot say)
    idle: Optional[IdleMotion] = None    # camera-off presence, while it plays
    idle_at: float = 0.0                 # perf_counter of the last idle render
    voice_now: LevelMeter = field(default_factory=lambda: LevelMeter(release_s=0.08))  # syllable-fast
    netsim: Optional[NetworkSimulator] = None   # "Simulate a bad network" on their incoming motion
    # Peer-to-peer voice (voice_p2p.py): their hello says they take ours; theirs as it arrives.
    voice_p2p: bool = False
    voice_rx: Optional[VoiceReceiver] = None
    voice_tick: bool = False                # a check of voice_rx is scheduled
    # Capture there to audible here, ms, for their peer-to-peer voice (the call's stats).
    voice_latency_ms: "deque[int]" = field(default_factory=lambda: deque(maxlen=20000))

    def speaking(self) -> float:
        """Voice activity when we hear them, else lip motion (no audio)."""
        if self.muted:
            return 0.0
        if time.monotonic() - self.voice._t < 2.0:
            return self.voice.value()
        return self.mouth.value()

    def latency_median(self) -> Optional[float]:
        samples = list(self.latency_ms)
        return float(np.median(samples)) if samples else None


class ConferenceApp:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.peers: dict[str, NeuralPeer] = {}
        self.remotes: dict[str, RemoteState] = {}
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.signaling: Optional[SignalingClient] = None
        self._relay_task: Optional[asyncio.Task] = None
        self._notices: "queue.Queue[str]" = queue.Queue()

        self._tx_video = RateMeter()                 # codes: one event per packet
        self._tx_msgs = RateMeter()                  # motion messages (bundles) per stream
        self._tx_audio = RateMeter()
        self._track_ms = 0.0
        self.frames_tracked = 0                      # camera frames tracked, and of those with a face: only those
        self.frames_with_face = 0                    # become codes (the call log shows the share per 10 s)
        self.track_times = deque(maxlen=300)         # ms per tracked frame, the last ~10 s (call log: p50 and p95)
        fmt = "Q" if args.no_bundle_delta else getattr(args, "bundle_format", DEFAULT_BUNDLE_FORMAT)
        self.bundler = Bundler(args.bundle, delta=not args.no_bundle_delta,
                               max_span_ms=args.bundle_max_ms, fmt=fmt)
        try:
            self._motion_tag = load_motion_tables().tag     # the 'R' tables we code with
            self._motion_known = known_motion_tables()      # tag -> every 'R' table set we decode
            # The one tag a pre-10-Dec client compares with its own (its only tables, motion_r1): announcing
            # it lets that client send us 'R' too. Newer clients read motion_tables_known instead.
            legacy = load_motion_tables(str(LEGACY_TABLES)).tag if LEGACY_TABLES.is_file() else None
            self._motion_hello_tag = legacy if legacy in self._motion_known else self._motion_tag
        except Exception as exc:                            # missing or broken table file
            log.warning("no 'R' motion tables (%s); sending 'Q'", exc)
            self._motion_tag = None
            self._motion_known = {}
            self._motion_hello_tag = None
            self.bundler.fmt = "Q"
        # Headless runs (headless.py) watch frames through these; the GUI does not.
        self.frame_hook: Optional[Callable] = None   # (who, frame_bgr, code, latency_ms, render_ms)
        self.capture_hook: Optional[Callable] = None  # (frame_bgr, t_ms, payload)
        self._ref_lock = threading.Lock()            # guards your own reference set
        self._ref_set_id = 1                         # set id of the reference being sent
        self._ref_changing = False

        # In-call state (the dock) and what the window shows.
        prefs = ui.load_prefs()
        self.mic_muted = False
        self.cam_paused = False
        self.hand_raised = False
        self.recording = False
        self.recorder: Optional[CallRecorder] = None   # set while this side records the call
        self.captions_on = True
        self.show_stats = False
        self.layout = prefs.get("layout", "grid") if prefs.get("layout") in cv.LAYOUTS else "grid"
        self.pinned: Optional[str] = None
        self._speaker: Optional[str] = None          # peer id in the spotlight, and since when
        self._speaker_since = 0.0
        self._my_reactions: deque = deque(maxlen=8)
        self._my_voice = LevelMeter()
        self._my_mouth = LevelMeter()
        self._my_prev_blend: Optional[np.ndarray] = None
        self._neutral_at: Optional[float] = None     # reset neutral face: measuring starts then
        self._joined_at: Optional[float] = None
        self._history: dict = {}                     # stats panel series, one sample a second
        self._history_t = 0.0
        self._source_lock = threading.Lock()
        self._pending_prefs: dict = {}
        # Chat and the transcript (the side panel).
        self.chat: list = []                         # dicts: who, name, text, translated, lang, t, mine
        self.transcript: dict = {}                   # (peer id, utterance) -> [t, name, text]
        self.panel = ""                              # "" | "chat" | "transcript"
        self._panel_version = 0
        self._chat_unread = 0
        self._seq = itertools.count()               # orders entries made in the same clock tick
        # The green room: the window opens before joining (your face, devices,
        # who is already in the room); the network starts on "Join now".
        self.joined = False
        self._net_thread: Optional[threading.Thread] = None
        self._room_people: Optional[list] = None    # names in the room; None = not known yet
        self._room_error = ""
        # Settings (the gear): saved between calls.
        self._mic_level = LevelMeter(release_s=0.25)  # raw input, muted or not (settings meter)
        self._muted_talk_since: Optional[float] = None
        self._muted_hint_t = 0.0
        self.sounds_on = bool(prefs.get("sounds", True))
        self.smooth_mode = prefs.get("smooth", "auto") if prefs.get("smooth") in ("auto", "on", "off") else "auto"
        self.idle_presence = bool(prefs.get("idle_presence", True))
        self.background = (prefs.get("background", "none") if prefs.get("background") in backgrounds.BACKGROUNDS
                           else "none")
        # Echo cancellation and noise suppression on the mic (dsp.py): the
        # command line wins, else the saved setting, else on.
        aec, ns = getattr(args, "aec", None), getattr(args, "noise_suppression", None)
        self.aec_on = bool(prefs.get("aec", True)) if aec is None else bool(aec)
        self.ns_on = bool(prefs.get("noise_suppression", True)) if ns is None else bool(ns)
        # Which suppressor (denoise.py): RNNoise by default since 14 Dec 2026 (rain and street noise got through
        # the classic, stationary one). The command line wins, else the saved setting; "off" = no suppression.
        kind = getattr(args, "denoise", None)
        if kind == "off":
            self.ns_on, kind = False, None
        saved = prefs.get("denoise")
        self.denoise_kind = kind or (saved if saved in DENOISERS and saved != "off" else DEFAULT_DENOISER)
        agc = getattr(args, "agc", None)                # automatic microphone volume
        self.agc_on = bool(prefs.get("agc", True)) if agc is None else bool(agc)
        self.dsp: Optional[VoiceProcessor] = None
        # Natural motion (motion.py): faces always move like real heads. The
        # command line wins, else the saved setting, else on.
        nm = getattr(args, "natural_motion", None)
        self.natural_motion = bool(prefs.get("natural_motion", True)) if nm is None else bool(nm)
        self.netsim_on = bool(getattr(args, "netsim", False))      # a demo: never saved
        self.shaper = ExpressionShaper(gain=float(prefs.get("expressiveness", 100)) / 100.0,
                                       eye_contact=bool(prefs.get("eye_contact", True)))

        self.ice_servers = _ice_servers(args)
        restrict_host_candidates(args.ice_ip)
        print(f"  ICE: {_describe_ice(self.ice_servers)}"
              + (f"; local addresses {', '.join(args.ice_ip)}" if args.ice_ip else ""))

        # One renderer (one model on the GPU) for every face; build and render
        # calls on it never overlap.
        print(f"Loading renderer '{args.renderer}' …")
        # fp16 halves the refiner's time on GeForce cards (GAGAvatar: 110 -> 99 ms
        # on the RTX 2050) with no visible change; only GAGAvatar takes it.
        extra = {"fp16": args.fp16} if args.renderer == "gagavatar" else {}
        if args.renderer == "gagavatar" and getattr(args, "refiner_ckpt", None):
            # the distilled fast refiner (train/refiner): ~25 ms/frame vs ~99 on the RTX 2050
            extra["refiner_ckpt"] = args.refiner_ckpt
        self.renderer = make_renderer(args.renderer, device=args.device, **extra)
        self.render_lock = threading.Lock()

        # Your reference frames: a pre-tracked identity, files, or frames from
        # the --video clip.
        self.tracked_avatar: Optional[dict] = None
        # Your personal refiner (train/refiner/personalize.py): a student
        # fine-tuned on your face, sent once with your reference set so peers
        # (and your preview) draw you with it.
        self.my_refiner: Optional[bytes] = None
        if getattr(args, "my_refiner", None):
            from semface.render.fast_refiner import load_student, to_bytes
            self.my_refiner = to_bytes(load_student(args.my_refiner))
            print(f"  personal refiner: {os.path.basename(args.my_refiner)} "
                  f"({len(self.my_refiner) / 1e6:.1f} MB, sent once with your reference)")
        # Your personal ARKit->FLAME map (train/personal/real_face.py, fitted on a video of you): sent once
        # (~25 KB) so peers move your avatar the way your face moves. --my-map, or map.npz beside --avatar.
        self.my_map: Optional[bytes] = self._load_my_map(args)
        self.outfit = "own"                       # the top your avatar wears (render/wardrobe.py)
        self._undressed: Optional[dict] = None    # your tracked face in its own clothes, while dressed
        if args.avatar:
            self.tracked_avatar = load_tracked_avatar(args.avatar)
            self.reference_rgb = [self.tracked_avatar["image"]]
            label = f"pre-tracked avatar {os.path.basename(args.avatar)}"
        elif args.reference_from_video:
            self.reference_rgb = grab_video_frames(args.video, count=args.reference_count)
            label = f"{len(self.reference_rgb)} frames of {args.video}"
        else:
            self.reference_rgb = [load_reference_rgb(p) for p in args.reference]
            label = ", ".join(os.path.basename(p) for p in args.reference)
        if self.tracked_avatar is None and self._should_track():
            self.tracked_avatar = self._track_own_reference()
        self.reference_jpegs = self._encode_references(self.reference_rgb)
        print(f"  reference: {label}  "
              f"({sum(map(len, self.reference_jpegs)) / 1024:.0f} KiB on the wire, once"
              f"{'; tracked here, so receivers need no tracker' if self.tracked_avatar else ''})")

        # The video source: a file played in a loop, the webcam, or none.
        # --camera -1 without --video runs without one: useful for a second,
        # listen-only client on a machine with only one camera. Peers still get
        # this client's audio and reference; only its own motion never appears.
        self.source = None
        if args.video:
            self.source = VideoFileReader(args.video, max_side=max(args.width, args.height))
            print(f"  video: {args.video} (looped, {self.source.fps:.0f} fps)")
        elif args.camera >= 0:
            self.source = CameraReader(args.camera, args.width, args.height, fps=args.camera_fps,
                                       backend=args.camera_backend)
            print(f"  camera: {self.source.name}, {args.width}x{args.height}, asked for {args.camera_fps:g} fps")
        self._calib_frames: Optional[list] = None    # raw blends while calibrating on camera
        if self.source is not None:
            print(f"  tracker: {args.tracker}")
            self.sender: Optional[SenderCodec] = SenderCodec(make_tracker(args.tracker))
            # Authenticity (authenticity.py): is the person at the camera the avatar's owner? Off the capture
            # path entirely (a worker thread, about once a second), so it adds no delay.
            self.auth: Optional[AuthGuard] = (AuthGuard(self._on_auth_change)
                                              if getattr(args, "authenticity", True) else None)
            if self.auth is not None:
                self.auth.set_owner(self.reference_rgb[0])
                self.auth.start()
            self.sender.shaper = self.shaper
            if args.lip_correction:
                self.sender.lip_refiner = LipRefiner.default()
            if self.tracked_avatar is not None and args.avatar:
                # The reference is someone else's face: your own neutral can
                # only come from your camera.
                if args.calibrate and args.tracker == "mediapipe":
                    self._calib_frames = []
                    print(f"  neutral calibration: from your first {CAMERA_CALIB_FRAMES} camera "
                          "frames (look at the screen with a relaxed face)")
            else:
                self._calibrate(self.reference_rgb)
        else:
            self.sender = None

        # Your own avatar, rendered from your own codes exactly as the other
        # side renders it, so you see what they see. Switchable in the call.
        self.self_codec: Optional[ReceiverCodec] = None
        self.self_preview = False
        self._self_building = False
        self._self_renders = RateMeter()
        self._self_render_ms = 0.0
        if args.preview_self and self.source is not None:
            print("  building self-preview avatar …")
            self._build_self_codec()
        self.self_slot = LatestSlot()                # ("ok" | "noface" | "paused", camera frame BGR)
        self._self_idle: Optional[IdleMotion] = None
        # Your tile: your avatar as the others see it, or just your camera.
        self.self_view = "avatar" if self.self_preview else "camera"

        # Audio: Opus through the relay server (audio_relay.py). Built now so a
        # missing Opus library fails at start; connects once signaling has
        # given us our id.
        self.relay: Optional[AudioRelay] = None
        self.speaker: Optional[SpeakerMixer] = None
        self.mic: Optional[MicReader] = None
        if not args.no_audio and getattr(args, "voice_path", "relay") == "p2p":
            # No translation: the voice goes straight to the others, with the face codes (voice_p2p.py).
            print(f"  audio: Opus {args.opus_kbps:g} kbps, peer to peer with the face "
                  "(no server, original voices)")
            self.relay = P2PVoice(args.name, send=self._send_voice_p2p, speaks=args.speaks,
                                  bitrate_kbps=args.opus_kbps, on_notice=self._notices.put)
        elif not args.no_audio:
            enrol = (f" ({args.opus_enrol_kbps:g} kbps until the relay has learnt your voice)"
                     if args.opus_enrol_kbps > args.opus_kbps else "")
            print(f"  audio: Opus {args.opus_kbps:g} kbps{enrol} via {args.relay}")
            print(f"  language: you speak {lang_name(args.speaks)}, you hear "
                  f"{lang_name(args.hear) if args.hear else 'original voices'}")
            self.relay = AudioRelay(
                args.relay, args.room, args.name, speaks=args.speaks,
                hear=args.hear or None, token=args.translate_token,
                bitrate_kbps=args.opus_kbps, enrol_kbps=args.opus_enrol_kbps or None,
                transport=args.voice_transport,
                ice_servers=self.ice_servers, on_voice=self._on_voice,
                on_mouth=self._on_mouth, on_tx=self._tx_audio.add,
                on_rx=self._on_voice_rx, on_caption=self._on_caption,
                on_notice=self._notices.put)
        if not args.no_audio:
            self.speaker = (WavSpeaker(args.speaker_wav, SAMPLE_RATE) if args.speaker_wav
                            else SpeakerMixer(SAMPLE_RATE, device=args.output_device))

    def _calibrate(self, frames: list) -> None:
        """Send expression relative to the neutral reference frame (frames[0])."""
        if self.sender is None or not getattr(self.args, "calibrate", True):
            return
        calib = calibration_from_images(frames, self.args.tracker)
        self.sender.calibration = calib
        print(f"  neutral calibration: {'from the first reference frame' if calib else 'off (no face found)'}")

    @staticmethod
    def _load_my_map(args, avatar_path: Optional[str] = None) -> Optional[bytes]:
        """map_wire bytes of your personal map: --my-map, else map.npz beside the avatar; None if neither."""
        path = getattr(args, "my_map", None)
        if path in (None, "auto"):
            avatar = avatar_path or getattr(args, "avatar", None)
            path = os.path.join(os.path.dirname(avatar), "map.npz") if avatar else None
            if not (path and os.path.exists(path)):
                return None
        elif path == "none":
            return None
        try:
            from semface.code.arkit_to_flame import ArkitToFlame
            from semface.code.map_wire import to_bytes as map_bytes
            data = map_bytes(ArkitToFlame.load(path))
        except Exception as exc:
            log.warning("could not load your personal map %s: %s", path, exc)
            return None
        print(f"  personal map: {path} ({len(data) / 1e3:.0f} KB, sent once with your reference)")
        return data

    def _encode_references(self, frames: list) -> list:
        """The reference set as sent: JPEG frames, plus the tracked avatar
        when there is one (codec.pack_tracked_avatar), your personal refiner
        and your personal map."""
        extra = ((self.tracked_avatar is not None) + (self.my_refiner is not None)
                 + (self.my_map is not None))
        jpegs = [encode_reference_image(f, max_dim=self.args.reference_max_dim,
                                        quality=self.args.reference_quality,
                                        fmt=getattr(self.args, "reference_format", "jpeg"))
                 for f in frames[:P.MAX_REFERENCE_FRAMES - max(extra, 1)]]
        if self.tracked_avatar is not None:
            jpegs.append(pack_tracked_avatar(self.tracked_avatar))
        if self.my_refiner is not None:
            jpegs.append(self.my_refiner)
        if self.my_map is not None:
            jpegs.append(self.my_map)
        return jpegs

    def _should_track(self) -> bool:
        """Track our own reference here? Only a renderer that can (GAGAvatar)."""
        want = self.args.send_tracked
        can = hasattr(self.renderer, "track") and hasattr(self.renderer, "build_from_tracked")
        if want and not can:
            print(f"  --send-tracked needs --renderer gagavatar (this one is {self.args.renderer})")
        return bool(can if want is None else (want and can))

    def _track_own_reference(self, frame: Optional[np.ndarray] = None) -> Optional[dict]:
        """Run GAGAvatar_track on the neutral frame once (cached by image hash),
        so receivers can build the avatar without a tracker of their own."""
        print("  tracking your reference for the receivers (first time ~40 s, then cached) …")
        frame = self.reference_rgb[0] if frame is None else frame
        rgb = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
        try:
            with self.render_lock:
                self.renderer.load()                # quick once loaded
            try:                                    # beside rendering: the faces on screen keep moving
                with TRACK_LOCK:
                    tracked, seconds, cached = self.renderer.track(rgb)
            except Exception as exc:                # e.g. out of GPU memory next to the renderer
                log.warning("tracking beside rendering failed (%s); tracking alone", exc)
                with self.render_lock, TRACK_LOCK:
                    tracked, seconds, cached = self.renderer.track(rgb)
        except Exception as exc:
            log.warning("could not track the reference here (%s); sending images only", exc)
            return None
        print(f"  tracked in {seconds:.1f} s{' (cached)' if cached else ''}")
        return normalize_tracked(tracked)

    def _maybe_calibrate_on_camera(self) -> None:
        """Collect raw expression from the first face frames; once there are
        enough, make their median the neutral (capture thread)."""
        code = self.sender.last_raw
        if code is None or code.no_face:
            return
        self._calib_frames.append((code.blend.copy(), self.sender.last_lips))
        if len(self._calib_frames) >= CAMERA_CALIB_FRAMES:
            blends, lips = zip(*self._calib_frames)
            self.sender.calibration = NeutralCalibration.from_frames(np.stack(blends), lips)
            self._calib_frames = None
            self.sender.request_keyframe()
            self._notices.put("Neutral face set from your camera")
            print("  neutral calibration: done (from the camera)")

    def reset_neutral(self):
        """N: measure your relaxed face again from the camera, after a short
        countdown shown on your tile (any thread)."""
        if self.sender is None or self.source is None or self.cam_paused:
            self._notices.put("Needs your camera on")
            return
        if self._calib_frames is not None or self._neutral_at is not None:
            return
        self._neutral_at = time.monotonic() + NEUTRAL_COUNTDOWN_S

    def _neutral_overlay(self) -> tuple[str, str]:
        """(message, big text) for your tile while the neutral face is reset."""
        if self._neutral_at is not None:
            left = self._neutral_at - time.monotonic()
            return "Relax your face and look at the screen", str(max(1, int(np.ceil(left))))
        if self._calib_frames is not None:
            return "Hold still: measuring your neutral face", ""
        return "", ""

    def _new_codec(self) -> ReceiverCodec:
        codec = ReceiverCodec(self.renderer, render_lock=self.render_lock)
        if self.natural_motion:
            codec.motion = NaturalMotion()
        return codec

    # ── threads ──────────────────────────────────────────────────────────────

    def start_workers(self):
        for target in (self._capture_loop, self._render_loop):
            threading.Thread(target=target, daemon=True).start()
        if self.relay is not None:
            self.speaker.on_played = self._on_played
            self.speaker.start()
            if self.args.mic_wav:
                self.mic = WavMic(self._on_mic_chunk, MIC_CHUNK_MS, self.args.mic_wav, self.args.mic_wav_after)
                rate = self.mic.sample_rate
            else:
                rate = probe_input_rate(self.args.input_device)
                self.mic = MicReader(
                    self._on_mic_chunk,
                    chunk_samples=int(rate * MIC_CHUNK_MS / 1000),
                    device=self.args.input_device, sample_rate=rate)
            self.relay.mic_rate = rate
            self.dsp = self._new_dsp(rate)
            self.mic.start()
            print(f"  mic: {self.mic.name} @ {self.mic.sample_rate} Hz, "
                  f"{MIC_CHUNK_MS} ms chunks, echo cancellation {'on' if self.aec_on else 'off'}, "
                  f"noise suppression {self.dsp.denoise if self.ns_on else 'off'} "
                  f"({self.dsp.latency_ms:.0f} ms), "
                  f"automatic volume {'on' if self.agc_on else 'off'}")

    def _new_dsp(self, rate: int) -> VoiceProcessor:
        """The mic's echo canceller, noise suppressor and automatic gain (dsp.VoiceProcessor)."""
        dsp = VoiceProcessor(rate, SAMPLE_RATE, aec=self.aec_on, ns=self.ns_on, agc=self.agc_on,
                             denoise=self.denoise_kind)
        if dsp.denoise_notice:
            print(f"  {dsp.denoise_notice}")
            self._notices.put(dsp.denoise_notice)
        return dsp

    def _on_played(self, block: np.ndarray):
        """Speaker thread: what was just played, for the echo canceller."""
        dsp = self.dsp
        if dsp is not None:
            dsp.far(block)

    def _capture_loop(self):
        """Camera / video -> tracker -> SemanticCode packet -> every peer."""
        if self.source is None or self.sender is None:
            return
        pacer = FramePacer(self.args.fps)           # every new frame, at most --fps a second
        while self.running:
            if self.cam_paused:
                # Camera off: nothing is tracked or sent. Peers see your avatar idle.
                late = self.bundler.flush()
                if late:
                    self._send_message(late)
                self.self_slot.put(("paused", None))
                time.sleep(0.05)
                continue
            source = self.source
            if source is None:                      # being reopened after a pause
                time.sleep(0.05)
                continue
            if self._neutral_at is not None and time.monotonic() >= self._neutral_at:
                self._neutral_at = None
                self._calib_frames = []             # measured from the next frames
            stamped = getattr(source, "read_stamped", None)
            frame_id = getattr(source, "frame_id", None)
            now = time.perf_counter()
            wait = pacer.wait_s(frame_id, now)
            if wait > 0:
                time.sleep(wait)
                continue
            if stamped is not None:
                frame, t_frame, frame_id = stamped()  # frame and id read together
            else:
                frame, t_frame = source.read(), None
            if frame is None:
                continue
            pacer.taken(frame_id, now)

            # Stamped at the grab, not after tracking: the timestamp has to mark
            # when the expression happened, or the far side lines its render up
            # against our tracking time and the face trails the voice. The
            # source's own arrival time when it has one (no polling delay).
            cap_t_ms = clock_ms_at(t_frame) if t_frame else capture_clock_ms()

            t0 = time.perf_counter()
            try:
                payload = self.sender.encode_frame(frame, cap_t_ms, bgr=True)
                auth = getattr(self, "auth", None)
                if auth is not None:
                    auth.offer(frame, getattr(self.sender.tracker, "last_landmarks", None))
            except Exception:
                # One bad frame must not kill the capture thread (and with it
                # our video for the rest of the call).
                log.exception("tracking failed on one frame")
                payload = None
            self._track_ms = (time.perf_counter() - t0) * 1000
            self.track_times.append(self._track_ms)
            if self._calib_frames is not None:
                self._maybe_calibrate_on_camera()
            code = self.sender.last_code
            self.frames_tracked += 1
            if code is not None and not code.no_face:
                self.frames_with_face += 1
                self._my_mouth.feed(mouth_motion(self._my_prev_blend, code.blend))
                self._my_prev_blend = code.blend
            self.self_slot.put(("ok" if self.sender.face_present else "noface", frame))
            if self.capture_hook is not None:
                self.capture_hook(frame, cap_t_ms, payload)
            if payload is None:
                # Nothing new this tick: a half-filled bundle must not wait
                # for a face that may be gone for a while.
                late = self.bundler.poll(capture_clock_ms())
                if late is not None:
                    self._send_message(late)
                continue
            # Counted once, not once per peer: this is the per-stream rate of
            # our packets (header + payload), comparable to a codec's bitrate.
            self._tx_video.add(len(payload))
            for message in self.bundler.add(payload):
                self._send_message(message)
            if self.self_preview and self.self_codec is not None:
                self.self_codec.on_packet(payload)  # rendered on the render thread

    def _send_message(self, message: bytes):
        self._tx_msgs.add(len(message))
        self._broadcast_motion(message)

    def _broadcast_motion(self, payload: bytes):
        rec = self.recorder
        if rec is not None:
            rec.motion(REC_SELF, payload)           # as made, not the per-peer re-coded copy
        if self.loop is None:
            return
        legacy = None
        recoded: dict[int, bytes] = {}
        for pid, peer in list(self.peers.items()):
            message = payload
            r = self.remotes.get(pid)
            if payload[:1] == b"R":
                if r is None or not r.motion_r:
                    if legacy is None:                # peer without 'R': re-code as 'Q', once
                        legacy = to_legacy(payload)
                    message = legacy
                elif r.motion_tag != payload[1]:      # peer with other tables: re-code, once per tag
                    if r.motion_tag not in recoded:
                        recoded[r.motion_tag] = recode_r(payload, self._motion_known[r.motion_tag])
                    message = recoded[r.motion_tag]
            self.loop.call_soon_threadsafe(_swallow, peer.send_motion, message)

    def _pick_motion_tag(self, hello: dict) -> Optional[int]:
        """The 'R' tables to code this peer's motion with, or None for 'Q'. Clients since 10 Dec list every tag
        they decode in motion_tables_known (preferred first); older ones name their only tag in motion_tables."""
        if self._motion_tag is None or "R" not in (hello.get("motion_formats") or []):
            return None
        theirs = hello.get("motion_tables_known")
        if isinstance(theirs, list):
            for tag in (self._motion_tag, *theirs):   # ours if they hold it, else their first that we hold
                if tag in theirs and tag in self._motion_known:
                    return tag
            return None
        tag = hello.get("motion_tables")
        return tag if tag in self._motion_known else None

    def _on_mic_chunk(self, pcm: np.ndarray):
        # The callback fires once the whole block has been captured, so "now"
        # is the *end* of the window. The wire timestamp marks the first sample
        # instead, which is the one the far side hears first.
        dsp = self.dsp
        dsp_ms = 0.0
        if dsp is not None:
            # Before everything else, muted too (it keeps tracking the room),
            # so neither the meter nor the "you're muted" hint hears the echo.
            pcm = dsp.process(pcm)
            dsp_ms = dsp.latency_ms                 # the output lags the mic by this
        level = voice_level(pcm)
        self._mic_level.feed(level)
        if self.mic_muted:
            # nothing leaves this machine; but say so if you seem to be talking
            now = time.monotonic()
            if level > 0.45:
                if self._muted_talk_since is None:
                    self._muted_talk_since = now
                elif now - self._muted_talk_since > MUTED_TALK_S and now - self._muted_hint_t > 20.0:
                    self._muted_hint_t = now
                    self._notices.put("You're muted. Press M to talk")
            else:
                self._muted_talk_since = None
            return
        if not self.joined:
            return
        self._my_voice.feed(level)
        span_ms = pcm.size / self.mic.sample_rate * 1000
        t_ms = int(capture_clock_ms() - span_ms - dsp_ms) & _MASK
        self.relay.send_mic(pcm, t_ms)              # encodes + hands off; never blocks
        rec = self.recorder
        if rec is not None:
            rec.audio(REC_SELF, pcm, self.mic.sample_rate, t_ms=t_ms)

    def _on_voice(self, peer_id: str, t_ms: int, pcm: np.ndarray, translated: bool,
                  keep_up_s: Optional[float] = None):
        """A decoded voice packet from the server (event-loop thread).

        `t_ms` is the sender's capture clock: the packet's own for an original
        voice, the source speech's (plus the offset into the translation) for a
        translated one. Anchoring it to the moment it becomes audible tells
        the renderer which code, and which mouth sample, belongs to the sound
        now coming out of the speaker."""
        if self.speaker is None:
            return
        remote = self.remotes.get(peer_id)
        if remote is not None:
            if translated != remote.voice_translated:
                remote.voice_translated = translated
                self.speaker.drop(peer_id)          # cut the other version's backlog
                if not translated:
                    remote.codec.mouth.clear()      # back to the webcam mouth
            # Measured before the push, so it counts only what has to play out
            # first; the device's own buffering sits behind that again.
            delay_ms = self.speaker.backlog_ms(peer_id) + self.speaker.output_latency_ms
            remote.av_sync.note_audio_push(t_ms, delay_ms)
            level = voice_level(pcm)
            remote.voice.feed(level)
            remote.voice_now.feed(level)
            rec = self.recorder
            if rec is not None:
                rec.audio(peer_id, pcm, SAMPLE_RATE, t_ms=t_ms)
        self.speaker.push(peer_id, pcm, cap_s=VOICE_BUFFER_S if translated else None,
                          keep_up_s=None if translated else (keep_up_s or LIVE_VOICE_KEEP_S))

    def _on_mouth(self, peer_id: str, packet: bytes):
        """Audio-driven mouth for a peer's translated voice (event-loop thread)."""
        remote = self.remotes.get(peer_id)
        if remote is not None and remote.codec.on_mouth(packet):
            remote.mouth_rx.add(len(packet))
            rec = self.recorder
            if rec is not None:
                rec.mouth(peer_id, packet)

    def _on_voice_rx(self, peer_id: str, nbytes: int):
        peer = self.peers.get(peer_id)
        if peer is not None:
            peer.stats_rx.add_audio(nbytes)

    # ── peer-to-peer voice (voice_p2p.py) ───────────────────────────────────

    def _send_voice_p2p(self, data: bytes):
        """Event-loop thread: one 'O' voice message to everyone whose app takes it."""
        for pid, peer in list(self.peers.items()):
            r = self.remotes.get(pid)
            if r is None or not r.voice_p2p:
                continue
            try:
                if peer.send_voice(data):
                    self._tx_audio.add(len(data))
            except Exception as exc:
                log.debug("voice send failed: %s", exc)

    def _on_voice_p2p(self, pid: str, data: bytes):
        """Event-loop thread: a voice message straight from a peer (counted by peer.py)."""
        r = self.remotes.get(pid)
        if r is None or self.speaker is None:
            return
        if r.voice_rx is None:
            r.voice_rx = VoiceReceiver()
        self._play_voice(pid, r, r.voice_rx.feed(data, capture_clock_ms(), self._voice_starving(pid)))

    def _voice_starving(self, pid: str) -> bool:
        """Less than one frame left to play: conceal a missing frame now rather than fall silent."""
        return self.speaker.backlog_ms(pid) < VOICE_FRAME_MS

    def _play_voice(self, pid: str, r: RemoteState, items: list):
        rx = r.voice_rx
        # Shed only what no jitter explains: the allowance plus one message and a frame, cut at twice that.
        keep = (rx.target_ms + VOICE_SHED_EXTRA_MS) / 1000.0
        for t_ms, pcm in items:
            backlog = self.speaker.backlog_ms(pid)
            short = rx.target_ms - backlog
            if -short > VOICE_MESSAGE_MS + VOICE_GROW_MS and is_quiet(pcm):
                continue                            # behind after a late burst: a pause frame is left out
            if backlog <= 0.0 or (short > VOICE_GROW_MS and is_quiet(pcm)):
                # A talk spurt (or the voice after a stall) starts from an empty queue, or the allowance has
                # grown: deepen the queue to it, in a pause where the added silence is not heard. Then the next
                # message can be a little late without a gap, and the face codes are here when they are due.
                self.speaker.push(pid, np.zeros(int(SAMPLE_RATE * max(short, 0.0) / 1000), np.float32))
            age = r.clock.age_ms(t_ms)
            if age is not None:
                r.voice_latency_ms.append(int(age + self.speaker.backlog_ms(pid) + self.speaker.output_latency_ms))
            self._on_voice(pid, t_ms, pcm, False, keep_up_s=keep)
        if rx.pending and not r.voice_tick and self.loop is not None:
            r.voice_tick = True                     # a frame is waited for: look again shortly
            self.loop.call_later(VOICE_TICK_S, self._voice_tick, pid)

    def _voice_tick(self, pid: str):
        r = self.remotes.get(pid)
        if r is None or r.voice_rx is None or self.speaker is None:
            return
        r.voice_tick = False
        self._play_voice(pid, r, r.voice_rx.drain(capture_clock_ms(), self._voice_starving(pid)))

    def _on_caption(self, peer_id: str, utterance: int, text: str):
        remote = self.remotes.get(peer_id)
        if remote is not None:
            remote.captions.update(utterance, text)
            entry = self.transcript.get((peer_id, utterance))
            if entry is None:
                self.transcript[(peer_id, utterance)] = [time.time(), remote.name, text, next(self._seq)]
            else:
                entry[2] = text                     # the utterance so far, growing
            self._panel_version += 1

    def _render_loop(self):
        """Round-robins the renderer across every peer with something new.

        Each peer renders at most one frame per turn and anything missed while
        the GPU was busy elsewhere is discarded, so a slow GPU costs frames
        rather than building a backlog. What is drawn comes from the peer's
        audio playhead, aimed at where it will be once this render finishes:
        the newest webcam code due by then plus the translated-speech mouth at
        that instant (ReceiverCodec.frame_for).
        """
        min_period = 1.0 / self.args.max_render_fps if self.args.max_render_fps else 0.0
        last_render: dict[str, float] = {}
        while self.running:
            work = False
            for remote in list(self.remotes.values()):
                codec = remote.codec
                if not codec.ready:
                    continue
                now = time.perf_counter()
                if now - last_render.get(remote.peer_id, 0.0) < min_period:
                    continue
                sim = remote.netsim
                if sim is not None:
                    released = sim.poll()
                    if released and self.loop is not None:
                        self.loop.call_soon_threadsafe(self._deliver_motion, remote.peer_id, released)
                if remote.cam_off and self.idle_presence and codec.motion is None:
                    if self._render_idle(remote, now):
                        work = True
                    continue
                remote.idle = None
                codec.interpolate = self._smooth_for(remote)
                # Audio is the master clock when there is any; otherwise the
                # codes play out at their capture cadence (bundles included).
                audio = face = remote.av_sync.playhead_t_ms()
                translated = remote.voice_translated and audio is not None
                if translated:
                    # The lips follow the translated voice; the rest of the face follows it smoothly.
                    face = remote.av_sync.face_playhead_t_ms(codec.code.t_ms if codec.code is not None else None)
                else:
                    remote.av_sync.face_follows_audio()
                video = codec.playout.playhead_t_ms() if audio is None else None
                aim, slack = render_aim(face, video, remote.render_ms,
                                        codec.playout.frame_ms, AV_SYNC_SLACK_MS)
                try:
                    frame = codec.frame_for(aim, slack, only_if_changed=True, now=now,
                                            cam_off=remote.cam_off, voice=remote.voice_now.value(),
                                            mouth_t_ms=audio + remote.render_ms if translated else None,
                                            translated=translated)
                except Exception as exc:
                    log.warning("[%s] render failed: %s", remote.name, exc)
                    continue
                if frame is None:
                    continue
                work = True
                last_render[remote.peer_id] = now
                remote.render_ms = (time.perf_counter() - now) * 1000
                remote.renders.add(0)
                code = codec.last_code
                if code is not None and not code.no_face:
                    remote.mouth.feed(mouth_motion(remote.prev_blend, code.blend))
                    remote.prev_blend = code.blend
                following = codec.motion is None or codec.motion.mode in ("live", "glide")
                latency = remote.clock.age_ms(code.t_ms) if code is not None and following else None
                if latency is not None:
                    remote.latency_ms.append(latency)
                if self.frame_hook is not None:
                    self.frame_hook(remote.name, codec.last_frame_bgr, code, latency,
                                    remote.render_ms)
                # Read again now the frame is on screen: this is the error a
                # viewer sees, not the one we aimed for.
                shown = face if translated else remote.av_sync.playhead_t_ms()
                if shown is not None and code is not None and following:
                    remote.sync_drift_ms = P.diff_t_ms(code.t_ms, int(shown))
            # Your own avatar takes a turn only after everyone else's: on a GPU
            # that manages ~10 renders/s it would otherwise halve the rate of
            # the faces you are actually talking to.
            if self._render_self(last_render, min_period, others_waiting=work):
                work = True
            if not work:
                time.sleep(0.003)

    def _smooth_for(self, remote: RemoteState) -> bool:
        """Draw in-between frames for this face? "auto": only while its renders
        are fast enough to spare the GPU time (e.g. the 4060's wide refiner)."""
        if self.smooth_mode != "auto":
            return self.smooth_mode == "on"
        return 0.0 < remote.render_ms < SMOOTH_AUTO_MS and len(self.remotes) <= 2

    def _render_idle(self, remote: RemoteState, now: float) -> bool:
        """Camera off: breathe, blink and sway a little instead of freezing."""
        if now - remote.idle_at < 1.0 / IDLE_FPS:
            return False
        if remote.idle is None:
            remote.idle = IdleMotion(seed=sum(map(ord, remote.peer_id)))
        try:
            remote.codec.render_code(remote.idle.code(now))
        except Exception as exc:
            log.debug("[%s] idle render failed: %s", remote.name, exc)
            return False
        remote.idle_at = now
        remote.renders.add(0)
        return True

    def _render_self(self, last_render: dict, min_period: float,
                     others_waiting: bool = False) -> bool:
        """One turn for your own avatar. Not paced to audio: there is none to
        wait for locally, so it simply shows the newest code you sent.

        While other faces are being drawn it is held to --self-preview-fps, so
        the preview (a check of what others see) never costs much of the GPU
        that the people you are talking to need."""
        codec = self.self_codec
        if not self.self_preview or codec is None or not codec.ready:
            return False
        now = time.perf_counter()
        period = min_period
        if others_waiting and self.args.self_preview_fps > 0:
            # ...and to a third of the GPU's time: on a loaded GPU a 4 fps cap
            # alone still let the preview take every other render (measured
            # 1.9 self vs 1.7 remote fps at 280 ms per render).
            period = max(period, 1.0 / self.args.self_preview_fps,
                         3 * self._self_render_ms / 1000)
        if now - last_render.get("", 0.0) < period:
            return False
        if self.cam_paused and self.idle_presence and codec.motion is None:
            # what the others see while your camera is off
            if now - last_render.get("", 0.0) < 1.0 / IDLE_FPS:
                return False
            if self._self_idle is None:
                self._self_idle = IdleMotion(seed=7)
            try:
                codec.render_code(self._self_idle.code(now))
            except Exception as exc:
                log.debug("self idle render failed: %s", exc)
                return False
            last_render[""] = now
            return True
        self._self_idle = None
        try:
            frame = codec.frame_for(None, only_if_changed=True, now=now, cam_off=self.cam_paused,
                                    voice=0.0 if self.mic_muted else self._my_voice.value())
        except Exception as exc:
            log.debug("self render failed: %s", exc)
            return False
        if frame is None:
            return False
        last_render[""] = now
        self._self_render_ms = (time.perf_counter() - now) * 1000
        self._self_renders.add(0)
        if self.frame_hook is not None and codec.last_code is not None:
            latency = P.diff_t_ms(capture_clock_ms(), codec.last_code.t_ms)
            self.frame_hook("self", codec.last_frame_bgr, codec.last_code, latency,
                            self._self_render_ms)
        return True

    def _build_self_codec(self) -> bool:
        """Build your own avatar (the renderer's one-time cost per face)."""
        try:
            with self._ref_lock:
                codec = self._new_codec()
                codec.background = backgrounds.make(self.background)     # yours, as the others draw it
                codec.set_reference(self.reference_rgb, tracked=self.tracked_avatar,
                                    refiner=self.my_refiner, mapping=self.my_map)
                self.self_codec = codec
        except Exception as exc:
            self._notices.put(f"Can't preview your avatar: {exc}")
            log.warning("self preview unavailable: %s", exc)
            return False
        finally:
            self._self_building = False
        self.self_preview = True
        return True

    def set_self_preview(self, enabled: bool):
        """Turn rendering of your own avatar on or off mid-call."""
        if not enabled:
            self.self_preview = False
            self._notices.put("Self preview off: your camera is shown instead")
        elif self.self_codec is not None:
            self.self_preview = True
            self._notices.put("Self preview on")
        elif not self._self_building and self.source is not None:
            self._self_building = True
            self._notices.put("Preparing your avatar preview…")

            def build():
                if self._build_self_codec():
                    self._notices.put("Self preview on")
            threading.Thread(target=build, daemon=True).start()

    # ── changing your reference frames ───────────────────────────────────────

    def change_reference(self, paths: list):
        """Switch to another reference set mid-call. Returns at once; the work
        runs on its own thread and reports back through a toast."""
        if self._ref_changing:
            self._notices.put("Still preparing the previous reference…")
            return
        self._ref_changing = True
        self._notices.put("Preparing your new reference…")
        threading.Thread(target=self._change_reference, args=(list(paths),), daemon=True).start()

    def _change_reference(self, paths: list):
        try:
            with self._ref_lock:
                frames = [load_reference_rgb(p) for p in paths]
                # A new face: the old tracked avatar no longer applies.
                self.tracked_avatar = (self._track_own_reference(frames[0])
                                       if self._should_track() else None)
                self.args.avatar = None
                self.outfit, self._undressed = "own", None
                self.my_map = None                  # fitted to the old face too
                if self.my_refiner is not None:     # it was fitted to the old face
                    self.my_refiner = None
                    self._notices.put("Personal refiner off: it belongs to your previous reference")
                jpegs = self._encode_references(frames)
                if self.self_codec is not None:
                    self.self_codec.set_reference(frames, tracked=self.tracked_avatar)
                self.reference_rgb, self.args.reference = frames, paths
                if getattr(self, "auth", None) is not None:
                    self.auth.set_owner(frames[0])
                # Peers belong to the event loop, so the hand-over happens there.
                if self.loop is not None:
                    self.loop.call_soon_threadsafe(self._publish_reference, jpegs)
                else:
                    self.reference_jpegs = jpegs
            if self.sender is not None:
                self._calibrate(frames)
                self.sender.request_keyframe()
        except Exception as exc:
            log.warning("could not change the reference to %s: %s", paths, exc)
            self._notices.put(f"Couldn't change the reference: {exc}")
        else:
            ui.save_prefs(references=paths)
            print(f"  reference: {len(paths)} frames  "
                  f"({sum(map(len, jpegs)) / 1024:.0f} KiB on the wire)")
            self._notices.put("Reference changed")
        finally:
            self._ref_changing = False

    def change_avatar(self, tracked_path: str, refiner_path: Optional[str] = None):
        """Switch to a pre-tracked avatar mid-call: one of your personal ones
        (with its own refiner) or any tracked face. Your neutral face stays."""
        if self._ref_changing:
            self._notices.put("Still preparing the previous avatar…")
            return
        self._ref_changing = True
        self._notices.put("Switching avatar…")
        threading.Thread(target=self._change_avatar, args=(tracked_path, refiner_path),
                         daemon=True).start()

    def _change_avatar(self, tracked_path: str, refiner_path: Optional[str]):
        try:
            tracked = load_tracked_avatar(tracked_path)
            refiner = None
            if refiner_path and os.path.exists(refiner_path):
                from semface.render.fast_refiner import load_student, to_bytes
                refiner = to_bytes(load_student(refiner_path))
            with self._ref_lock:
                self.tracked_avatar, self.my_refiner = tracked, refiner
                self.outfit, self._undressed = "own", None
                self.my_map = self._load_my_map(argparse.Namespace(my_map="auto", avatar=tracked_path))
                self.reference_rgb = [tracked["image"]]
                self.args.avatar, self.args.my_refiner = tracked_path, refiner_path
                if getattr(self, "auth", None) is not None:
                    self.auth.set_owner(tracked["image"])
                jpegs = self._encode_references(self.reference_rgb)
                if self.self_codec is not None:
                    self.self_codec.set_reference(self.reference_rgb, tracked=tracked, refiner=refiner,
                                                  mapping=self.my_map)
                if self.loop is not None:
                    self.loop.call_soon_threadsafe(self._publish_reference, jpegs)
                else:
                    self.reference_jpegs = jpegs
            if self.sender is not None:
                self.sender.request_keyframe()
        except Exception as exc:
            log.warning("could not switch to the avatar %s: %s", tracked_path, exc)
            self._notices.put(f"Couldn't switch avatar: {exc}")
        else:
            name = os.path.basename(os.path.dirname(tracked_path)) \
                if os.path.basename(tracked_path) == "avatar.pt" else os.path.basename(tracked_path)
            print(f"  avatar: {tracked_path}" + (" with its personal refiner" if refiner else ""))
            self._notices.put(f"You now appear as {name}" + (" (personal refiner)" if refiner else ""))
        finally:
            self._ref_changing = False

    def set_outfit(self, name: str):
        """Wear an outfit from weights/wardrobe ("own": the clothes in your
        photo). Returns at once; the others get the new picture when ready."""
        if name == self.outfit:
            return
        if self._ref_changing:
            self._notices.put("Still preparing the previous avatar…")
            return
        self._ref_changing = True
        self._notices.put("Changing outfit…")
        threading.Thread(target=self._change_outfit, args=(name,), daemon=True).start()

    def _change_outfit(self, name: str) -> Optional[str]:
        """-> None, or why it failed."""
        from semface.render import wardrobe
        try:
            with self._ref_lock:
                base = self._undressed or self.tracked_avatar or self._track_own_reference()
                if base is None:
                    raise RuntimeError("outfits need the gagavatar renderer and a tracked face")
                tracked = base
                if name != "own":
                    with TRACK_LOCK:
                        tracked = wardrobe.dressed(self.renderer, base, wardrobe.list_outfits()[name])
                self.tracked_avatar = tracked
                self.reference_rgb = [tracked["image"]]
                jpegs = self._encode_references(self.reference_rgb)
                if self.self_codec is not None:
                    self.self_codec.set_reference(self.reference_rgb, tracked=tracked,
                                                  refiner=self.my_refiner, mapping=self.my_map)
                self.outfit, self._undressed = name, (None if name == "own" else base)
                if self.loop is not None and not self.loop.is_closed():
                    self.loop.call_soon_threadsafe(self._publish_reference, jpegs)
                else:
                    self.reference_jpegs = jpegs
            if self.sender is not None:
                self.sender.request_keyframe()
        except Exception as exc:
            log.warning("could not change the outfit to %s: %s", name, exc)
            self._notices.put(f"Couldn't change the outfit: {exc}")
            return str(exc)
        else:
            self._notices.put("Outfit changed")
            return None
        finally:
            self._ref_changing = False

    def _publish_reference(self, jpegs: list):
        """Event-loop thread: make `jpegs` the reference set and send it to the
        room. Anyone whose channels are not open yet gets it from `_greet`."""
        self.reference_jpegs = jpegs
        self._ref_set_id = (self._ref_set_id + 1) & 0xFF
        rec = self.recorder
        if rec is not None:
            rec.reference(REC_SELF, jpegs)
        for peer in list(self.peers.values()):
            _swallow(peer.send_reference, self._ref_set_id, jpegs)

    def _build_avatar(self, remote: RemoteState, images: list, serial: int):
        """Off-loop: decode a peer's reference set and build their avatar."""
        with remote.build_lock:
            if serial != remote.ref_serial:
                return                              # an even newer set has arrived
            try:
                jpegs, tracked, refiner = split_reference_items(images)
                mapping = map_item_of(images)
                frames = [decode_reference_jpeg(j) for j in jpegs]
                t0 = time.perf_counter()
                remote.codec.set_reference(frames, tracked=tracked, refiner=refiner, mapping=mapping)
            except Exception as exc:
                remote.status = f"avatar failed: {exc}"
                log.warning("[%s] %s", remote.name, remote.status)
                return
        remote.status = ""
        personal = bool(remote.codec.avatar is not None and remote.codec.avatar.meta.get("personal_refiner"))
        log.info("[%s] avatar ready from %d frames (%.0f ms)%s", remote.name, len(frames),
                 (time.perf_counter() - t0) * 1000, ", with their personal refiner" if personal else "")

    # ── peer lifecycle ───────────────────────────────────────────────────────

    def _attach_handlers(self, peer: NeuralPeer) -> RemoteState:
        remote = self.remotes.setdefault(
            peer.peer_id, RemoteState(peer.peer_id, peer.name, self._new_codec()))

        def on_motion(pid, data):
            r = self.remotes.get(pid)
            if r is None:
                return
            if self.netsim_on:
                if r.netsim is None:
                    r.netsim = NetworkSimulator()
                self._deliver_motion(pid, r.netsim.push(data))
            else:
                self._deliver_motion(pid, [data])

        def on_reference(pid, images):
            r = self.remotes.get(pid)
            if r is None:
                return
            r.ref_serial += 1
            r.ref_images = images
            rec = self.recorder
            if rec is not None:
                rec.reference(pid, images)
            r.status = f"building avatar from {len(images)} frames…"
            threading.Thread(target=self._build_avatar, args=(r, images, r.ref_serial),
                             daemon=True).start()

        def on_ctrl(pid, msg):
            r = self.remotes.get(pid)
            if r is None:
                return
            kind = msg.get("type")
            if kind == "ping":
                peer.send_ctrl(ClockSync.pong(msg))
            elif kind == "pong":
                r.clock.on_pong(msg)
            elif kind == "hello":
                r.name = msg.get("name", r.name)
                rec = self.recorder
                if rec is not None:
                    rec.participant(pid, r.name)
                r.motion_tag = self._pick_motion_tag(msg)
                r.motion_r = r.motion_tag is not None
                r.voice_p2p = bool(msg.get("voice_p2p"))
                if isinstance(self.relay, P2PVoice):
                    if not r.voice_p2p:
                        self._notices.put(f"{r.name}'s app is older: they can't hear you (they should update)")
                    elif msg.get("audio") != "p2p-opus":
                        self._notices.put(f"{r.name} sends their voice through a translation server: "
                                          "you won't hear them")
                log.info("[%s] hello (%s, renderer %s, bundle %s)", r.name, msg.get("client", "?"),
                         msg.get("renderer", "?"), msg.get("bundle", 1))
            elif kind == "state":
                was_hand = r.hand
                r.muted = bool(msg.get("muted", r.muted))
                r.cam_off = bool(msg.get("cam_off", r.cam_off))
                r.hand = bool(msg.get("hand", r.hand))
                was_rec, r.recording = r.recording, bool(msg.get("recording", r.recording))
                if "auth_on" in msg:
                    r.auth_on = bool(msg.get("auth_on"))
                if "auth_ok" in msg:
                    was_ok, r.auth_ok = r.auth_ok, msg.get("auth_ok")
                    if r.auth_ok is False and was_ok is not False:
                        self._notices.put(f"Warning: {r.name}'s face is being driven by someone else")
                bg = msg.get("bg", r.bg)
                if bg != r.bg and bg in backgrounds.BACKGROUNDS:
                    r.bg = bg                       # drawn behind their face from now on
                    threading.Thread(target=r.codec.set_background, args=(backgrounds.make(bg),),
                                     daemon=True).start()
                if r.hand and not was_hand:
                    self._notices.put(f"{r.name} raised their hand")
                    self._chime("hand")
                if r.recording and not was_rec:
                    self._notices.put(f"{r.name} started recording the call")
            elif kind == "chat":
                self._receive_chat(r, msg)
            elif kind == "react":
                emoji = str(msg.get("emoji", ""))[:8]
                if emoji in REACTION_SET:
                    r.reactions.append((emoji, time.monotonic()))
            elif kind == "bye":
                r.status = "left"

        def on_state(pid, state):
            r = self.remotes.get(pid)
            if r is None:
                return
            if state == "connected":
                if not r.codec.ready:
                    r.status = "opening channels…"
            elif state in ("failed", "closed", "disconnected"):
                r.status = state

        def on_open(pid):
            r = self.remotes.get(pid)
            if r is not None and not r.codec.ready:
                r.status = "waiting for reference frames…"
            self._greet(pid)

        peer.on_motion = on_motion
        peer.on_voice = self._on_voice_p2p
        peer.on_reference = on_reference
        peer.on_ctrl = on_ctrl
        peer.on_state = on_state
        peer.on_open = on_open
        return remote

    def _greet(self, peer_id: str, attempt: int = 0):
        """Send our name and reference set, once the channels can carry them.

        The reference goes out only here and when you change it, so a send that
        lands before the channel opens leaves a participant as a grey tile for
        the rest of the call. Hence the retry."""
        peer = self.peers.get(peer_id)
        if peer is None or peer.closed:
            return
        if peer.ctrl.readyState != "open" or peer.blob.readyState != "open":
            if attempt >= 40:                       # ~20 s
                r = self.remotes.get(peer_id)
                if r is not None:
                    r.status = "channels never opened"
                log.warning("[%s] giving up on the greeting: ctrl=%s blob=%s",
                            peer.name, peer.ctrl.readyState, peer.blob.readyState)
            elif self.loop is not None:
                self.loop.call_later(0.5, self._greet, peer_id, attempt + 1)
            return
        peer.send_ctrl({"type": "hello", "name": self.args.name,
                        "client": "semface-app", "renderer": self.args.renderer,
                        "motion_formats": ["S", "Q"] + (["R"] if self._motion_tag is not None else []),
                        "motion_tables": self._motion_hello_tag,
                        "motion_tables_known": ([self._motion_tag]
                                                + sorted(t for t in self._motion_known if t != self._motion_tag)
                                                if self._motion_tag is not None else []),
                        "audio": "p2p-opus" if isinstance(self.relay, P2PVoice) else "opus-relay",
                        "voice_p2p": VOICE_P2P_VERSION, "hear": self.args.hear or "",
                        "bundle": self.args.bundle})
        peer.send_ctrl(self._state_msg())
        peer.send_reference(self._ref_set_id, self.reference_jpegs)
        if self.sender is not None:
            self.sender.request_keyframe()          # the newcomer starts from a keyframe
        log.info("[%s] sent hello + %d reference frames (%.0f KiB)", peer.name,
                 len(self.reference_jpegs), sum(map(len, self.reference_jpegs)) / 1024)

    async def _add_peer(self, peer_id: str, name: str, is_offerer: bool):
        if peer_id in self.peers:
            return self.peers[peer_id]
        transport = getattr(self.args, "transport", "auto")
        peer = NeuralPeer(peer_id, name, is_offerer, self.signaling.signal,
                          ice_servers=self.ice_servers,
                          relay_after_s=None if transport == "direct" else RELAY_AFTER_S)
        self.peers[peer_id] = peer
        self._attach_handlers(peer)
        rec = self.recorder
        if rec is not None:
            rec.participant(peer_id, name)
        if transport == "relay":
            await peer.use_relay()
        elif is_offerer:
            await peer.start_offer()
        return peer

    async def _remove_peer(self, peer_id: str):
        peer = self.peers.pop(peer_id, None)
        if self.remotes.pop(peer_id, None) is not None:
            rec = self.recorder
            if rec is not None:
                rec.left(peer_id)
        if self.speaker is not None:
            self.speaker.drop(peer_id)
        if peer is not None:
            await peer.close()

    # ── asyncio side ─────────────────────────────────────────────────────────

    async def _async_main(self):
        self.loop = asyncio.get_running_loop()
        self.signaling = SignalingClient(self.args.signaling, self.args.room, self.args.name)

        async def on_peers(peers):
            print(f"Joined room '{self.args.room}' as {self.args.name} "
                  f"({len(peers)} already present)")
            if self.relay is not None and self.relay.loop is None:
                # Our signaling id is also our audio id, so the other side can tie
                # a voice (and its mouth) from the server to the peer it matches.
                self.relay.attach(self.loop, self.signaling.peer_id)
                self._relay_task = asyncio.create_task(self.relay.run())
            for p in peers:
                await self._add_peer(p["id"], p["name"], is_offerer=True)

        async def on_peer_joined(p):
            print(f"{p['name']} joined")
            self._notices.put(f"{p['name']} joined")
            self._chime("join")
            await self._add_peer(p["id"], p["name"], is_offerer=False)

        async def on_peer_left(pid):
            name = self.remotes[pid].name if pid in self.remotes else pid
            print(f"{name} left")
            self._notices.put(f"{name} left")
            self._chime("leave")
            if self.pinned == pid:
                self.pinned = None
            await self._remove_peer(pid)

        async def on_signal(src, data):
            peer = self.peers.get(src)
            if peer is None:
                peer = await self._add_peer(src, src, is_offerer=False)
            await peer.handle_signal(data)

        async def on_reconnecting():
            self._notices.put("Lost the connection to the server: reconnecting…")

        async def on_rejoined(resumed: bool, peers: list):
            present = {p["id"]: p["name"] for p in peers}
            if resumed:
                # Same id: the calls carried on peer to peer. Catch up on who
                # left or came while we were away (newcomers were told to wait
                # for our offer).
                for pid in [pid for pid in self.peers if pid not in present]:
                    await self._remove_peer(pid)
                for pid, name in present.items():
                    if pid not in self.peers:
                        await self._add_peer(pid, name, is_offerer=True)
                self._send_state()
                self._notices.put("Reconnected")
                return
            # A new id (the server restarted, or we were away too long): join afresh.
            for pid in list(self.peers):
                await self._remove_peer(pid)
            if self.relay is not None and self.relay.loop is not None:
                self.relay.rejoin(self.signaling.peer_id)
            for pid, name in present.items():
                await self._add_peer(pid, name, is_offerer=True)
            self._notices.put(f"Rejoined '{self.args.room}'")

        self.signaling.on_peers = on_peers
        self.signaling.on_peer_joined = on_peer_joined
        self.signaling.on_peer_left = on_peer_left
        self.signaling.on_signal = on_signal
        self.signaling.on_reconnecting = on_reconnecting
        self.signaling.on_rejoined = on_rejoined

        await self.signaling.connect()
        runner = asyncio.create_task(self.signaling.run())
        next_ping = 0.0
        while self.running:
            await asyncio.sleep(0.1)
            if time.monotonic() >= next_ping:
                next_ping = time.monotonic() + CLOCK_PING_S
                for peer in list(self.peers.values()):
                    _swallow(peer.send_ctrl, ClockSync.ping())
        runner.cancel()

        if self.relay is not None:
            await self.relay.close()
            if self._relay_task is not None:
                self._relay_task.cancel()
        for pid in list(self.peers):
            await self._remove_peer(pid)
        await self.signaling.close()

    # ── in-call actions (any thread) ─────────────────────────────────────────

    def join(self):
        """Leave the green room: connect to signaling and the room."""
        if self.joined:
            return
        self.joined = True
        self._joined_at = time.monotonic()
        record = getattr(self.args, "record", None)
        if record:
            self.start_recording(None if record == "auto" else record)
        self._net_thread = threading.Thread(target=lambda: asyncio.run(self._async_main()), daemon=True)
        self._net_thread.start()

    def _watch_room(self):
        """Green room: ask the signaling server who is in the room, every few
        seconds, until you join."""
        import json
        import urllib.request
        url = ui.rooms_url(self.args.signaling)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # it's on the LAN
        while self.running and not self.joined:
            try:
                with opener.open(url, timeout=2.0) as r:
                    rooms = json.loads(r.read().decode("utf-8"))
                people = rooms.get(self.args.room, []) if isinstance(rooms, dict) else []
                self._room_people = [str(p.get("name", "?")) for p in people if isinstance(p, dict)]
                self._room_error = ""
            except Exception as exc:
                self._room_error = str(exc) or "unreachable"
            for _ in range(int(ROOM_POLL_S / 0.1)):
                if not self.running or self.joined:
                    return
                time.sleep(0.1)

    def _waiting_text(self) -> str:
        if self._room_error:
            return "Can't reach the signaling server yet. You can still join and wait there."
        people = self._room_people
        if people is None:
            return f"Checking who is in '{self.args.room}'…"
        if not people:
            return f"No one else is in '{self.args.room}' yet"
        if len(people) == 1:
            return f"{people[0]} is in the call"
        if len(people) == 2:
            return f"{people[0]} and {people[1]} are in the call"
        return f"{people[0]}, {people[1]} and {len(people) - 2} more are in the call"

    def set_camera(self, index: int):
        """Settings: use another webcam (opened first, then swapped in)."""
        if self.args.video or self.sender is None or index == self.args.camera:
            return
        self.args.camera = int(index)
        if self.cam_paused:
            self._notices.put("Camera changed: it starts when you turn the camera on")
            return

        def swap():
            try:
                src = CameraReader(int(index), self.args.width, self.args.height, fps=self.args.camera_fps,
                                   backend=self.args.camera_backend)
            except Exception as exc:
                self._notices.put(f"Couldn't open that camera: {exc}")
                return
            with self._source_lock:
                old, self.source = self.source, src
            if old is not None:
                old.close()
            if self.sender is not None:
                self.sender.request_keyframe()
            self._notices.put(f"Camera: {src.name}")
        threading.Thread(target=swap, daemon=True).start()

    def set_mic(self, device: Optional[int]):
        """Settings: another microphone."""
        if self.relay is None:
            return
        try:
            rate = probe_input_rate(device)
            mic = MicReader(self._on_mic_chunk, chunk_samples=int(rate * MIC_CHUNK_MS / 1000),
                            device=device, sample_rate=rate)
        except Exception as exc:
            self._notices.put(f"Couldn't open that microphone: {exc}")
            return
        old, self.mic = self.mic, None
        if old is not None:
            old.close()
        self.relay.set_mic_rate(rate)
        self.dsp = self._new_dsp(rate)                  # a new echo path
        self.mic = mic
        mic.start()
        self.args.input_device = device
        self._notices.put(f"Microphone: {mic.name}")

    def set_speaker(self, device: Optional[int]):
        """Settings: another speaker or headset."""
        if self.speaker is None:
            return
        try:
            spk = SpeakerMixer(SAMPLE_RATE, device=device)
            spk.on_played = self._on_played
            spk.start()
        except Exception as exc:
            self._notices.put(f"Couldn't open that speaker: {exc}")
            return
        old, self.speaker = self.speaker, spk
        old.close()
        self.args.output_device = device
        self._notices.put("Speaker changed")

    def _settings_fields(self) -> list:
        from .settings import Field as F, audio_devices, camera_devices
        fields = []
        if self.args.video:
            fields.append(F("cam_note", f"Playing {os.path.basename(self.args.video)} instead of a camera.",
                            "note", section="Camera"))
        elif self.sender is not None:
            fields.append(F("camera", "Camera", "choice", self.args.camera,
                            tuple(camera_devices(self.args.camera)), section="Camera"))
        else:
            fields.append(F("cam_note", "No camera in this call (listen-only).", "note", section="Camera"))
        if self.relay is not None:
            fields += [F("mic", "Microphone", "choice", self.args.input_device,
                         tuple(audio_devices("input")), section="Audio"),
                       F("mic_level", "Input level", "meter",
                         hint="Speak normally: the bar should reach about halfway."
                         + ("  You are muted: nothing is sent." if self.mic_muted else ""), section="Audio"),
                       F("speaker", "Speaker", "choice", self.args.output_device,
                         tuple(audio_devices("output")), section="Audio"),
                       F("test_sound", "Test", "button", "Play test sound", section="Audio"),
                       F("aec", "Echo cancellation", "check", self.aec_on,
                         hint="Stops the others hearing themselves through your speakers. "
                              "You can turn it off when you wear headphones.", section="Audio"),
                       F("noise_suppression", "Noise suppression", "check", self.ns_on,
                         hint="Turns down background noise: rain, traffic, wind, fans, hum.", section="Audio"),
                       F("denoise", "Noise suppression type", "choice", self.denoise_kind,
                         tuple((k, DENOISER_LABELS[k]) for k in DENOISERS if k != "off"),
                         hint="Strong (RNNoise) removes changing noise like rain and traffic and adds 10 ms. "
                              "Strongest (DeepFilterNet) needs more CPU. Light removes only steady noise.",
                         section="Audio"),
                       F("agc", "Automatic microphone volume", "check", self.agc_on,
                         hint="Makes a quiet microphone loud enough, for the others and for the translation.",
                         section="Audio")]
        else:
            fields.append(F("audio_note", "Audio is off in this call (start it with -Audio or -Relay).", "note",
                            section="Audio"))
        if self.sender is not None:
            lo, hi = (int(round(x * 100)) for x in GAIN_RANGE)
            fields += [F("expressiveness", "Expressiveness", "slider", int(round(self.shaper.gain * 100)),
                         lo=lo, hi=hi, unit="%",
                         hint="How strongly your expressions show on your avatar; 100% is as tracked.",
                         section="Your avatar"),
                       F("background", "Background", "choice", self.background,
                         tuple((n, backgrounds.label(n)) for n in backgrounds.names()),
                         hint="Everyone sees you in front of it; only its name is sent.",
                         section="Your avatar"),
                       *self._outfit_fields(F),
                       F("eye_contact", "Eye contact: keep my gaze on the people I talk to", "check",
                         self.shaper.eye_contact,
                         hint="Holds the small eye movements of reading the screen on the viewer; "
                              "looking away still shows.", section="Your avatar")]
        fields += [F("theme", "Theme", "choice", theme.NAME, tuple(theme.NAMES.items()), section="Display"),
                   F("smooth", "Smooth motion", "choice", self.smooth_mode,
                     (("auto", "Auto: on when the GPU has time"), ("on", "On: up to 60 fps"),
                      ("off", "Off: received frames only")),
                     hint="Draws in-between frames of the people you see.", section="Display"),
                   F("natural_motion", "Natural motion", "check", self.natural_motion,
                     hint="Faces always move like real heads: gaps, lag and lost faces are bridged smoothly "
                          "(about 30 ms later). Off: frames are shown exactly as they arrive.",
                     section="Display"),
                   F("idle_presence", "Keep faces alive when a camera is off (blinks, breathing)", "check",
                     self.idle_presence, section="Display"),
                   F("sounds", "Play a sound when people join, leave or raise a hand", "check",
                     self.sounds_on, section="Display")]
        if self.joined:
            fields.append(F("netsim", "Simulate a bad network (demo)", "check", self.netsim_on,
                            hint="Drops 20 % of the motion you receive and adds 0.3–0.6 s stalls, to show "
                                 "Natural motion on and off. Not saved.", section="Demo"))
        return fields

    def _outfit_controls(self, control_type) -> list:
        """The call bar's Outfit button: a menu of the photos in weights/wardrobe."""
        from semface.render.wardrobe import list_outfits
        if not hasattr(getattr(self, "renderer", None), "build_from_tracked"):
            return []
        names = list_outfits()
        entries = [control_type("", label, f"outfit:{name}", "shirt",
                                "on" if name == self.outfit else "default")
                   for name, label in (("own", "My own clothes"), *((n, n) for n in names))]
        if not names:
            entries.append(control_type("", "Add photos of tops to weights/wardrobe", "outfit:own"))
        return [control_type("", "Changing…" if self._ref_changing else "Outfit", "outfit:menu", "shirt",
                             "default" if self.outfit == "own" else "on", group=1, menu=tuple(entries))]

    def _outfit_fields(self, field_type) -> list:
        from semface.render.wardrobe import list_outfits
        if not hasattr(getattr(self, "renderer", None), "build_from_tracked"):
            return []
        choices = (("own", "My own clothes"), *((n, n) for n in list_outfits()))
        return [field_type("outfit", "Outfit", "choice", self.outfit, choices,
                           hint="From the photos in weights/wardrobe. A photo with shoulders "
                                "frames you wider.", section="Your avatar")]

    def _on_setting(self, key: str, value):
        if key == "camera":
            self.set_camera(int(value))
        elif key == "mic":
            self.set_mic(value)
        elif key == "speaker":
            self.set_speaker(value)
        elif key == "test_sound":
            self._chime("test", force=True)
        elif key == "denoise":
            self.denoise_kind = str(value)
            dsp = self.dsp
            notice = dsp.set_denoise(self.denoise_kind) if dsp is not None else None
            if notice:
                self._notices.put(notice)
            self._pending_prefs["denoise"] = self.denoise_kind
        elif key in ("aec", "noise_suppression", "agc"):
            on = bool(value)
            if key == "aec":
                self.aec_on = on
            elif key == "agc":
                self.agc_on = on
            else:
                self.ns_on = on
            dsp = self.dsp
            if dsp is not None:
                dsp.aec, dsp.ns, dsp.agc = self.aec_on, self.ns_on, self.agc_on   # read at the next chunk
            self._pending_prefs[key] = on
        elif key == "expressiveness":
            self.shaper.gain = float(value) / 100.0
            self._pending_prefs["expressiveness"] = int(value)
        elif key == "outfit":
            self.set_outfit(str(value))
        elif key == "background":
            self.set_background(str(value))
            self._pending_prefs["background"] = self.background
        elif key == "eye_contact":
            self.shaper.eye_contact = bool(value)
            self.shaper.reset()
            self._pending_prefs["eye_contact"] = bool(value)
        elif key == "smooth":
            self.smooth_mode = str(value)
            self._pending_prefs["smooth"] = self.smooth_mode
        elif key == "theme":
            ui.apply_theme(str(value))
            self._pending_prefs["theme"] = theme.NAME
        elif key == "natural_motion":
            self.set_natural_motion(bool(value), save=False)
            self._pending_prefs["natural_motion"] = self.natural_motion
        elif key == "netsim":
            self.set_netsim(bool(value))
        elif key == "idle_presence":
            self.idle_presence = bool(value)
            self._pending_prefs["idle_presence"] = self.idle_presence
        elif key == "sounds":
            self.sounds_on = bool(value)
            self._pending_prefs["sounds"] = self.sounds_on

    def open_settings(self, parent=None):
        from .settings import SettingsDialog
        self._pending_prefs = {}
        dlg = SettingsDialog(self._settings_fields(), self._on_setting, level=self._mic_level.value,
                             parent=parent)
        dlg.exec()
        if self._pending_prefs:
            ui.save_prefs(**self._pending_prefs)
            self._pending_prefs = {}

    def set_theme(self, name: str, save: bool = True):
        """Light or dark windows, switched at once (GUI thread)."""
        ui.apply_theme(name)
        if save:
            ui.save_prefs(theme=theme.NAME)

    # ── natural motion and the network simulator ────────────────────────────

    def set_natural_motion(self, on: bool, save: bool = True):
        """Every face (yours included) gets a displayed state that moves like
        a real head (motion.NaturalMotion), or the received codes as they are."""
        self.natural_motion = bool(on)
        codecs = [r.codec for r in list(self.remotes.values())]
        if self.self_codec is not None:
            codecs.append(self.self_codec)
        for codec in codecs:
            codec.motion = NaturalMotion() if self.natural_motion else None
        if save:
            ui.save_prefs(natural_motion=self.natural_motion)
        self._notices.put("Natural motion on: faces always move smoothly" if self.natural_motion
                          else "Natural motion off: frames as they arrive")

    def set_netsim(self, on: bool):
        self.netsim_on = bool(on)
        if not self.netsim_on:
            for r in list(self.remotes.values()):
                sim, r.netsim = r.netsim, None
                held = sim.flush() if sim is not None else []
                if held and self.loop is not None:
                    self.loop.call_soon_threadsafe(self._deliver_motion, r.peer_id, held)
        self._notices.put("Simulating a bad network: 20 % of motion lost, stalls of 0.3–0.6 s"
                          if self.netsim_on else "Network simulation off")

    def _deliver_motion(self, pid: str, messages: list):
        """Event-loop thread: motion messages, as they reach the face."""
        r = self.remotes.get(pid)
        if r is None:
            return
        for data in messages:
            codes = r.codec.on_message(data)
            if codes:                               # a packet or a bundle
                r.last_motion_at = time.perf_counter()
                if r.voice_rx is not None:          # the peer-to-peer voice waits for the face
                    r.voice_rx.note_face(capture_clock_ms(), codes[0].t_ms)
                rec = self.recorder
                if rec is not None:
                    rec.motion(pid, data)

    # ── recording ────────────────────────────────────────────────────────────

    def start_recording(self, path: Optional[str] = None) -> bool:
        """Records what crosses the wire (reference sets, motion, voices), not
        pixels: ~0.4 MB a minute for two people. tools/replay_call.py renders
        it as a video. Everyone in the call is told (the REC badge)."""
        if self.recorder is not None:
            return True
        path = path or default_recording_path(self.args.room, folder=os.path.join(_ROOT, "outputs", "recordings"))
        try:
            rec = CallRecorder(path, room=self.args.room, me=self.args.name)
        except Exception as exc:
            log.warning("could not start recording: %s", exc)
            self._notices.put(f"Couldn't start recording: {exc}")
            return False
        with self._ref_lock:
            if self.reference_jpegs:
                rec.reference(REC_SELF, list(self.reference_jpegs))
        for pid, r in list(self.remotes.items()):
            rec.participant(pid, r.name)
            if r.ref_images:
                rec.reference(pid, r.ref_images)
        self.recorder = rec
        if self.sender is not None:
            self.sender.request_keyframe()
        self.recording = True
        self._send_state()
        self._notices.put("Recording. Everyone in the call can see it")
        print(f"  recording to {rec.path}")
        return True

    def stop_recording(self, quiet: bool = False) -> Optional[str]:
        rec, self.recorder = self.recorder, None
        if rec is None:
            return None
        self.recording = False
        rec.close()
        if not quiet:
            self._send_state()
        size = rec.bytes_written / 1e6
        if rec.error:
            msg = f"Recording stopped early: {rec.error}"
        else:
            msg = f"Recording saved ({rec.duration_s / 60:.1f} min, {size:.1f} MB)"
        print(f"  {msg}: {rec.path}\n  replay: python tools/replay_call.py \"{rec.path}\"")
        if not quiet:
            self._notices.put(msg)
        return rec.path

    # ── chat and transcript ──────────────────────────────────────────────────

    def send_chat(self, text: str):
        """To everyone, peer to peer (ctrl channel); each side translates it
        into the language it hears, through the relay."""
        text = text.strip()[:2000]
        if not text:
            return
        msg = {"type": "chat", "id": uuid.uuid4().hex[:10], "text": text, "lang": self.args.speaks,
               "t": time.time()}
        self._broadcast_ctrl(msg)
        self.chat.append({"who": "", "name": self.args.name, "text": text, "translated": "",
                          "lang": self.args.speaks, "t": msg["t"], "mine": True, "seq": next(self._seq)})
        self._panel_version += 1

    def _receive_chat(self, remote: RemoteState, msg: dict):
        text = str(msg.get("text", "")).strip()[:2000]
        if not text:
            return
        entry = {"who": remote.peer_id, "name": remote.name, "text": text, "translated": "",
                 "lang": str(msg.get("lang") or ""), "t": time.time(), "mine": False, "seq": next(self._seq)}
        self.chat.append(entry)
        self._panel_version += 1
        if self.panel != "chat":
            self._chat_unread += 1
            self._notices.put(f"{remote.name}: {text if len(text) <= 60 else text[:57] + '…'}")
        self._chime("chat")
        target = self.args.hear or self.args.speaks
        if self.relay is not None and entry["lang"] and target and entry["lang"] != target:
            def done(texts, e=entry):
                if texts and texts[0] and texts[0] != e["text"]:
                    e["translated"] = texts[0]
                    self._panel_version += 1
            self.relay.request_translation([text], entry["lang"], target, done)

    def _chat_lines(self) -> tuple:
        out = []
        for e in self.chat:
            shown = e["translated"] or e["text"]
            orig = f"{lang_name(e['lang'])}: {e['text']}" if e["translated"] else ""
            out.append(cv.ChatLine(e["name"], shown, orig, time.strftime("%H:%M", time.localtime(e["t"])),
                                   e["mine"], "chat"))
        return tuple(out)

    def _transcript_entries(self) -> list:
        """(t, name, text, kind, mine) for the speech and the chat, in order."""
        rows = [(t, name, text, "speech", False, seq) for t, name, text, seq in self.transcript.values()]
        rows += [(e["t"], e["name"], e["translated"] or e["text"], "chat", e["mine"], e["seq"])
                 for e in self.chat]
        return [r[:5] for r in sorted(rows, key=lambda r: (r[0], r[5]))]

    def _transcript_lines(self) -> tuple:
        return tuple(cv.ChatLine(name, text, "", time.strftime("%H:%M:%S", time.localtime(t)), mine, kind)
                     for t, name, text, kind, mine in self._transcript_entries())

    def transcript_markdown(self) -> str:
        rows = self._transcript_entries()
        people = sorted({self.args.name} | {r.name for r in self.remotes.values()}
                        | {name for _, name, _, _, _ in rows})
        start = rows[0][0] if rows else time.time()
        lines = [f"# SemFace call: room '{self.args.room}'", "",
                 f"{time.strftime('%d %b %Y, %H:%M', time.localtime(start))} · {', '.join(people)}", ""]
        if self.args.hear:
            lines += [f"Speech as heard in {lang_name(self.args.hear)} (live translation).", ""]
        for t, name, text, kind, mine in rows:
            who = f"{name} (you)" if mine else name
            lines.append(f"- **{time.strftime('%H:%M:%S', time.localtime(t))} {who}**"
                         f"{' (chat)' if kind == 'chat' else ''}: {text}")
        return "\n".join(lines) + "\n"

    def export_transcript(self, path: str) -> bool:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.transcript_markdown())
            return True
        except OSError as exc:
            log.warning("could not save the transcript: %s", exc)
            return False

    def set_panel(self, panel: str):
        self.panel = panel if panel in ("", "chat", "transcript") else ""
        if self.panel == "chat":
            self._chat_unread = 0

    def _state_msg(self) -> dict:
        auth = getattr(self, "auth", None)
        return {"type": "state", "muted": self.mic_muted, "cam_off": self.cam_paused,
                "hand": self.hand_raised, "recording": self.recording, "bg": self.background,
                "auth_ok": None if auth is None else auth.state, "auth_on": auth is not None}

    def set_authenticity(self, on: bool):
        """Start or stop the authenticity check mid-call (More menu, U). Turning it off is visible to the others
        ("Identity not checked" on your tile), so switching it off cannot hide someone else behind your face."""
        if self.sender is None:
            return
        auth = getattr(self, "auth", None)
        if on and auth is None:
            self.auth = AuthGuard(self._on_auth_change)
            self.auth.set_owner(self.reference_rgb[0])
            self.auth.start()
        elif not on and auth is not None:
            auth.stop()
            self.auth = None
        self._send_state()

    def _on_auth_change(self, ok: Optional[bool], score: float):
        """Authenticity verdict changed (worker thread): tell everyone, and tell you."""
        log.info("authenticity: %s (similarity %.2f)", {True: "owner", False: "someone else", None: "unknown"}[ok], score)
        if ok is False:
            self._notices.put("Your face does not match this avatar: the others see a warning")
        self._send_state()

    def set_background(self, name: str):
        """Your studio background: only its name is sent; everyone (your own
        preview too) draws your face over it."""
        if name not in backgrounds.BACKGROUNDS:
            return
        self.background = name
        self._send_state()
        if self.self_codec is not None:
            codec = self.self_codec
            threading.Thread(target=codec.set_background, args=(backgrounds.make(name),), daemon=True).start()
        self._notices.put(f"Background: {backgrounds.label(name)}")

    def _broadcast_ctrl(self, msg: dict):
        if self.loop is None:
            return
        for peer in list(self.peers.values()):
            self.loop.call_soon_threadsafe(_swallow, peer.send_ctrl, msg)

    def _send_state(self):
        self._broadcast_ctrl(self._state_msg())

    def set_mic_muted(self, muted: bool):
        if self.relay is None:
            self._notices.put("Audio is off in this call")
            return
        self.mic_muted = bool(muted)
        self._send_state()
        self._notices.put("Microphone off" if self.mic_muted else "Microphone on")

    def set_cam_paused(self, paused: bool):
        """Camera off: nothing is tracked or sent, and a real webcam is released
        (its light goes off). Peers see your avatar idling instead."""
        if self.source is None:
            return
        paused = bool(paused)
        if paused == self.cam_paused:
            return
        self.cam_paused = paused
        self._send_state()
        if paused:
            self._notices.put("Camera off")
            if isinstance(self.source, CameraReader):
                with self._source_lock:
                    old, self.source = self.source, None
                old.close()
            return
        self._notices.put("Camera on")
        if self.source is None:
            def reopen():
                try:
                    src = CameraReader(self.args.camera, self.args.width, self.args.height,
                                       fps=self.args.camera_fps, backend=self.args.camera_backend)
                except Exception as exc:
                    self._notices.put(f"Couldn't reopen the camera: {exc}")
                    self.cam_paused = True
                    self._send_state()
                    return
                with self._source_lock:
                    self.source = src
                if self.sender is not None:
                    self.sender.request_keyframe()
            threading.Thread(target=reopen, daemon=True).start()
        elif self.sender is not None:
            self.sender.request_keyframe()

    def toggle_hand(self):
        self.hand_raised = not self.hand_raised
        self._send_state()
        self._notices.put("Hand raised" if self.hand_raised else "Hand lowered")

    def send_reaction(self, emoji: str):
        if emoji not in REACTION_SET:
            return
        self._my_reactions.append((emoji, time.monotonic()))
        self._broadcast_ctrl({"type": "react", "emoji": emoji})

    def set_self_view(self, view: str):
        """Your tile: "camera" (no self render, saves GPU) or "avatar" (your face
        drawn exactly as the others see it, with your camera small in a corner)."""
        if view not in ("camera", "avatar") or self.source is None:
            return
        self.self_view = view
        self.set_self_preview(view == "avatar")

    def _chime(self, kind: str, force: bool = False):
        """A short UI sound through the call's speaker (none without audio)."""
        if self.speaker is None or not (self.sounds_on or force):
            return
        notes = {"join": (660, 880), "leave": (880, 587), "hand": (988,),
                 "test": (523, 659, 784, 1047), "chat": (1175,)}.get(kind)
        if not notes:
            return
        sr, dur = SAMPLE_RATE, 0.11
        t = np.arange(int(sr * dur)) / sr
        env = np.minimum(1.0, t / 0.01) * np.exp(-t / 0.05)
        tone = np.concatenate([0.18 * env * np.sin(2 * np.pi * f * t) for f in notes]).astype(np.float32)
        try:
            self.speaker.push("__ui__", tone)
        except Exception as exc:
            log.debug("chime failed: %s", exc)

    # ── UI (main thread) ─────────────────────────────────────────────────────

    def _badge(self) -> tuple[str, str]:
        """The header chip: our motion bitrate against a video call's."""
        if self.sender is None or self.cam_paused:
            return "", ""
        kbps = self._tx_msgs.kbps()
        if kbps <= 0:
            return "", ""
        times = HD_VIDEO_KBPS / kbps
        return (f"Face {kbps:.2f} kbps · {times:,.0f}× less than HD video",
                f"Your face is sent as {self._tx_video.pps():.0f} expression codes a second, "
                f"{kbps:.2f} kbps. A 720p video call needs about {HD_VIDEO_KBPS / 1000:.1f} Mbps "
                "(Zoom's published figure).")

    def _sample_history(self):
        """Once a second: the numbers the stats panel plots."""
        now = time.monotonic()
        if now - self._history_t < 1.0:
            return
        self._history_t = now

        def put(key, value):
            self._history.setdefault(key, deque(maxlen=HISTORY_LEN)).append(value)
        put("tx_kbps", self._tx_msgs.kbps() if self.sender is not None else None)
        put("track_ms", self._track_ms if self.sender is not None else None)
        for r in list(self.remotes.values()):
            put(f"{r.peer_id}:fps", r.renders.pps())
            put(f"{r.peer_id}:lat", r.latency_median())
        live = {f"{pid}:{k}" for pid in self.remotes for k in ("fps", "lat")} | {"tx_kbps", "track_ms"}
        for key in [k for k in self._history if k not in live]:
            del self._history[key]

    def _stats_sections(self) -> list:
        hist = self._history
        sections = []
        if self.sender is not None:
            msgs, size = self._tx_msgs.pps(), self._tx_msgs.mean_bytes()
            wire = msgs * datachannel_wire_bytes(int(size)) * 8 / 1000 if msgs else 0.0
            lines = (f"{self._tx_video.pps():.0f} codes/s in {msgs:.0f} messages/s of {size:.0f} B",
                     f"motion {self._tx_msgs.kbps():.2f} kbps payload, ~{wire:.0f} kbps on the wire",
                     (f"audio {self._tx_audio.kbps():.1f} kbps" + self._dsp_text())
                     if self.relay is not None else "audio off",
                     f"renderer {self.args.renderer}"
                     + (f", self view {self._self_renders.pps():.0f} fps {self._self_render_ms:.0f} ms"
                        if self.self_preview else ""))
            sections.append(cv.StatsSection(
                "You (sending)", lines,
                (cv.Series("motion", tuple(hist.get("tx_kbps", ())), "kbps", ui.GREEN),
                 cv.Series("tracking", tuple(hist.get("track_ms", ())), "ms", ui.AMBER))))
        for r in list(self.remotes.values()):
            peer = self.peers.get(r.peer_id)
            if peer is None:
                continue
            v_kbps, a_kbps = peer.stats_rx.kbps()
            codec = r.codec
            lat = r.latency_median()
            have_sync = r.av_sync.playhead_t_ms() is not None
            lines = (f"motion {v_kbps:.2f} kbps, audio {a_kbps:.1f} kbps"
                     + (" · via relay" if getattr(peer, "relayed", False) else " · direct"),
                     f"render {r.render_ms:.0f} ms, latency {f'{lat:.0f} ms' if lat is not None else 'n/a'}",
                     f"lost {codec.lost}, skipped {codec.dropped}, A/V drift "
                     + (f"{r.sync_drift_ms:+.0f} ms" if have_sync else "n/a")
                     + (f", mouth from audio {codec.mouth_weight * 100:.0f}%" if codec.mouth_weight > 0 else ""))
            if codec.motion is not None:
                lines += (codec.motion.stats_text(),)
            if r.netsim is not None:
                lines += (f"simulated bad network: {r.netsim.dropped} messages dropped, "
                          f"{r.netsim.stalls} stalls",)
            sections.append(cv.StatsSection(
                r.name, lines,
                (cv.Series("frames", tuple(hist.get(f"{r.peer_id}:fps", ())), "fps", ui.ACCENT),
                 cv.Series("latency", tuple(hist.get(f"{r.peer_id}:lat", ())), "ms", ui.AMBER))))
        return sections

    def _dsp_text(self) -> str:
        dsp = self.dsp
        if dsp is None:
            return ""
        denoise = f", denoise {dsp.denoise}" if dsp.ns else ""
        if not dsp.aec:
            return ", echo cancel off" + denoise
        delay = dsp.delay_ms
        echo = (f", echo cut {dsp.erle_db:.0f} dB (delay {delay:.0f} ms)" if delay is not None
                else ", echo cancel waiting for speech")
        return echo + denoise

    def _update_speaker(self) -> Optional[str]:
        """The peer in the spotlight: the loudest talker, held for a moment so
        the layout does not flicker between two people."""
        now = time.monotonic()
        levels = {pid: r.speaking() for pid, r in self.remotes.items()}
        best = max(levels, key=levels.get, default=None)
        cur = self._speaker if self._speaker in levels else None
        if best is not None and levels[best] > 0.25 and best != cur:
            if cur is None or now - self._speaker_since > SPEAKER_HOLD_S:
                self._speaker, self._speaker_since = best, now
        elif cur is None and levels:
            self._speaker = next(iter(levels))
        return self._speaker

    def ui_loop(self):
        """Run the call window on the main thread until the user leaves."""
        win: Optional[cv.CallWindow] = None

        def refresh() -> Optional[cv.CallState]:
            if not self.running:
                win.close()
                return None
            self._sample_history()
            tiles = [self._self_tile()] + [self._remote_tile(r) for r in list(self.remotes.values())]
            while not self._notices.empty():
                win.toast(self._notices.get_nowait())
            badge, tip = self._badge() if self.joined else ("", "")
            if self.joined and self._joined_at is not None:
                secs = int(time.monotonic() - self._joined_at)
                timer = (f"{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}" if secs >= 3600
                         else f"{secs // 60:02d}:{secs % 60:02d}")
            else:
                timer = ""
            return cv.CallState(
                tiles=tiles, controls=self._controls(), timer=timer,
                green_room=not self.joined, waiting="" if self.joined else self._waiting_text(),
                panel=self.panel, panel_version=self._panel_version,
                chat=self._chat_lines() if self.panel == "chat" else (),
                transcript=self._transcript_lines() if self.panel == "transcript" else (),
                recording=self.recording or any(r.recording for r in self.remotes.values()),
                badge=badge, badge_tip=tip,
                stats=self._stats_sections() if self.show_stats else [],
                show_stats=self.show_stats, layout=self.layout,
                pinned=self.pinned if self.pinned in self.remotes else None,
                speaker=self._update_speaker())

        def on_action(action: str):
            if action == "leave":
                self.running = False
                win.close()
            elif action == "join":
                self.join()
                win.toast(f"Joining '{self.args.room}'…")
            elif action == "settings":
                self.open_settings(win)
            elif action == "natural":
                self.set_natural_motion(not self.natural_motion)
            elif action == "theme":
                self.set_theme("light" if theme.is_dark() else "dark")
            elif action == "record":
                if self.recorder is None:
                    self.start_recording()
                else:
                    self.stop_recording()
            elif action.startswith("chat:"):
                self.send_chat(action[5:])
            elif action == "panel:toggle-chat":
                self.set_panel("" if self.panel == "chat" else "chat")
            elif action.startswith("panel:"):
                self.set_panel(action.split(":", 1)[1])
            elif action == "transcript:export":
                default = os.path.join(os.path.expanduser("~"), "Documents",
                                       f"semface_{self.args.room}_{time.strftime('%Y%m%d_%H%M')}.md")
                path = win.ask_save_path("Save the transcript", default)
                if path:
                    win.toast(f"Saved {os.path.basename(path)}" if self.export_transcript(path)
                              else "Couldn't save the transcript")
            elif action == "mic":
                self.set_mic_muted(not self.mic_muted)
            elif action == "camera":
                self.set_cam_paused(not self.cam_paused)
            elif action == "selfview":
                self.set_self_view("camera" if self.self_view == "avatar" else "avatar")
            elif action.startswith("selfview:"):
                self.set_self_view(action.split(":", 1)[1])
            elif action == "avatar":
                self._choose_avatar(win)
            elif action.startswith("outfit:"):
                self.set_outfit(action.split(":", 1)[1])
            elif action.startswith("react:"):
                self.send_reaction(action.split(":", 1)[1])
            elif action == "hand":
                self.toggle_hand()
            elif action == "auth":
                on = getattr(self, "auth", None) is None
                self.set_authenticity(on)
                win.toast("Authenticity check on" if on else
                          "Authenticity check off: the others see that your identity is not checked")
            elif action == "captions":
                self.captions_on = not self.captions_on
                win.toast("Captions on" if self.captions_on else "Captions off")
            elif action.startswith("layout:"):
                mode = action.split(":", 1)[1]
                if mode == "next":
                    mode = cv.LAYOUTS[(cv.LAYOUTS.index(self.layout) + 1) % len(cv.LAYOUTS)]
                if mode in cv.LAYOUTS:
                    self.layout = mode
                    ui.save_prefs(layout=mode)
                    win.toast(f"{cv.LAYOUT_NAMES[mode]} layout")
            elif action.startswith("pin:"):
                key = action.split(":", 1)[1]
                self.pinned = None if self.pinned == key else key
                if self.pinned and self.layout == "grid":
                    self.layout = "spotlight"
                r = self.remotes.get(key)
                win.toast(f"Pinned {r.name}" if self.pinned and r else "Unpinned")
            elif action == "stats":
                self.show_stats = not self.show_stats
            elif action == "neutral":
                self.reset_neutral()
            elif action == "snapshot":
                os.makedirs("outputs", exist_ok=True)
                path = os.path.join("outputs", f"conference_{int(time.time())}.png")
                if win.snapshot(path):
                    win.toast(f"Saved {path}")
                    print(f"Saved {path}")
                else:
                    win.toast("Could not save the snapshot")

        invite = (f"Join my SemFace call: room '{self.args.room}' "
                  f"(signaling {self.args.signaling})")
        win = cv.CallWindow(WINDOW_TITLE, self.args.room, self.args.tile, refresh, on_action,
                            invite=invite)
        if self.joined:
            win.toast(f"Joined '{self.args.room}'", 3.0)
        ui.exec_window(win)

    def _choose_avatar(self, win):
        """A: the avatar gallery (your personal avatars, the kit's faces,
        examples, or image files), then switch to the choice mid-call."""
        from .avatars import AvatarDialog, find_avatars
        current = getattr(self.args, "avatar", None) or ""
        dlg = AvatarDialog(find_avatars(_ROOT), EXAMPLES_DIR, current=current, parent=win)
        choice = dlg.choose()
        if choice is None or not self.running:
            return
        if choice.kind == "create":
            from .wizard import AvatarWizard
            made = AvatarWizard(win, camera=-1 if self.args.video else self.args.camera,
                                name=self.args.name, in_call=self.joined).run()
            if made and self.running:
                self.change_avatar(*made)
            return
        if choice.tracked:
            self.change_avatar(choice.tracked, choice.refiner)
        elif choice.images:
            self.change_reference(choice.images[:P.MAX_REFERENCE_FRAMES - 1])

    def _controls(self) -> list:
        C = cv.Control
        controls = []
        if self.relay is not None:
            controls.append(C("M", "Unmute" if self.mic_muted else "Mute", "mic",
                              "mic_off" if self.mic_muted else "mic", "off" if self.mic_muted else "default"))
        if self.sender is not None and (self.source is not None or self.cam_paused):
            controls.append(C("C", "Start camera" if self.cam_paused else "Stop camera", "camera",
                              "video_off" if self.cam_paused else "video",
                              "off" if self.cam_paused else "default"))
            busy = self._self_building
            controls.append(C("V", "Preparing your avatar…" if busy else
                              f"Your tile shows: {'avatar' if self.self_view == 'avatar' else 'camera'}",
                              "selfview", "selfview", "on" if self.self_view == "avatar" else "default"))
        controls.append(C("A", "Changing avatar…" if self._ref_changing else "Change avatar",
                          "avatar", "avatar", group=1))
        controls.extend(self._outfit_controls(C))
        if not self.joined:
            # the green room: get ready, then join
            controls.append(C("P", "Settings", "settings", "gear", group=1))
            controls.append(C("J", "Join now", "join", "video", "primary", group=2))
            controls.append(C("Q", "Leave", "leave", "leave", "danger", group=2))
            return controls
        controls.append(C("E", "Reactions", "react:menu", "smile", group=1,
                          menu=tuple(C(str(i + 1), name, f"react:{e}", text=e)
                                     for i, (e, name) in enumerate(REACTIONS))))
        controls.append(C("H", "Lower hand" if self.hand_raised else "Raise hand", "hand", "hand",
                          "on" if self.hand_raised else "default", group=1))
        if self.relay is not None:
            controls.append(C("K", "Hide captions" if self.captions_on else "Show captions", "captions",
                              "captions", "on" if self.captions_on else "default", group=1))
        unread = self._chat_unread
        controls.append(C("T", "Hide chat" if self.panel == "chat" else "Chat", "panel:toggle-chat", "chat",
                          "on" if self.panel == "chat" else "default", group=1,
                          badge=(str(unread) if unread < 10 else "9+") if unread else ""))
        controls.append(C("G", f"Natural motion: {'on' if self.natural_motion else 'off'}", "natural", "motion",
                          "on" if self.natural_motion else "default", group=2))
        controls.append(C("L", f"Layout: {cv.LAYOUT_NAMES[self.layout]}", "layout:next",
                          "spotlight" if self.layout != "grid" else "layout", group=2,
                          menu=tuple(C("", cv.LAYOUT_NAMES[m], f"layout:{m}", "layout" if m == "grid"
                                       else "spotlight", "on" if m == self.layout else "default")
                                     for m in cv.LAYOUTS)))
        more = [C("D", "Hide statistics" if self.show_stats else "Show statistics", "stats", "stats",
                  "on" if self.show_stats else "default"),
                C("Y", "Hide transcript" if self.panel == "transcript" else "Transcript",
                  "panel:" if self.panel == "transcript" else "panel:transcript", "captions",
                  "on" if self.panel == "transcript" else "default"),
                C("R", "Stop recording" if self.recorder is not None else "Record the call", "record", "record",
                  "danger" if self.recorder is not None else "default"),
                C("F", "Full screen", "fullscreen", "fullscreen"),
                C("S", "Snapshot", "snapshot", "camera"),
                C("B", "Light mode" if theme.is_dark() else "Dark mode", "theme", "sun" if theme.is_dark() else "moon")]
        if self.sender is not None and self.source is not None:
            more.append(C("N", "Reset neutral face", "neutral", "neutral"))
            on = getattr(self, "auth", None) is not None
            more.append(C("U", f"Authenticity check: {'on' if on else 'off'}", "auth", "check",
                          "on" if on else "default"))
        controls.append(C("P", "Settings", "settings", "gear", group=2))
        controls.append(C("", "More", "more:menu", "more", group=2, menu=tuple(more)))
        controls.append(C("Q", "Leave call", "leave", "leave", "danger", group=3))
        return controls

    def _self_tile(self) -> cv.Tile:
        slot = self.self_slot.peek()
        status, camera = slot if slot else ("waiting", None)
        codec = self.self_codec if self.self_preview else None
        generated = None
        if codec is not None:
            # With no face to drive it, the avatar goes back to the reference frame.
            generated = codec.reference_bgr if status in ("noface", "paused") else codec.last_frame_bgr
            if status == "paused" and self._self_idle is not None and codec.last_frame_bgr is not None:
                generated = codec.last_frame_bgr
            if codec.motion is not None and codec.motion.has_state and codec.last_frame_bgr is not None:
                generated = codec.last_frame_bgr        # natural motion: held, alive, never a cut

        if self.sender is not None:
            cam_fps = getattr(self.source, "delivered_fps", None)
            subtitle = (f"{self._tx_video.pps():.1f} fps sent   "
                        + (f"camera {cam_fps:.0f} fps   " if cam_fps else "")
                        + f"motion {self._tx_video.kbps():.2f} kbps   "
                        f"track {self._track_ms:.0f} ms")
            if codec is not None:
                subtitle += (f"   self render {self._self_renders.pps():.1f} fps "
                             f"{self._self_render_ms:.0f} ms")
        else:
            subtitle = "no camera: listen-only"
            camera = np.ascontiguousarray(self.reference_rgb[0][..., ::-1])

        reference = np.ascontiguousarray(self.reference_rgb[0][..., ::-1])
        if status == "paused":
            image, inset, badge = generated if generated is not None else reference, None, ""
        elif self.self_view == "avatar" and generated is not None:
            image, inset, badge = generated, camera, ""
        else:
            image, inset, badge = camera, None, ""
        if image is None:
            image, inset = inset, None
        badge_color = ui.ACCENT
        if status == "noface":
            badge, badge_color = "No face detected", ui.RED
        message, big = self._neutral_overlay()
        speaking = 0.0 if self.mic_muted else (self._my_voice.value() if self.relay is not None
                                               else self._my_mouth.value())
        return cv.Tile(
            title=f"{self.args.name} (you)", image=image, subtitle=subtitle,
            status="camera off" if status == "paused" else "starting camera…",
            accent=ui.GREEN if status in ("ok", "paused") or self.sender is None else ui.RED,
            inset=inset, inset_label="", badge=badge if image is not None else "",
            badge_color=badge_color, key="", is_self=True, muted=self.mic_muted or self.relay is None,
            cam_off=self.cam_paused, hand=self.hand_raised, recording=self.recording,
            speaking=speaking, reactions=tuple(self._my_reactions), overlay=message, overlay_big=big,
            view=(self.self_view if self.source is not None or self.cam_paused else ""))

    def _remote_tile(self, remote: RemoteState) -> cv.Tile:
        peer = self.peers.get(remote.peer_id)
        codec = remote.codec
        image = codec.last_frame_bgr if codec.ready else None
        stalled = (codec.ready and remote.last_motion_at > 0
                   and time.perf_counter() - remote.last_motion_at > NO_MOTION_TIMEOUT_S)
        idle = codec.ready and (stalled or codec.face_lost or image is None)
        natural = codec.motion is not None and codec.motion.has_state and codec.last_frame_bgr is not None
        if natural:
            image, idle = codec.last_frame_bgr, False    # natural motion: held, alive, never a cut
        elif remote.cam_off and remote.idle is not None and codec.last_frame_bgr is not None:
            image, idle = codec.last_frame_bgr, False    # camera-off presence
        elif idle:
            image = codec.reference_bgr

        signal = -1
        if peer is not None:
            v_kbps, a_kbps = peer.stats_rx.kbps()
            have_sync = remote.av_sync.playhead_t_ms() is not None
            sync = f"{remote.sync_drift_ms:+.0f} ms" if have_sync else "n/a"
            latency = remote.latency_median()
            lat = f"{latency:.0f} ms" if latency is not None else "n/a"
            subtitle = (f"motion {v_kbps:.2f} kbps   audio {a_kbps:.1f} kbps   "
                        f"{remote.renders.pps():.0f} fps   render {remote.render_ms:.0f} ms   "
                        f"latency {lat}   lost {codec.lost}   skipped {codec.dropped}   "
                        f"a/v drift {sync}")
            if codec.mouth_weight > 0:
                subtitle += (f"   mouth from audio {codec.mouth_weight * 100:.0f}% "
                             f"({remote.mouth_rx.kbps():.1f} kbps)")
            if remote.voice_translated:
                subtitle += f"   → {self.args.hear}"
            if codec.ready:
                total = codec.received + codec.lost
                moving = not (remote.cam_off or stalled or codec.face_lost)
                signal = cv.signal_bars(codec.lost / total if total > 50 else None, latency,
                                        remote.renders.pps() if moving else None,
                                        expected_fps=min(25.0, self.args.fps),
                                        connected=remote.status not in ("failed", "closed", "disconnected"))
        else:
            subtitle = ""
        if (remote.voice_translated and self.speaker is not None
                and self.speaker.backlog_ms(remote.peer_id) > 0):
            remote.captions.keep_alive()
        badge, badge_color = "", ui.RED
        if idle and not remote.cam_off:
            badge = "No face · reference frame" if codec.face_lost else "Reference frame"
        elif remote.auth_on is False:
            badge, badge_color = "Identity not checked", ui.AMBER
        now = time.monotonic()
        return cv.Tile(title=remote.name, image=image, subtitle=subtitle,
                       badge=badge, badge_color=badge_color,
                       caption=remote.captions.text() if self.captions_on else "",
                       warning=("WARNING · This face is being driven by someone else"
                                if remote.auth_ok is False else ""),
                       status=remote.status or "waiting…",
                       accent=ui.GREEN if codec.ready else ui.AMBER,
                       key=remote.peer_id, muted=remote.muted, cam_off=remote.cam_off,
                       hand=remote.hand, recording=remote.recording, speaking=remote.speaking(),
                       signal=signal,
                       reactions=tuple((e, t) for e, t in remote.reactions if now - t < cv.REACTION_S))

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self, foreground: Optional[Callable[[], None]] = None):
        """Join the call and block until it ends. `foreground` runs on the main
        thread instead of the call window (headless.py passes its own)."""
        if foreground is not None or not getattr(self.args, "green_room", True):
            self.join()
        else:
            threading.Thread(target=self._watch_room, daemon=True).start()
        self.start_workers()
        try:
            (foreground or self.ui_loop)()
        finally:
            self.running = False
            self.stop_recording(quiet=True)
            if self._net_thread is not None:
                self._net_thread.join(timeout=5.0)
            if self.source is not None:
                self.source.close()
            if self.mic is not None:
                self.mic.close()
            if self.speaker is not None:
                self.speaker.close()
            print("Left the room.")


def _ice_servers(args):
    """STUN URLs plus any TURN relay, which needs credentials alongside its URL.

    On a network with client isolation (most campus and guest wifi) neither
    host nor server-reflexive candidates are reachable and the call only works
    through a relay, so TURN is the only path there.
    """
    servers = [RTCIceServer(urls=u) for u in (args.stun or [])]
    for url in (args.turn or []):
        if not args.turn_user or not args.turn_pass:
            log.warning("TURN server %s given without --turn-user/--turn-pass; "
                        "almost every relay rejects anonymous allocations", url)
        servers.append(RTCIceServer(urls=url, username=args.turn_user,
                                    credential=args.turn_pass))
    return build_ice_servers(servers)


def _describe_ice(servers) -> str:
    if not servers:
        return "none (host candidates only: same machine or same subnet)"
    parts = []
    for s in servers:
        urls = s.urls if isinstance(s.urls, str) else ", ".join(s.urls)
        parts.append(f"{urls}{' (auth)' if s.username else ''}")
    return "; ".join(parts)


def _swallow(fn, *a):
    try:
        fn(*a)
    except Exception as exc:
        log.debug("send failed: %s", exc)


def _default_name() -> str:
    return os.environ.get("USERNAME") or os.environ.get("USER") or "guest"


def _lang_code(value: str) -> str:
    """A language code from the command line; "" means original voices."""
    code = value.strip().lower()
    return "" if code in ("original", "off", "none") else code


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="SemFace conference: semantic face codes + Opus over aiortc",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--reference", "-a", nargs="+", default=None, metavar="IMAGE",
                   help=f"1-{P.MAX_REFERENCE_FRAMES - 1} images of your face (neutral first); "
                        "omit to open the lobby and capture them")
    p.add_argument("--avatar", default=None, metavar="TRACKED",
                   help="Appear as this pre-tracked identity (a GAGAvatar_track .pt such as "
                        "the kit's refs/s42_tracked.pt, or .npz), driven by your own camera. "
                        "Needs no face tracker on any machine; your neutral face is then "
                        "measured on your first second of camera. (An image path here is "
                        "taken as --reference, as in older versions.)")
    p.add_argument("--my-refiner", default=None, metavar="PT",
                   help="Your personal refiner (train/refiner/personalize.py, made with the same "
                        "--avatar): sent once (~3 MB) so peers draw your face with it")
    p.add_argument("--authenticity", action=argparse.BooleanOptionalAction, default=True,
                   help="Check that the person at the camera owns the avatar being sent; if not, the others see a "
                        "warning on your tile (authenticity.py; off the capture path, no added delay)")
    p.add_argument("--my-map", default="auto", metavar="NPZ",
                   help="Your personal ARKit->FLAME map (train/personal/real_face.py): sent once (~25 KB) so "
                        "peers move your avatar like your face. auto (default): map.npz beside --avatar, if "
                        "there is one; none: never")
    p.add_argument("--send-tracked", action=argparse.BooleanOptionalAction, default=None,
                   help="Track your reference here and send the result, so receivers need no "
                        "tracker (default: on with --renderer gagavatar)")
    p.add_argument("--name", "-n", default=None,
                   help="Display name (default: last one used, else $USERNAME)")
    p.add_argument("--room", "-r", default=None, help="Room to join (default: demo)")
    p.add_argument("--signaling", default=None,
                   help=f"Signaling websocket URL (default: {DEFAULT_SIGNALING})")
    p.add_argument("--green-room", action=argparse.BooleanOptionalAction, default=True,
                   help="Open the call window before joining (your face, devices, who is in the "
                        "room) and join with 'Join now' (on by default; --no-green-room joins at once)")
    p.add_argument("--lobby", action="store_true",
                   help="Always show the lobby, even when --reference is given")
    p.add_argument("--theme", choices=tuple(theme.NAMES), default=None,
                   help="Light or dark windows (default: the saved setting, else light)")
    p.add_argument("--natural-motion", action=argparse.BooleanOptionalAction, default=None,
                   help="Faces always move like real heads: gaps, lag and lost faces are bridged "
                        "smoothly, ~30 ms later (default: the saved setting, else on)")
    p.add_argument("--netsim", action="store_true",
                   help="Demo: make the incoming motion look like a bad network (drops, stalls, bursts)")
    p.add_argument("--record", nargs="?", const="auto", default=None, metavar="FILE",
                   help="Record the call from the moment you join (everyone is told). Without FILE: "
                        "outputs/recordings/<room>_<time>.semrec. Replay: tools/replay_call.py")
    p.add_argument("--stun", nargs="*", default=[DEFAULT_STUN],
                   help="STUN URLs (pass with no values to disable)")
    p.add_argument("--turn", nargs="*", default=[],
                   help="TURN relay URLs, e.g. turn:host:3478 (needed on networks "
                        "with client isolation)")
    p.add_argument("--turn-user", default=os.environ.get("TURN_USER"),
                   help="TURN username (or set TURN_USER)")
    p.add_argument("--turn-pass", default=os.environ.get("TURN_PASS"),
                   help="TURN password (or set TURN_PASS)")
    p.add_argument("--ice-ip", nargs="*", default=[], metavar="IP",
                   help="Offer only these local addresses (or prefixes, e.g. 192.168.8.) to "
                        "the other side; 127.0.0.1 for two clients on one machine. Helps when "
                        "VPN/Tailscale/VM adapters lead ICE astray")
    p.add_argument("--transport", choices=("auto", "direct", "relay"), default="auto",
                   help="auto: a direct WebRTC link, and if it fails or is not up within "
                        "10 s, the call is carried through the signaling server (TCP, via "
                        "the host) instead; direct: never fall back; relay: skip the direct "
                        "link (networks that drop UDP between the laptops)")

    g = p.add_argument_group("video")
    g.add_argument("--renderer", choices=RENDERERS, default="stub",
                   help="How faces are drawn: stub (no model, runs anywhere), "
                        "gagavatar or lam (neural, need their weights)")
    g.add_argument("--device", default=None,
                   help="Device for the renderer, e.g. cuda or cpu (default: its own choice)")
    # On by default (11 Dec). Off for a few hours on 14 Dec 2026 after offline renders on an old 10 fps clip showed
    # a too-closed mouth; in live side-by-side checks the user then chose map v3c with it on (panel C).
    g.add_argument("--lip-correction", action=argparse.BooleanOptionalAction, default=True,
                   help="correct the mouth values you send so that your drawn lips follow your own "
                        "(needs the calibration; weights/lip_refine.npz; on by default)")
    g.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True,
                   help="Send expression relative to your neutral face, measured on the first "
                        "reference frame (on by default; --no-calibrate sends raw blendshapes)")
    g.add_argument("--tracker", choices=TRACKERS, default="mediapipe",
                   help="Sender face tracker; `synthetic` ignores the picture and "
                        "animates a face (for testing without MediaPipe)")
    g.add_argument("--video", default=None, metavar="PATH",
                   help="Loop this video file instead of using the webcam")
    g.add_argument("--reference-from-video", action="store_true",
                   help="Use frames spread through --video as your reference set")
    g.add_argument("--reference-count", type=int, default=5,
                   help="Frames taken by --reference-from-video")
    g.add_argument("--camera", "-c", type=int, default=0,
                   help="Camera index, or -1 to run without one (no video sent; "
                        "useful for a second, listen-only client on one machine)")
    g.add_argument("--camera-backend", choices=("auto", "msmf", "dshow"), default="auto",
                   help="Windows capture API. auto = Media Foundation, else DirectShow; on the user's laptop "
                        "DirectShow delivered 16.7 fps and Media Foundation 30 (8 Dec 2026)")
    g.add_argument("--camera-fps", type=float, default=30.0, help="Frame rate asked of the camera")
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--height", type=int, default=480)
    g.add_argument("--fps", type=int, default=30,
                   help="Codes sent per second, at most (the camera's rate when slower; 25 until 8 Dec)")
    g.add_argument("--max-render-fps", type=float, default=0,
                   help="Cap the render rate per remote peer (0 = as fast as the GPU allows)")
    g.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="GAGAvatar's refiner in fp16 (faster on GeForce cards)")
    g.add_argument("--refiner-ckpt", default=None, metavar="PT",
                   help="gagavatar: use the distilled fast refiner (e.g. weights/refiner/student_base.pt)")
    g.add_argument("--bundle", type=int, default=DEFAULT_BUNDLE, metavar="N",
                   help="Codes per motion message. Each message costs ~93 B of SCTP/DTLS/"
                        "UDP/IP headers plus a ~93 B SACK back, so N > 1 cuts the on-wire "
                        "rate; it adds (N-1) frame periods of latency (40 ms each at 25 fps). "
                        "1 sends plain packets, as older clients do")
    g.add_argument("--bundle-max-ms", type=int, default=200,
                   help="Never hold a code back longer than this for a bundle "
                        "(caps N for slow cameras)")
    g.add_argument("--no-bundle-delta", action="store_true",
                   help="Bundle packets as they are instead of delta-coding them (format Q)")
    g.add_argument("--bundle-format", choices=("Q", "R"), default=DEFAULT_BUNDLE_FORMAT,
                   help="R: arithmetic-coded with frozen tables, about half the payload of Q; "
                        "sent to peers that announce R, others get Q. "
                        "Q: Exp-Golomb deltas (older clients)")
    g.add_argument("--preview-self", action=argparse.BooleanOptionalAction, default=None,
                   help="Render your own avatar locally so you see what others see "
                        "(one extra render per frame; toggle with P in the call; "
                        "default: on, or your last lobby choice)")
    g.add_argument("--self-preview-fps", type=float, default=4.0,
                   help="Cap on your own avatar's render rate while others' faces are "
                        "being drawn, so the preview does not slow them down (0 = no cap)")
    g.add_argument("--reference-format", choices=("jpeg", "avif"), default="jpeg",
                   help="Reference image format. avif: ~45 %% fewer bytes than JPEG q90 at "
                        "the same SSIM; every peer must run a client from 7 Dec 2026 or later")
    g.add_argument("--reference-quality", type=int, default=None,
                   help="Reference image quality (default: JPEG 90, AVIF 80)")
    g.add_argument("--reference-max-dim", type=int, default=640,
                   help="Reference frames are shrunk to this longest side before sending")
    g.add_argument("--tile", type=int, default=384, help="Tile size in the grid")

    g = p.add_argument_group("audio (Opus through the relay server)")
    g.add_argument("--no-audio", action="store_true")
    g.add_argument("--aec", action=argparse.BooleanOptionalAction, default=None,
                   help="Echo cancellation on the mic (default: the saved setting, else on)")
    g.add_argument("--noise-suppression", action=argparse.BooleanOptionalAction, default=None,
                   help="Noise suppression on the mic (default: the saved setting, else on)")
    g.add_argument("--denoise", choices=DENOISERS, default=None,
                   help="Noise suppressor on the mic: rnnoise (default; rain, traffic, wind; +20 ms), "
                        "deepfilter (not ready: failed the 15 Dec check), classic (steady noise only), off "
                        "(default: the saved setting, else rnnoise)")
    g.add_argument("--agc", action=argparse.BooleanOptionalAction, default=None,
                   help="Automatic microphone volume (default: on, or your last choice)")
    g.add_argument("--relay", "--translate-server", default=None, metavar="URL",
                   help="Relay server's conference endpoint; all voice goes through it, "
                        "translated or passed on untouched. For the GPU server, open an "
                        "SSH tunnel first (see README) "
                        f"(default: {DEFAULT_SERVER}, or your last lobby choice)")
    g.add_argument("--translate-token", default=os.environ.get("TRANSLATION_TOKEN"),
                   help="Shared secret the server requires (or set TRANSLATION_TOKEN)")
    g.add_argument("--opus-kbps", type=float, default=24.0,
                   help="Opus bitrate of the voice you send")
    g.add_argument("--opus-enrol-kbps", type=float, default=64.0,
                   help="Opus bitrate until the translation server has learnt your voice (the first ~15 s "
                        "of speech, at most 60 s), for a closer voice clone; 0 = off")
    g.add_argument("--voice-path", choices=["relay", "p2p"], default="relay",
                   help="How voices travel: `relay` = through the relay server (needed for translation), "
                        "`p2p` = straight to the others on the face's channel, no server and no "
                        "translation (lower delay, voice and face arrive together; everyone hears "
                        "original voices)")
    g.add_argument("--voice-transport", choices=["rtc", "ws"], default="rtc",
                   help="How voice reaches the server: `rtc` = WebRTC datachannel over "
                        "UDP (falls back to the WebSocket), `ws` = WebSocket only "
                        "(use `ws` through an SSH tunnel: UDP does not go through it)")
    g.add_argument("--input-device", type=int, default=None)
    g.add_argument("--output-device", type=int, default=None)
    g.add_argument("--list-devices", action="store_true")
    g.add_argument("--mic-wav", default=None, metavar="FILE",
                   help="Speak a WAV file instead of the microphone (tests, demos)")
    g.add_argument("--mic-wav-after", type=float, default=0.0, metavar="S", help="Silence before --mic-wav starts")
    g.add_argument("--speaker-wav", default=None, metavar="FILE",
                   help="Write what you would hear to a WAV file instead of playing it")

    g = p.add_argument_group("translation (done by the server, per listener)")
    g.add_argument("--speaks", default=None, metavar="LANG", type=_lang_code,
                   help="Language you speak (default: en, or your last lobby choice)")
    g.add_argument("--hear", "--translate", default=None, metavar="LANG", type=_lang_code,
                   help="Language to hear everyone in, for the whole call, or `original` "
                        "for untranslated voices (default: original, or your last "
                        "lobby choice)")

    g = p.add_argument_group("headless (no window: tests, measurements, a remote receiver)")
    g.add_argument("--headless", action="store_true",
                   help="Join without the GUI or lobby (needs --reference or "
                        "--reference-from-video); log stats, optionally save frames")
    g.add_argument("--duration", type=float, default=0,
                   help="Leave after this many seconds (0 = until Ctrl+C)")
    g.add_argument("--frames-out", default=None, metavar="DIR",
                   help="Save every --save-every'th rendered frame (and, when sending, "
                        "camera frame) here as PNG, named by capture t_ms")
    g.add_argument("--save-every", type=int, default=10)
    g.add_argument("--stats-every", type=float, default=5.0,
                   help="Seconds between stats lines")
    g.add_argument("--warmup", type=float, default=5.0,
                   help="Seconds after a peer is ready before the measurement window opens")
    g.add_argument("--stats-json", default=None, metavar="PATH",
                   help="Write the measurement summary here when leaving (with or without a window)")

    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= args.bundle <= 255:
        p.error("--bundle must be 1..255")
    if args.avatar and not args.avatar.lower().endswith((".pt", ".pth", ".npz")):
        args.reference = (args.reference or []) + [args.avatar]    # the old meaning
        args.avatar = None
    if args.avatar and not os.path.exists(args.avatar):
        p.error(f"--avatar file not found: {args.avatar}")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-10s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("aiortc").setLevel(logging.WARNING)

    if args.list_devices:
        print(list_devices())
        return 0
    if args.reference_from_video and not args.video:
        print("error: --reference-from-video needs --video", file=sys.stderr)
        return 2
    have_reference = bool(args.reference) or args.reference_from_video or bool(args.avatar)
    if args.headless:
        if not have_reference:
            print("error: --headless has no lobby; give --reference or --reference-from-video",
                  file=sys.stderr)
            return 2
        error = complete_args(args)
        if error:
            return error
        from .headless import run_headless
        return run_headless(args)
    ui.ensure_app()
    if args.theme:
        ui.apply_theme(args.theme)
    if args.lobby or not have_reference:
        from .avatars import avatar_label, find_avatars
        prefs = ui.load_prefs()
        last_avatar = args.avatar or prefs.get("avatar") or ""
        result = ui.run_lobby(
            avatars=find_avatars(_ROOT),
            avatar=last_avatar if last_avatar and os.path.isfile(last_avatar) else "",
            name=args.name or prefs.get("name") or _default_name(),
            room=args.room or "",
            references=args.reference or prefs.get("references"),
            signaling=args.signaling or prefs.get("signaling") or DEFAULT_SIGNALING,
            camera=args.camera,
            video=args.video,
            examples_dir=EXAMPLES_DIR,
            translate_server=args.relay or prefs.get("relay") or DEFAULT_SERVER,
            speaks=args.speaks or prefs.get("speaks") or "en",
            # "" is a real choice (original voices), so only None falls through.
            hear=args.hear if args.hear is not None else prefs.get("hear", ""),
            preview_self=(args.preview_self if args.preview_self is not None
                          else prefs.get("preview_self", True)))
        if result is None:
            print("Lobby closed; not joining.")
            return 0
        args.name, args.room = result.name, result.room
        args.reference, args.signaling = result.references, result.signaling
        args.reference_from_video = False
        args.preview_self = result.preview_self
        args.relay = result.translate_server
        args.speaks, args.hear = result.speaks, result.hear
        if result.avatar:
            args.avatar, args.my_refiner = result.avatar, result.refiner or None
        else:
            # The refiner of a personal avatar fits that face only: drop it with it.
            args.avatar, args.my_refiner = None, (None if args.avatar else args.my_refiner)
        prefs_refs = result.references or prefs.get("references") or []
        ui.save_prefs(name=result.name, references=prefs_refs,
                      signaling=result.signaling, room=result.room,
                      preview_self=result.preview_self, relay=result.translate_server,
                      speaks=result.speaks, hear=result.hear, avatar=result.avatar)
        what = (f"avatar '{avatar_label(result.avatar)}'" if result.avatar
                else f"{len(args.reference)} reference frames")
        print(f"{'Creating' if result.created else 'Joining'} room '{args.room}' as {args.name} with {what}")

    error = complete_args(args)
    if error:
        return error

    # Model loading takes seconds; it runs on a worker thread behind a loading
    # window so the GUI stays responsive (and closable) meanwhile.
    try:
        app = ui.run_with_loading(WINDOW_TITLE, f"Loading the {args.renderer} renderer…",
                                  f"Joining '{args.room}' as {args.name}",
                                  lambda: ConferenceApp(args))
    except KeyboardInterrupt:
        print("Cancelled while loading.")
        return 130
    except Exception as exc:
        log.exception("could not start the call")
        ui.show_error("Could not start the call", str(exc))
        return 1
    finish = None
    if args.stats_json:
        from .headless import HeadlessRunner
        finish = HeadlessRunner(app, args).watch()
    app.run()
    if finish is not None:
        finish()
    return 0


def complete_args(args) -> int:
    """Fill in the defaults the lobby would have chosen and check the files
    exist. Returns 0, or the exit code for an error."""
    args.name = args.name or _default_name()
    args.room = args.room or "demo"
    args.signaling = args.signaling or DEFAULT_SIGNALING
    args.relay = args.relay or DEFAULT_SERVER
    args.speaks = args.speaks or "en"
    args.hear = args.hear or ""
    if getattr(args, "voice_path", "relay") == "p2p" and args.hear:
        print(f"note: --voice-path p2p carries original voices only; ignoring --hear {args.hear}")
        args.hear = ""
    if args.preview_self is None:
        args.preview_self = True
    if args.avatar:
        args.reference = []
    elif not args.reference_from_video:
        args.reference = args.reference[:P.MAX_REFERENCE_FRAMES - 1]   # one slot for the tracked item
        missing = [p for p in args.reference if not os.path.exists(p)]
        if missing:
            print(f"error: reference image not found: {', '.join(missing)}", file=sys.stderr)
            return 2
    if args.video and not os.path.exists(args.video):
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
