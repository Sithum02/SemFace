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
import asyncio
import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from aiortc import RTCIceServer

from semface.code.bundle import Bundler, datachannel_wire_bytes, to_legacy
from semface.code.static_coder import load_tables as load_motion_tables

from . import protocol as P
from . import ui
from .audio_relay import DEFAULT_SERVER, AudioRelay, lang_name
from semface.code.calibration import NeutralCalibration

from .codec import (RENDERERS, TRACKERS, ReceiverCodec, SenderCodec, calibration_from_images,
                    decode_reference_jpeg, encode_reference_image, load_reference_rgb,
                    load_tracked_avatar, make_renderer, make_tracker, normalize_tracked,
                    pack_tracked_avatar, split_reference_items)
from .media import (AVSync, CameraReader, ClockSync, FramePacer, LatestSlot, MicReader, RateMeter,
                    SpeakerMixer, VideoFileReader, capture_clock_ms, clock_ms_at, grab_video_frames,
                    list_devices, probe_input_rate, render_aim)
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
    # Their hello said they decode 'R' bundles with our tables. Until then
    # (and for older clients) they get 'Q'.
    motion_r: bool = False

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
        fmt = "Q" if args.no_bundle_delta else getattr(args, "bundle_format", DEFAULT_BUNDLE_FORMAT)
        self.bundler = Bundler(args.bundle, delta=not args.no_bundle_delta,
                               max_span_ms=args.bundle_max_ms, fmt=fmt)
        try:
            self._motion_tag = load_motion_tables().tag     # 'R' tables we can decode
        except Exception as exc:                            # missing or broken table file
            log.warning("no 'R' motion tables (%s); sending 'Q'", exc)
            self._motion_tag = None
            self.bundler.fmt = "Q"
        # Headless runs (headless.py) watch frames through these; the GUI does not.
        self.frame_hook: Optional[Callable] = None   # (who, frame_bgr, code, latency_ms, render_ms)
        self.capture_hook: Optional[Callable] = None  # (frame_bgr, t_ms, payload)
        self._ref_lock = threading.Lock()            # guards your own reference set
        self._ref_set_id = 1                         # set id of the reference being sent
        self._ref_changing = False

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
        self.self_slot = LatestSlot()                # ("ok" | "noface", camera frame BGR)
        self.self_view = "avatar"                    # which one fills the tile: avatar | camera

        # Audio: Opus through the relay server (audio_relay.py). Built now so a
        # missing Opus library fails at start; connects once signaling has
        # given us our id.
        self.relay: Optional[AudioRelay] = None
        self.speaker: Optional[SpeakerMixer] = None
        self.mic: Optional[MicReader] = None
        if not args.no_audio:
            print(f"  audio: Opus {args.opus_kbps:g} kbps via {args.relay}")
            print(f"  language: you speak {lang_name(args.speaks)}, you hear "
                  f"{lang_name(args.hear) if args.hear else 'original voices'}")
            self.relay = AudioRelay(
                args.relay, args.room, args.name, speaks=args.speaks,
                hear=args.hear or None, token=args.translate_token,
                bitrate_kbps=args.opus_kbps, transport=args.voice_transport,
                ice_servers=self.ice_servers, on_voice=self._on_voice,
                on_mouth=self._on_mouth, on_tx=self._tx_audio.add,
                on_rx=self._on_voice_rx, on_caption=self._on_caption,
                on_notice=self._notices.put)
            self.speaker = SpeakerMixer(SAMPLE_RATE, device=args.output_device)

    def _calibrate(self, frames: list) -> None:
        """Send expression relative to the neutral reference frame (frames[0])."""
        if self.sender is None or not getattr(self.args, "calibrate", True):
            return
        calib = calibration_from_images(frames, self.args.tracker)
        self.sender.calibration = calib
        print(f"  neutral calibration: {'from the first reference frame' if calib else 'off (no face found)'}")

    def _encode_references(self, frames: list) -> list:
        """The reference set as sent: JPEG frames, plus the tracked avatar
        when there is one (codec.pack_tracked_avatar)."""
        extra = (self.tracked_avatar is not None) + (self.my_refiner is not None)
        jpegs = [encode_reference_image(f, max_dim=self.args.reference_max_dim,
                                        quality=self.args.reference_quality,
                                        fmt=getattr(self.args, "reference_format", "jpeg"))
                 for f in frames[:P.MAX_REFERENCE_FRAMES - max(extra, 1)]]
        if self.tracked_avatar is not None:
            jpegs.append(pack_tracked_avatar(self.tracked_avatar))
        if self.my_refiner is not None:
            jpegs.append(self.my_refiner)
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
        try:
            with self.render_lock:
                self.renderer.load()
                tracked, seconds, cached = self.renderer.track(
                    np.ascontiguousarray(frame[..., :3], dtype=np.uint8))
        except Exception as exc:
            log.warning("could not track the reference here (%s); sending images only", exc)
            return None
        print(f"  tracked in {seconds:.1f} s{' (cached)' if cached else ''}")
        return normalize_tracked(tracked)

    def _maybe_calibrate_on_camera(self) -> None:
        """Collect raw expression from the first face frames; once there are
        enough, make their median the neutral (capture thread)."""
        code = self.sender.last_code
        if code is None or code.no_face:
            return
        self._calib_frames.append(code.blend.copy())
        if len(self._calib_frames) >= CAMERA_CALIB_FRAMES:
            self.sender.calibration = NeutralCalibration.from_frames(np.stack(self._calib_frames))
            self._calib_frames = None
            self.sender.request_keyframe()
            self._notices.put("Neutral face calibrated from your camera")
            print("  neutral calibration: done (from the camera)")

    def _new_codec(self) -> ReceiverCodec:
        return ReceiverCodec(self.renderer, render_lock=self.render_lock)

    # ── threads ──────────────────────────────────────────────────────────────

    def start_workers(self):
        for target in (self._capture_loop, self._render_loop):
            threading.Thread(target=target, daemon=True).start()
        if self.relay is not None:
            self.speaker.start()
            rate = probe_input_rate(self.args.input_device)
            self.relay.mic_rate = rate
            self.mic = MicReader(
                self._on_mic_chunk,
                chunk_samples=int(rate * MIC_CHUNK_MS / 1000),
                device=self.args.input_device, sample_rate=rate)
            self.mic.start()
            print(f"  mic: {self.mic.name} @ {self.mic.sample_rate} Hz, "
                  f"{MIC_CHUNK_MS} ms chunks")

    def _capture_loop(self):
        """Camera / video -> tracker -> SemanticCode packet -> every peer."""
        if self.source is None or self.sender is None:
            return
        pacer = FramePacer(self.args.fps)           # every new frame, at most --fps a second
        stamped = getattr(self.source, "read_stamped", None)
        while self.running:
            frame_id = getattr(self.source, "frame_id", None)
            now = time.perf_counter()
            wait = pacer.wait_s(frame_id, now)
            if wait > 0:
                time.sleep(wait)
                continue
            if stamped is not None:
                frame, t_frame, frame_id = stamped()  # frame and id read together
            else:
                frame, t_frame = self.source.read(), None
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
            except Exception:
                # One bad frame must not kill the capture thread (and with it
                # our video for the rest of the call).
                log.exception("tracking failed on one frame")
                payload = None
            self._track_ms = (time.perf_counter() - t0) * 1000
            if self._calib_frames is not None:
                self._maybe_calibrate_on_camera()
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
        if self.loop is None:
            return
        legacy = None
        for pid, peer in list(self.peers.items()):
            message = payload
            r = self.remotes.get(pid)
            if payload[:1] == b"R" and (r is None or not r.motion_r):
                if legacy is None:                    # older peer: re-code as 'Q', once
                    legacy = to_legacy(payload)
                message = legacy
            self.loop.call_soon_threadsafe(_swallow, peer.send_motion, message)

    def _on_mic_chunk(self, pcm: np.ndarray):
        # The callback fires once the whole block has been captured, so "now"
        # is the *end* of the window. The wire timestamp marks the first sample
        # instead, which is the one the far side hears first.
        span_ms = pcm.size / self.mic.sample_rate * 1000
        t_ms = int(capture_clock_ms() - span_ms) & _MASK
        self.relay.send_mic(pcm, t_ms)              # encodes + hands off; never blocks

    def _on_voice(self, peer_id: str, t_ms: int, pcm: np.ndarray, translated: bool):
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
        self.speaker.push(peer_id, pcm, cap_s=VOICE_BUFFER_S if translated else None)

    def _on_mouth(self, peer_id: str, packet: bytes):
        """Audio-driven mouth for a peer's translated voice (event-loop thread)."""
        remote = self.remotes.get(peer_id)
        if remote is not None and remote.codec.on_mouth(packet):
            remote.mouth_rx.add(len(packet))

    def _on_voice_rx(self, peer_id: str, nbytes: int):
        peer = self.peers.get(peer_id)
        if peer is not None:
            peer.stats_rx.add_audio(nbytes)

    def _on_caption(self, peer_id: str, utterance: int, text: str):
        remote = self.remotes.get(peer_id)
        if remote is not None:
            remote.captions.update(utterance, text)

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
                # Audio is the master clock when there is any; otherwise the
                # codes play out at their capture cadence (bundles included).
                audio = remote.av_sync.playhead_t_ms()
                video = codec.playout.playhead_t_ms() if audio is None else None
                aim, slack = render_aim(audio, video, remote.render_ms,
                                        codec.playout.frame_ms, AV_SYNC_SLACK_MS)
                try:
                    frame = codec.frame_for(aim, slack, only_if_changed=True)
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
                latency = remote.clock.age_ms(code.t_ms) if code is not None else None
                if latency is not None:
                    remote.latency_ms.append(latency)
                if self.frame_hook is not None:
                    self.frame_hook(remote.name, codec.last_frame_bgr, code, latency,
                                    remote.render_ms)
                # Read again now the frame is on screen: this is the error a
                # viewer sees, not the one we aimed for.
                shown = remote.av_sync.playhead_t_ms()
                if shown is not None and code is not None:
                    remote.sync_drift_ms = P.diff_t_ms(code.t_ms, int(shown))
            # Your own avatar takes a turn only after everyone else's: on a GPU
            # that manages ~10 renders/s it would otherwise halve the rate of
            # the faces you are actually talking to.
            if self._render_self(last_render, min_period, others_waiting=work):
                work = True
            if not work:
                time.sleep(0.003)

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
        try:
            frame = codec.frame_for(None, only_if_changed=True)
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
                codec.set_reference(self.reference_rgb, tracked=self.tracked_avatar,
                                    refiner=self.my_refiner)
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
                if self.my_refiner is not None:     # it was fitted to the old face
                    self.my_refiner = None
                    self._notices.put("Personal refiner off: it belongs to your previous reference")
                jpegs = self._encode_references(frames)
                if self.self_codec is not None:
                    self.self_codec.set_reference(frames, tracked=self.tracked_avatar)
                self.reference_rgb, self.args.reference = frames, paths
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

    def _publish_reference(self, jpegs: list):
        """Event-loop thread: make `jpegs` the reference set and send it to the
        room. Anyone whose channels are not open yet gets it from `_greet`."""
        self.reference_jpegs = jpegs
        self._ref_set_id = (self._ref_set_id + 1) & 0xFF
        for peer in list(self.peers.values()):
            _swallow(peer.send_reference, self._ref_set_id, jpegs)

    def _build_avatar(self, remote: RemoteState, images: list, serial: int):
        """Off-loop: decode a peer's reference set and build their avatar."""
        with remote.build_lock:
            if serial != remote.ref_serial:
                return                              # an even newer set has arrived
            try:
                jpegs, tracked, refiner = split_reference_items(images)
                frames = [decode_reference_jpeg(j) for j in jpegs]
                t0 = time.perf_counter()
                remote.codec.set_reference(frames, tracked=tracked, refiner=refiner)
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
            if r.codec.on_message(data):            # a packet or a bundle
                r.last_motion_at = time.perf_counter()

        def on_reference(pid, images):
            r = self.remotes.get(pid)
            if r is None:
                return
            r.ref_serial += 1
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
                formats = msg.get("motion_formats") or []
                r.motion_r = ("R" in formats and self._motion_tag is not None
                              and msg.get("motion_tables") == self._motion_tag)
                log.info("[%s] hello (%s, renderer %s, bundle %s)", r.name, msg.get("client", "?"),
                         msg.get("renderer", "?"), msg.get("bundle", 1))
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
                        "motion_tables": self._motion_tag,
                        "audio": "opus-relay", "bundle": self.args.bundle})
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
        if transport == "relay":
            await peer.use_relay()
        elif is_offerer:
            await peer.start_offer()
        return peer

    async def _remove_peer(self, peer_id: str):
        peer = self.peers.pop(peer_id, None)
        self.remotes.pop(peer_id, None)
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
            await self._add_peer(p["id"], p["name"], is_offerer=False)

        async def on_peer_left(pid):
            name = self.remotes[pid].name if pid in self.remotes else pid
            print(f"{name} left")
            await self._remove_peer(pid)

        async def on_signal(src, data):
            peer = self.peers.get(src)
            if peer is None:
                peer = await self._add_peer(src, src, is_offerer=False)
            await peer.handle_signal(data)

        self.signaling.on_peers = on_peers
        self.signaling.on_peer_joined = on_peer_joined
        self.signaling.on_peer_left = on_peer_left
        self.signaling.on_signal = on_signal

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

    # ── UI (main thread) ─────────────────────────────────────────────────────

    def header_text(self) -> str:
        """The HUD line: what we send per stream, our packets' header included."""
        tx_v, tx_a = self._tx_video.kbps(), self._tx_audio.kbps()
        ref_kbps = ui.h264_reference_kbps(self.args.width, self.args.height, self.args.fps)
        motion = "motion off"
        if self.sender is not None:
            # Payload (what a codec bitrate counts), then the same messages with
            # their SCTP/DTLS/UDP/IP headers (semface/code/bundle.py).
            msgs, size = self._tx_msgs.pps(), self._tx_msgs.mean_bytes()
            wire = msgs * datachannel_wire_bytes(int(size)) * 8 / 1000 if msgs else 0.0
            motion = (f"motion {self._tx_msgs.kbps():.2f} kbps ({self._tx_video.pps():.0f} codes/s "
                      f"in {msgs:.0f} msg/s of {size:.0f} B; packets {tx_v:.1f} kbps), "
                      f"~{wire:.0f} kbps on the wire")
        audio = f"audio {tx_a:.1f} kbps" if self.relay is not None else "audio off"
        return (f"TX per stream: {motion} + {audio}    renderer {self.args.renderer}    "
                f"(H.264 at {self.args.width}x{self.args.height} would need ~{ref_kbps:.0f} kbps)")

    def ui_loop(self):
        """Run the call window on the main thread until the user leaves."""
        win: Optional[ui.CallWindow] = None

        def refresh() -> Optional[ui.CallState]:
            if not self.running:
                win.close()
                return None
            tiles = [self._self_tile()] + [self._remote_tile(r)
                                           for r in list(self.remotes.values())]
            while not self._notices.empty():
                win.toast(self._notices.get_nowait())
            return ui.CallState(tiles, self.header_text(), self._controls())

        def on_action(action: str):
            if action == "leave":
                self.running = False
                win.close()
            elif action == "recalibrate":
                if self.sender is not None:
                    self.sender.request_keyframe()
                win.toast("Sending a keyframe")
            elif action == "change_reference":
                start = os.path.dirname(os.path.abspath(self.args.reference[0])) \
                    if self.args.reference else os.getcwd()
                paths = win.choose_images(start)
                if paths and self.running:
                    self.change_reference(paths[:P.MAX_REFERENCE_FRAMES])
            elif action == "preview":
                self.set_self_preview(not self.self_preview)
            elif action == "selfview":
                self.self_view = "camera" if self.self_view == "avatar" else "avatar"
                win.toast("Showing your camera" if self.self_view == "camera"
                          else "Showing your generated avatar")
            elif action == "snapshot":
                os.makedirs("outputs", exist_ok=True)
                path = os.path.join("outputs", f"conference_{int(time.time())}.png")
                if win.snapshot(path):
                    win.toast(f"Saved {path}")
                    print(f"Saved {path}")
                else:
                    win.toast("Could not save the snapshot")

        win = ui.CallWindow(WINDOW_TITLE, self.args.room, self.args.tile, refresh, on_action)
        win.toast(f"Joined '{self.args.room}'", 3.0)
        ui.exec_window(win)

    def _controls(self) -> list:
        controls = []
        if self.source is not None:
            on = self.self_preview
            label = "Preparing…" if self._self_building else f"Self preview: {'on' if on else 'off'}"
            controls.append(ui.Control("P", label, "preview", "toggle_on" if on else "default"))
            if on:
                controls.append(ui.SELF_VIEW_CONTROL)
        controls.append(ui.Control(
            "I", "Changing reference…" if self._ref_changing else "Change reference",
            "change_reference"))
        return controls + ui.CALL_CONTROLS

    def _self_tile(self) -> ui.Tile:
        slot = self.self_slot.peek()
        status, camera = slot if slot else ("waiting", None)
        codec = self.self_codec if self.self_preview else None
        generated = None
        if codec is not None:
            # With no face to drive it, the avatar goes back to the reference frame.
            generated = codec.reference_bgr if status == "noface" else codec.last_frame_bgr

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

        if self.self_view == "avatar" and generated is not None:
            image, inset = generated, camera
            badge, inset_label = "Generated · what others see", "camera"
        else:
            image, inset = camera, generated
            badge = "Camera" if codec is not None else "Camera · self preview off"
            if self.sender is None:
                badge = "Reference · no camera"
            inset_label = "generated"
        if image is None:
            image, inset = inset, None
        badge_color = ui.ACCENT
        if status == "noface":
            badge, badge_color = "No face detected", ui.RED

        return ui.Tile(
            title=f"{self.args.name} (you)",
            image=image,
            subtitle=subtitle,
            status="starting camera…",
            accent=ui.GREEN if status == "ok" or self.sender is None else ui.RED,
            inset=inset,
            inset_label=inset_label,
            badge=badge if image is not None else "",
            badge_color=badge_color,
        )

    def _remote_tile(self, remote: RemoteState) -> ui.Tile:
        peer = self.peers.get(remote.peer_id)
        codec = remote.codec
        image = codec.last_frame_bgr if codec.ready else None
        stalled = (codec.ready and remote.last_motion_at > 0
                   and time.perf_counter() - remote.last_motion_at > NO_MOTION_TIMEOUT_S)
        idle = codec.ready and (stalled or codec.face_lost or image is None)
        if idle:
            image = codec.reference_bgr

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
        else:
            subtitle = ""
        if (remote.voice_translated and self.speaker is not None
                and self.speaker.backlog_ms(remote.peer_id) > 0):
            remote.captions.keep_alive()
        badge = ""
        if idle:
            badge = "No face · reference frame" if codec.face_lost else "Reference frame"
        return ui.Tile(title=remote.name, image=image, subtitle=subtitle,
                       badge=badge, badge_color=ui.RED,
                       caption=remote.captions.text(),
                       status=remote.status or "waiting…",
                       accent=ui.GREEN if codec.ready else ui.AMBER)

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self, foreground: Optional[Callable[[], None]] = None):
        """Join the call and block until it ends. `foreground` runs on the main
        thread instead of the call window (headless.py passes its own)."""
        thread = threading.Thread(
            target=lambda: asyncio.run(self._async_main()), daemon=True)
        thread.start()
        self.start_workers()
        try:
            (foreground or self.ui_loop)()
        finally:
            self.running = False
            thread.join(timeout=5.0)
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
    p.add_argument("--send-tracked", action=argparse.BooleanOptionalAction, default=None,
                   help="Track your reference here and send the result, so receivers need no "
                        "tracker (default: on with --renderer gagavatar)")
    p.add_argument("--name", "-n", default=None,
                   help="Display name (default: last one used, else $USERNAME)")
    p.add_argument("--room", "-r", default=None, help="Room to join (default: demo)")
    p.add_argument("--signaling", default=None,
                   help=f"Signaling websocket URL (default: {DEFAULT_SIGNALING})")
    p.add_argument("--lobby", action="store_true",
                   help="Always show the lobby, even when --reference is given")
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
    g.add_argument("--relay", "--translate-server", default=None, metavar="URL",
                   help="Relay server's conference endpoint; all voice goes through it, "
                        "translated or passed on untouched. For the GPU server, open an "
                        "SSH tunnel first (see README) "
                        f"(default: {DEFAULT_SERVER}, or your last lobby choice)")
    g.add_argument("--translate-token", default=os.environ.get("TRANSLATION_TOKEN"),
                   help="Shared secret the server requires (or set TRANSLATION_TOKEN)")
    g.add_argument("--opus-kbps", type=float, default=24.0,
                   help="Opus bitrate of the voice you send")
    g.add_argument("--voice-transport", choices=["rtc", "ws"], default="rtc",
                   help="How voice reaches the server: `rtc` = WebRTC datachannel over "
                        "UDP (falls back to the WebSocket), `ws` = WebSocket only "
                        "(use `ws` through an SSH tunnel: UDP does not go through it)")
    g.add_argument("--input-device", type=int, default=None)
    g.add_argument("--output-device", type=int, default=None)
    g.add_argument("--list-devices", action="store_true")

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
                   help="Write the measurement summary here when leaving")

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
    if args.lobby or not have_reference:
        prefs = ui.load_prefs()
        result = ui.run_lobby(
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
        ui.save_prefs(name=result.name, references=result.references,
                      signaling=result.signaling, room=result.room,
                      preview_self=result.preview_self, relay=result.translate_server,
                      speaks=result.speaks, hear=result.hear)
        print(f"{'Creating' if result.created else 'Joining'} room '{args.room}' "
              f"as {args.name} with {len(args.reference)} reference frames")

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
    app.run()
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
